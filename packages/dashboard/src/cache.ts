/**
 * Pure-fs view and management of the SSD cold tier that Phase A's
 * `ColdCacheManager` (crates/mlx-paged-attn/src/cold_cache.rs) writes to. The
 * dashboard reads the block directory directly and never links the native
 * addon.
 *
 * The default root mirrors the manager's own resolution: with no override the
 * manager's `open_default` operates directly in `~/.cache/mlx-node/paged/v1`;
 * with `MLX_COLD_CACHE_DIR` set the tier lives in that directory's
 * `mlx-paged-v1` managed child (crates/mlx-core/src/cold_tier.rs).
 *
 * Three canonical object shapes are counted and removed, matching
 * `object_file_name` and segmented storage in cold_cache.rs: per-object KV
 * blocks (`<64-hex-sha256>.safetensors`), coalesced KV segments
 * (`seg-<16-hex>.coldseg`), and state sidecars
 * (`<64-hex-sha256>.<group>.safetensors`, group ∈ `conv_state`,
 * `sliding_window`, `dflash2_state`, `hybrid_draft`). All consume the same
 * quota, so all are counted in `totalBytes` and removed by clear/evict — a
 * segment or sidecar left behind would sit outside every quota view forever.
 * Sidecars are reported separately so "N blocks" tracks KV objects.
 *
 * The hardened tier also leaves lock files (`lock`), writer temp files
 * (`.{64-hex}.{pid}.{tick}.tmp`, `.seg-{16-hex}.{pid}.{nonce}.tmp`) and
 * quarantined obstructions (`.blocked.<name>.{pid}.{tick}`) beside the
 * objects; those, and any other foreign file, are never touched.
 */

import {
  closeSync,
  constants,
  type Dir,
  type Dirent,
  fstatSync,
  type Stats,
  lstatSync,
  opendirSync,
  openSync,
  readdirSync,
  statSync,
  statfsSync,
  unlinkSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

import { WALK_BUDGET, WALK_DEADLINE_MS } from './prefix-cache.js';

const OBJECT_SUFFIX = '.safetensors';
const KEY_HEX_LEN = 64;
/**
 * `seg-{id:016x}.coldseg` of `ColdCacheManager`'s segmented storage mode
 * (crates/mlx-paged-attn/src/cold_cache/segment.rs). A state tier keeps its KV
 * blocks in these coalesced files, not in `<64-hex>.safetensors`, so a view of
 * that folder that only knows block and sidecar names misses most of its bytes.
 */
const SEGMENT_PREFIX = 'seg-';
const SEGMENT_HEX_LEN = 16;
const SEGMENT_SUFFIX = '.coldseg';
const SEGMENT_NAME_LEN = SEGMENT_PREFIX.length + SEGMENT_HEX_LEN + SEGMENT_SUFFIX.length;

/**
 * Mirrors `ColdGroup::SIDECAR_GROUPS` exactly. `kv` is absent: a KV object is
 * only ever the bare `<64-hex>.safetensors` form.
 */
const SIDECAR_GROUPS: ReadonlySet<string> = new Set(['conv_state', 'sliding_window', 'dflash2_state', 'hybrid_draft']);

function isLowerHex(value: string, expectedLen: number): boolean {
  if (value.length !== expectedLen) return false;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    const digit = code >= 0x30 && code <= 0x39;
    const lower = code >= 0x61 && code <= 0x66;
    if (!digit && !lower) return false;
  }
  return true;
}

/**
 * Inverse of `object_file_name` in cold_cache.rs: `<64-hex>.safetensors` is a
 * KV block, `<64-hex>.<group>.safetensors` a state sidecar; anything else is
 * foreign.
 */
function objectKind(name: string): 'block' | 'sidecar' | null {
  if (!name.endsWith(OBJECT_SUFFIX)) return null;
  const stem = name.slice(0, name.length - OBJECT_SUFFIX.length);
  if (!isLowerHex(stem.slice(0, KEY_HEX_LEN), KEY_HEX_LEN)) return null;
  const rest = stem.slice(KEY_HEX_LEN);
  if (rest.length === 0) return 'block';
  if (!rest.startsWith('.')) return null;
  return SIDECAR_GROUPS.has(rest.slice(1)) ? 'sidecar' : null;
}

function isSegmentName(name: string): boolean {
  if (name.length !== SEGMENT_NAME_LEN) return false;
  if (!name.startsWith(SEGMENT_PREFIX) || !name.endsWith(SEGMENT_SUFFIX)) return false;
  return isLowerHex(name.slice(SEGMENT_PREFIX.length, SEGMENT_PREFIX.length + SEGMENT_HEX_LEN), SEGMENT_HEX_LEN);
}

const GIB = 1024 ** 3;
/** `MAX_DEFAULT_QUOTA` in cold_cache.rs. */
const MAX_DEFAULT_QUOTA = 100 * GIB;
const DAY_MS = 24 * 60 * 60 * 1000;

/** Child of `MLX_COLD_CACHE_DIR` the tier operates in (`MANAGED_SUBDIR`). */
const MANAGED_SUBDIR = 'mlx-paged-v1';

export interface ColdCacheDiskInfo {
  /** The scanned directory (absolute or as supplied). */
  root: string;
  /** Whether `root` exists and is a directory. */
  exists: boolean;
  /** Number of canonical KV objects (`<64-hex>.safetensors` blocks and `seg-<16-hex>.coldseg` segments). */
  entryCount: number;
  /** Number of canonical `<64-hex>.<group>.safetensors` state sidecars. */
  sidecarCount: number;
  /** Sum of ALL cold-object sizes (blocks + segments + sidecars) — what the quota sees. */
  totalBytes: number;
  /** Sidecar share of `totalBytes`; KV block/segment bytes are `totalBytes - sidecarBytes`. */
  sidecarBytes: number;
  /** `min(0.10 * fsCapacity, 100 GiB)` from `statfsSync(root)`; 0 when missing. */
  quotaBytes: number;
  /** Oldest object mtime (ms since epoch), or `null` when there are none. */
  oldestMtime: number | null;
  /** Newest object mtime (ms since epoch), or `null` when there are none. */
  newestMtime: number | null;
  /**
   * Fixed-order age buckets over every object's mtime, blocks and sidecars
   * alike — `evictOlderThan` removes both, so the preview must count both.
   */
  ageHistogram: Array<{ label: string; count: number; bytes: number }>;
}

export type StateTierQuotaSource = 'engine' | 'none';

/**
 * Read-only disk view of ONE model-identity SSD state tier folder
 * (`<prefix-cache>/<namespace>`), whose contents differ from the process cold
 * tier:
 * - state files: `<64-hex>.<group>.safetensors` (Qwen4's
 *   `*.dflash2_state.safetensors` included) — accounted as `stateCount` /
 *   `stateBytes`;
 * - coalesced KV block segments: `seg-<16-hex>.coldseg` — `segmentCount` /
 *   `segmentBytes`;
 * - legacy per-object KV blocks `<64-hex>.safetensors`, still written by
 *   `MLX_COLD_CACHE_MODE=per_object` — `blockCount` / `blockBytes`.
 *
 * `lock`, writer temps, quarantine files and every other foreign name are
 * ignored, exactly as in {@link scanColdCache}. The quota is the engine-reported
 * one when it is known (`quotaSource: 'engine'`); the automatic tier limit
 * depends on volume room and on the other namespaces under the same root, so
 * without an engine's figure this reports none instead of inventing one.
 */
export interface StateTierDiskInfo {
  root: string;
  exists: boolean;
  stateCount: number;
  stateBytes: number;
  segmentCount: number;
  segmentBytes: number;
  blockCount: number;
  blockBytes: number;
  /** States + segments + legacy blocks: every file the folder's quota is charged for. */
  totalBytes: number;
  quotaBytes: number;
  quotaSource: StateTierQuotaSource;
  oldestMtime: number | null;
  newestMtime: number | null;
  ageHistogram: Array<{ label: string; count: number; bytes: number }>;
  /** True when the directory walk reached EOF or the folder does not exist; false while stepping or on read error. */
  complete?: boolean;
  /** Error code (for example `EACCES`) when opening or reading the folder failed; absent on clean scans. */
  readError?: string;
}

const BUCKET_LABELS = ['<1d', '1-7d', '7-30d', '>30d'] as const;

/**
 * The on-disk block directory the running tier uses, mirroring
 * `global_cold_cache` (cold_tier.rs): `MLX_COLD_CACHE_DIR`'s `mlx-paged-v1`
 * child when the env var is set and non-empty, else `~/.cache/mlx-node/paged/v1`.
 */
function defaultColdCacheDir(): string {
  const override = process.env.MLX_COLD_CACHE_DIR;
  if (override !== undefined && override.length > 0) return join(override, MANAGED_SUBDIR);
  return join(homedir(), '.cache', 'mlx-node', 'paged', 'v1');
}

/**
 * The single root every cold-tier view resolves to: an explicit override, else
 * the running tier's own default. Exported so a caller that needs the root as a
 * VALUE — the API scoping its trace query to this cache and no other — resolves
 * the exact same string `scanColdCache` would have defaulted to, instead of
 * re-deriving it and drifting.
 */
export function coldCacheRoot(root?: string): string {
  return root ?? defaultColdCacheDir();
}

interface BlockEntry {
  path: string;
  size: number;
  mtimeMs: number;
  /** Which canonical shape matched — sidecars and segments are accounted separately. */
  kind: 'block' | 'sidecar' | 'segment';
}

/**
 * Canonical cold objects under `root`, blocks and sidecars alike. The root
 * itself is typed with `lstatSync` first: a symlinked or non-directory root is
 * refused (empty list), mirroring the native manager's opener (cold_cache.rs
 * `symlink_metadata` root check), so clear/evict can never unlink through a
 * symlinked root into foreign files. Entries are likewise typed with
 * `lstatSync`, so a symlink at an object name is never followed or counted —
 * mirroring the manager's no-follow `stat_file`, which indexes regular files
 * only. A missing or unreadable directory yields an empty list.
 */
function listBlocks(root: string, withSegments = false): BlockEntry[] {
  let rootStat: Stats;
  try {
    rootStat = lstatSync(root);
  } catch {
    return [];
  }
  if (rootStat.isSymbolicLink() || !rootStat.isDirectory()) return [];
  let names: string[];
  try {
    names = readdirSync(root);
  } catch {
    return [];
  }
  const blocks: BlockEntry[] = [];
  for (const name of names) {
    const kind = objectKind(name) ?? (withSegments && isSegmentName(name) ? 'segment' : null);
    if (kind === null) continue;
    const path = join(root, name);
    let stat: Stats;
    try {
      stat = lstatSync(path);
    } catch {
      continue;
    }
    if (!stat.isFile()) continue;
    blocks.push({ path, size: stat.size, mtimeMs: stat.mtimeMs, kind });
  }
  return blocks;
}

function directoryExists(root: string): boolean {
  try {
    return statSync(root).isDirectory();
  } catch {
    return false;
  }
}

/** `min(floor(capacity / 10), 100 GiB)`; 0 when the root cannot be stat'd. */
function quotaBytesFor(root: string): number {
  try {
    const fs = statfsSync(root);
    const capacity = fs.bsize * fs.blocks;
    return Math.min(Math.floor(capacity / 10), MAX_DEFAULT_QUOTA);
  } catch {
    return 0;
  }
}

function bucketIndex(ageMs: number): number {
  if (ageMs < DAY_MS) return 0;
  if (ageMs < 7 * DAY_MS) return 1;
  if (ageMs < 30 * DAY_MS) return 2;
  return 3;
}

function emptyHistogram(): ColdCacheDiskInfo['ageHistogram'] {
  return BUCKET_LABELS.map((label) => ({ label, count: 0, bytes: 0 }));
}

/** Read-only disk view of the cold tier. Defaults to the running-tier root. */
export function scanColdCache(root: string = defaultColdCacheDir()): ColdCacheDiskInfo {
  const histogram = emptyHistogram();
  if (!directoryExists(root)) {
    return {
      root,
      exists: false,
      entryCount: 0,
      sidecarCount: 0,
      totalBytes: 0,
      sidecarBytes: 0,
      quotaBytes: 0,
      oldestMtime: null,
      newestMtime: null,
      ageHistogram: histogram,
    };
  }

  const blocks = listBlocks(root, true);
  const now = Date.now();
  let totalBytes = 0;
  let sidecarCount = 0;
  let sidecarBytes = 0;
  let oldestMtime: number | null = null;
  let newestMtime: number | null = null;
  for (const block of blocks) {
    totalBytes += block.size;
    if (block.kind === 'sidecar') {
      sidecarCount += 1;
      sidecarBytes += block.size;
    }
    if (oldestMtime === null || block.mtimeMs < oldestMtime) oldestMtime = block.mtimeMs;
    if (newestMtime === null || block.mtimeMs > newestMtime) newestMtime = block.mtimeMs;
    const bucket = histogram[bucketIndex(now - block.mtimeMs)];
    bucket.count += 1;
    bucket.bytes += block.size;
  }

  return {
    root,
    exists: true,
    entryCount: blocks.length - sidecarCount,
    sidecarCount,
    totalBytes,
    sidecarBytes,
    quotaBytes: quotaBytesFor(root),
    oldestMtime,
    newestMtime,
    ageHistogram: histogram,
  };
}

export interface StateTierScanBudget {
  /** Remaining directory entries this request may inspect across all state tiers. */
  remainingEntries: number;
  /** Soft wall-clock deadline (epoch ms from the caller's clock) for this request. */
  deadline: number;
  /** Total entries already read in this request so at least one entry is read before deadline fires. */
  entriesRead: number;
}

export interface StateTierScanOptions {
  /** Maximum directory entries inspected per walk (default: `WALK_BUDGET`). */
  maxEntries?: number;
  /** Soft wall-clock budget per walk in ms (default: `WALK_DEADLINE_MS`). */
  deadlineMs?: number;
  /** Shared mutable budget across multiple state-tier folders in a single request. */
  budget?: StateTierScanBudget;
  /** Clock override for tests (default: `Date.now`). */
  now?: () => number;
  /** Test hook invoked whenever a filesystem walk step actually runs. */
  onWalk?: () => void;
  /** Directory opener override for tests (default: `opendirSync`). */
  openDir?: (root: string) => Dir;
}

export interface StateTierBatchItem {
  root: string;
  limitBytes: number | null;
}

export const STATE_TIER_SCAN_TTL_MS = 60_000;
export const STATE_TIER_SCAN_CACHE_MAX = 256;
export const STATE_TIER_SCAN_BATCH_CACHE_MAX = 1024;
export const OPEN_STATE_WALKS_MAX = 8;

/** Create a shared entry/time budget to pass across all state-tier scans in one request. */
export function createStateTierScanBudget(
  opts: Pick<StateTierScanOptions, 'maxEntries' | 'deadlineMs' | 'now'> = {},
): StateTierScanBudget {
  const clock = opts.now ?? Date.now;
  return {
    remainingEntries: opts.maxEntries ?? WALK_BUDGET,
    deadline: clock() + (opts.deadlineMs ?? WALK_DEADLINE_MS),
    entriesRead: 0,
  };
}

interface StateTierCacheKey {
  dev: number;
  ino: number;
  mode: number;
  dirMtimeMs: number;
  lockMtimeMs: number | null;
}

interface StateTierScanSnapshot {
  stateCount: number;
  stateBytes: number;
  segmentCount: number;
  segmentBytes: number;
  blockCount: number;
  blockBytes: number;
  totalBytes: number;
  oldestMtime: number | null;
  newestMtime: number | null;
  ageHistogram: Array<{ label: string; count: number; bytes: number }>;
}

interface OpenStateWalk extends StateTierScanSnapshot {
  dir: Dir;
  key: StateTierCacheKey;
  startedAtMs: number;
  peeked?: Dirent | null;
}

interface CompletedStateScan {
  key: StateTierCacheKey;
  snapshot: StateTierScanSnapshot;
  scannedAtMs: number;
}

interface StateTierCacheEntry {
  walk?: OpenStateWalk;
  done?: CompletedStateScan;
}

const stateTierScans = new Map<string, StateTierCacheEntry>();
let batchPendingCursor = 0;
let batchRefreshCursor = 0;

function errCodeOf(err: unknown): string {
  const code = (err as NodeJS.ErrnoException | null)?.code;
  return typeof code === 'string' && code.length > 0 ? code : 'EIO';
}

function closeStateWalk(entry: StateTierCacheEntry): void {
  const walk = entry.walk;
  entry.walk = undefined;
  if (walk === undefined) return;
  try {
    walk.dir.closeSync();
  } catch {
    // Already closed.
  }
}

function deleteStateTierEntry(root: string): void {
  const existing = stateTierScans.get(root);
  if (existing === undefined) return;
  closeStateWalk(existing);
  stateTierScans.delete(root);
}

function openStateWalkCount(): number {
  let open = 0;
  for (const entry of stateTierScans.values()) {
    if (entry.walk !== undefined) open += 1;
  }
  return open;
}

function touchStateTierEntry(
  root: string,
  entry: StateTierCacheEntry,
  maxEntries: number = STATE_TIER_SCAN_CACHE_MAX,
): void {
  if (stateTierScans.has(root)) {
    stateTierScans.delete(root);
  } else {
    while (stateTierScans.size >= maxEntries) {
      const oldest = stateTierScans.keys().next().value;
      if (oldest === undefined) break;
      deleteStateTierEntry(oldest);
    }
  }
  stateTierScans.set(root, entry);
}

/** Close open directory walks for roots no longer listed, keeping completed snapshots up to the LRU cap. */
export function pruneStateTierWalks(
  keepRoots: ReadonlySet<string>,
  maxEntries: number = STATE_TIER_SCAN_CACHE_MAX,
): void {
  for (const [root, entry] of stateTierScans) {
    if (keepRoots.has(root)) continue;
    if (entry.walk !== undefined) {
      closeStateWalk(entry);
      if (entry.done === undefined) stateTierScans.delete(root);
    }
  }
  if (stateTierScans.size > maxEntries) {
    for (const root of stateTierScans.keys()) {
      if (stateTierScans.size <= maxEntries) break;
      if (keepRoots.has(root)) continue;
      deleteStateTierEntry(root);
    }
  }
}

/** Close every open state-tier walk and forget every cached scan snapshot (worker close and tests). */
export function clearStateTierScanCache(): void {
  for (const entry of stateTierScans.values()) closeStateWalk(entry);
  stateTierScans.clear();
  batchPendingCursor = 0;
  batchRefreshCursor = 0;
}

function sameStateTierKey(a: StateTierCacheKey, b: StateTierCacheKey): boolean {
  return (
    a.dev === b.dev &&
    a.ino === b.ino &&
    a.mode === b.mode &&
    a.dirMtimeMs === b.dirMtimeMs &&
    a.lockMtimeMs === b.lockMtimeMs
  );
}

function emptyStateTierSnapshot(): StateTierScanSnapshot {
  return {
    stateCount: 0,
    stateBytes: 0,
    segmentCount: 0,
    segmentBytes: 0,
    blockCount: 0,
    blockBytes: 0,
    totalBytes: 0,
    oldestMtime: null,
    newestMtime: null,
    ageHistogram: emptyHistogram(),
  };
}

function snapshotOfWalk(walk: OpenStateWalk): StateTierScanSnapshot {
  return {
    stateCount: walk.stateCount,
    stateBytes: walk.stateBytes,
    segmentCount: walk.segmentCount,
    segmentBytes: walk.segmentBytes,
    blockCount: walk.blockCount,
    blockBytes: walk.blockBytes,
    totalBytes: walk.totalBytes,
    oldestMtime: walk.oldestMtime,
    newestMtime: walk.newestMtime,
    ageHistogram: walk.ageHistogram.map((bucket) => ({ ...bucket })),
  };
}

function buildStateTierDiskInfo(
  root: string,
  exists: boolean,
  limitBytes: number | null,
  snapshot: StateTierScanSnapshot,
  complete: boolean,
  readError?: string,
): StateTierDiskInfo {
  const quotaBytes = limitBytes !== null && Number.isFinite(limitBytes) && limitBytes > 0 ? limitBytes : 0;
  return {
    root,
    exists,
    stateCount: snapshot.stateCount,
    stateBytes: snapshot.stateBytes,
    segmentCount: snapshot.segmentCount,
    segmentBytes: snapshot.segmentBytes,
    blockCount: snapshot.blockCount,
    blockBytes: snapshot.blockBytes,
    totalBytes: snapshot.totalBytes,
    quotaBytes,
    quotaSource: quotaBytes > 0 ? 'engine' : 'none',
    oldestMtime: snapshot.oldestMtime,
    newestMtime: snapshot.newestMtime,
    ageHistogram: snapshot.ageHistogram.map((bucket) => ({ ...bucket })),
    complete,
    ...(readError !== undefined ? { readError } : {}),
  };
}

type LstatOwnDirResult = { kind: 'dir'; stat: Stats } | { kind: 'missing' } | { kind: 'error'; code: string };

function lstatOwnDir(root: string): LstatOwnDirResult {
  let rootStat: Stats | undefined;
  try {
    rootStat = lstatSync(root, { throwIfNoEntry: false });
  } catch (err) {
    const code = errCodeOf(err);
    if (code === 'ENOENT' || code === 'ENOTDIR') return { kind: 'missing' };
    return { kind: 'error', code };
  }
  if (rootStat === undefined || rootStat.isSymbolicLink() || !rootStat.isDirectory()) return { kind: 'missing' };
  return { kind: 'dir', stat: rootStat };
}

function lockMtimeOf(root: string): number | null {
  try {
    const lockStat = lstatSync(join(root, 'lock'), { throwIfNoEntry: false });
    if (lockStat !== undefined && !lockStat.isSymbolicLink() && lockStat.isFile()) return lockStat.mtimeMs;
    return null;
  } catch {
    return null;
  }
}

function createOpenStateWalk(dir: Dir, key: StateTierCacheKey, startedAtMs: number): OpenStateWalk {
  return {
    dir,
    key,
    startedAtMs,
    peeked: undefined,
    stateCount: 0,
    stateBytes: 0,
    segmentCount: 0,
    segmentBytes: 0,
    blockCount: 0,
    blockBytes: 0,
    totalBytes: 0,
    oldestMtime: null,
    newestMtime: null,
    ageHistogram: emptyHistogram(),
  };
}

function stepStateWalk(
  root: string,
  walk: OpenStateWalk,
  budget: StateTierScanBudget,
  late: () => boolean,
): { reachedEof: boolean; readError: string | undefined } {
  let stepUsed = 0;
  let reachedEof = false;
  let readError: string | undefined;
  while (budget.remainingEntries > 0 && !(budget.entriesRead > 0 && late())) {
    let item: Dirent | null;
    if (walk.peeked !== undefined) {
      item = walk.peeked;
      walk.peeked = undefined;
    } else {
      try {
        item = walk.dir.readSync();
      } catch (err) {
        readError = errCodeOf(err);
        break;
      }
    }
    if (item === null) {
      reachedEof = true;
      break;
    }
    stepUsed += 1;
    budget.remainingEntries -= 1;
    budget.entriesRead += 1;
    const kind = objectKind(item.name) ?? (isSegmentName(item.name) ? 'segment' : null);
    if (kind === null) continue;
    let stat: Stats;
    try {
      stat = lstatSync(join(root, item.name));
    } catch {
      continue;
    }
    if (!stat.isFile()) continue;
    walk.totalBytes += stat.size;
    if (kind === 'sidecar') {
      walk.stateCount += 1;
      walk.stateBytes += stat.size;
    } else if (kind === 'segment') {
      walk.segmentCount += 1;
      walk.segmentBytes += stat.size;
    } else {
      walk.blockCount += 1;
      walk.blockBytes += stat.size;
    }
    if (walk.oldestMtime === null || stat.mtimeMs < walk.oldestMtime) walk.oldestMtime = stat.mtimeMs;
    if (walk.newestMtime === null || stat.mtimeMs > walk.newestMtime) walk.newestMtime = stat.mtimeMs;
    const bucket = walk.ageHistogram[bucketIndex(walk.startedAtMs - stat.mtimeMs)]!;
    bucket.count += 1;
    bucket.bytes += stat.size;
  }
  // When stopped solely by the entry budget (not deadline), peek one Dirent without lstatSync
  // so a folder whose entry count is an exact multiple of the budget finishes on this call.
  if (!reachedEof && readError === undefined && stepUsed > 0 && budget.remainingEntries === 0 && !late()) {
    try {
      const next = walk.dir.readSync();
      if (next === null) reachedEof = true;
      else walk.peeked = next;
    } catch (err) {
      readError = errCodeOf(err);
    }
  }
  return { reachedEof, readError };
}

/**
 * Read-only disk view of a model state tier folder, counting its state files,
 * coalesced KV block segments and any legacy per-object blocks. `limitBytes` is
 * the limit a running engine reported for its open persistent tier (null when
 * none did); the reported quota is that limit and nothing else.
 */
export function scanStateTier(
  root: string,
  limitBytes: number | null = null,
  opts: StateTierScanOptions = {},
): StateTierDiskInfo {
  const probed = lstatOwnDir(root);
  if (probed.kind === 'missing') {
    return buildStateTierDiskInfo(root, false, limitBytes, emptyStateTierSnapshot(), true);
  }
  if (probed.kind === 'error') {
    return buildStateTierDiskInfo(root, true, limitBytes, emptyStateTierSnapshot(), false, probed.code);
  }
  const rootStat = probed.stat;
  const clock = opts.now ?? Date.now;
  const nowMs = clock();
  const budget: StateTierScanBudget = opts.budget ?? {
    remainingEntries: opts.maxEntries ?? WALK_BUDGET,
    deadline: nowMs + (opts.deadlineMs ?? WALK_DEADLINE_MS),
    entriesRead: 0,
  };
  const late = (): boolean => clock() >= budget.deadline;
  opts.onWalk?.();
  const openDir = opts.openDir ?? opendirSync;
  let dir: Dir;
  try {
    dir = openDir(root);
  } catch (err) {
    const code = errCodeOf(err);
    if (code === 'ENOENT' || code === 'ENOTDIR') {
      return buildStateTierDiskInfo(root, false, limitBytes, emptyStateTierSnapshot(), true);
    }
    return buildStateTierDiskInfo(root, true, limitBytes, emptyStateTierSnapshot(), false, code);
  }
  const key: StateTierCacheKey = {
    dev: rootStat.dev,
    ino: rootStat.ino,
    mode: rootStat.mode,
    dirMtimeMs: rootStat.mtimeMs,
    lockMtimeMs: null,
  };
  const walk = createOpenStateWalk(dir, key, nowMs);
  try {
    const { reachedEof, readError } = stepStateWalk(root, walk, budget, late);
    if (readError !== undefined) {
      if (readError === 'ENOENT' && lstatOwnDir(root).kind === 'missing') {
        return buildStateTierDiskInfo(root, false, limitBytes, emptyStateTierSnapshot(), true);
      }
      return buildStateTierDiskInfo(root, true, limitBytes, snapshotOfWalk(walk), false, readError);
    }
    return buildStateTierDiskInfo(root, true, limitBytes, snapshotOfWalk(walk), reachedEof);
  } finally {
    try {
      dir.closeSync();
    } catch {
      // Already closed.
    }
  }
}

function scanStateTierCachedWithCap(
  root: string,
  limitBytes: number | null,
  opts: StateTierScanOptions,
  cacheMax: number,
): StateTierDiskInfo {
  const probed = lstatOwnDir(root);
  if (probed.kind === 'missing') {
    deleteStateTierEntry(root);
    return buildStateTierDiskInfo(root, false, limitBytes, emptyStateTierSnapshot(), true);
  }
  let entry = stateTierScans.get(root);
  if (probed.kind === 'error') {
    if (entry !== undefined) {
      closeStateWalk(entry);
      if (entry.done !== undefined) {
        touchStateTierEntry(root, entry, cacheMax);
        return buildStateTierDiskInfo(root, true, limitBytes, entry.done.snapshot, false, probed.code);
      }
      stateTierScans.delete(root);
    }
    return buildStateTierDiskInfo(root, true, limitBytes, emptyStateTierSnapshot(), false, probed.code);
  }
  const rootStat = probed.stat;
  const clock = opts.now ?? Date.now;
  const nowMs = clock();
  const budget: StateTierScanBudget = opts.budget ?? {
    remainingEntries: opts.maxEntries ?? WALK_BUDGET,
    deadline: nowMs + (opts.deadlineMs ?? WALK_DEADLINE_MS),
    entriesRead: 0,
  };
  const key: StateTierCacheKey = {
    dev: rootStat.dev,
    ino: rootStat.ino,
    mode: rootStat.mode,
    dirMtimeMs: rootStat.mtimeMs,
    lockMtimeMs: lockMtimeOf(root),
  };
  if (
    entry?.done !== undefined &&
    sameStateTierKey(entry.done.key, key) &&
    nowMs >= entry.done.scannedAtMs &&
    nowMs - entry.done.scannedAtMs < STATE_TIER_SCAN_TTL_MS
  ) {
    touchStateTierEntry(root, entry, cacheMax);
    return buildStateTierDiskInfo(root, true, limitBytes, entry.done.snapshot, true);
  }

  if (
    entry?.walk !== undefined &&
    (!sameStateTierKey(entry.walk.key, key) ||
      nowMs < entry.walk.startedAtMs ||
      nowMs - entry.walk.startedAtMs >= STATE_TIER_SCAN_TTL_MS)
  ) {
    closeStateWalk(entry);
  }

  const late = (): boolean => clock() >= budget.deadline;
  if (budget.remainingEntries <= 0 || (budget.entriesRead > 0 && late())) {
    if (entry?.walk !== undefined) {
      touchStateTierEntry(root, entry, cacheMax);
      return buildStateTierDiskInfo(root, true, limitBytes, snapshotOfWalk(entry.walk), false);
    }
    if (entry?.done !== undefined) {
      touchStateTierEntry(root, entry, cacheMax);
      return buildStateTierDiskInfo(root, true, limitBytes, entry.done.snapshot, false);
    }
    if (entry !== undefined) stateTierScans.delete(root);
    return buildStateTierDiskInfo(root, true, limitBytes, emptyStateTierSnapshot(), false);
  }

  if (entry === undefined) {
    entry = {};
  }

  if (entry.walk === undefined) {
    if (openStateWalkCount() >= OPEN_STATE_WALKS_MAX) {
      if (entry.done !== undefined) {
        touchStateTierEntry(root, entry, cacheMax);
        return buildStateTierDiskInfo(root, true, limitBytes, entry.done.snapshot, false);
      }
      if (stateTierScans.get(root) === entry) stateTierScans.delete(root);
      return buildStateTierDiskInfo(root, true, limitBytes, emptyStateTierSnapshot(), false);
    }
    const openDir = opts.openDir ?? opendirSync;
    let dir: Dir;
    try {
      dir = openDir(root);
    } catch (err) {
      const code = errCodeOf(err);
      if (code === 'ENOENT' || code === 'ENOTDIR') {
        deleteStateTierEntry(root);
        return buildStateTierDiskInfo(root, false, limitBytes, emptyStateTierSnapshot(), true);
      }
      closeStateWalk(entry);
      if (entry.done !== undefined) {
        touchStateTierEntry(root, entry, cacheMax);
        return buildStateTierDiskInfo(root, true, limitBytes, entry.done.snapshot, false, code);
      }
      deleteStateTierEntry(root);
      return buildStateTierDiskInfo(root, true, limitBytes, emptyStateTierSnapshot(), false, code);
    }
    entry.walk = createOpenStateWalk(dir, key, nowMs);
  }

  touchStateTierEntry(root, entry, cacheMax);
  opts.onWalk?.();
  const walk = entry.walk;
  const { reachedEof, readError } = stepStateWalk(root, walk, budget, late);
  const snapshot = snapshotOfWalk(walk);

  if (reachedEof) {
    closeStateWalk(entry);
    entry.done = { key: walk.key, snapshot, scannedAtMs: clock() };
    return buildStateTierDiskInfo(root, true, limitBytes, snapshot, true);
  }
  if (readError !== undefined) {
    closeStateWalk(entry);
    if (readError === 'ENOENT' && lstatOwnDir(root).kind === 'missing') {
      deleteStateTierEntry(root);
      return buildStateTierDiskInfo(root, false, limitBytes, emptyStateTierSnapshot(), true);
    }
    if (entry.done !== undefined) {
      touchStateTierEntry(root, entry, cacheMax);
      return buildStateTierDiskInfo(root, true, limitBytes, entry.done.snapshot, false, readError);
    }
    deleteStateTierEntry(root);
    return buildStateTierDiskInfo(root, true, limitBytes, snapshot, false, readError);
  }
  return buildStateTierDiskInfo(root, true, limitBytes, snapshot, false);
}

/**
 * Bounded, resumable, mtime-cached state tier scan used by `GET /api/cache`
 * live polling. Completed snapshots are reused while `(dev, ino, mode,
 * dirMtimeMs, lockMtimeMs)` matches and the snapshot is younger than
 * {@link STATE_TIER_SCAN_TTL_MS}. When a folder exceeds the per-request entry
 * or time budget, the open `Dir` cursor is retained and resumed on the next
 * call while reporting `complete: false` until EOF is reached.
 */
export function scanStateTierCached(
  root: string,
  limitBytes: number | null = null,
  opts: StateTierScanOptions = {},
): StateTierDiskInfo {
  return scanStateTierCachedWithCap(root, limitBytes, opts, STATE_TIER_SCAN_CACHE_MAX);
}

/**
 * Fair batch scanner for all state-tier folders in one `GET /api/cache`
 * request:
 * - scales cache capacity up to `min(items.length, 1024)` so active folders
 *   never evict each other in an LRU cycle,
 * - spends the shared budget on unvisited/in-progress folders (Group 1) ahead
 *   of folders that already have a completed snapshot (Group 2),
 * - rotates round-robin cursors past folders that consumed budget so a
 *   continuously mutating folder can never starve later folders,
 * - returns results in the exact input order.
 */
export function scanStateTiersBatch(
  items: readonly StateTierBatchItem[],
  opts: StateTierScanOptions = {},
): StateTierDiskInfo[] {
  const activeRoots = new Set(items.map((item) => item.root));
  const cacheMax = Math.max(STATE_TIER_SCAN_CACHE_MAX, Math.min(items.length, STATE_TIER_SCAN_BATCH_CACHE_MAX));
  pruneStateTierWalks(activeRoots, cacheMax);
  if (items.length === 0) return [];

  const budget = opts.budget ?? createStateTierScanBudget(opts);
  const scanOpts: StateTierScanOptions = { ...opts, budget };
  const results = Array.from<StateTierDiskInfo>({ length: items.length });

  const pendingIndices: number[] = [];
  const doneIndices: number[] = [];
  for (let i = 0; i < items.length; i += 1) {
    if (stateTierScans.get(items[i]!.root)?.done === undefined) {
      pendingIndices.push(i);
    } else {
      doneIndices.push(i);
    }
  }

  const runGroup = (indices: readonly number[], cursor: number): number => {
    if (indices.length === 0) return cursor;
    const start = cursor % indices.length;
    let lastConsumedPos = -1;
    for (let offset = 0; offset < indices.length; offset += 1) {
      const pos = (start + offset) % indices.length;
      const idx = indices[pos]!;
      const item = items[idx]!;
      const beforeRead = budget.entriesRead;
      results[idx] = scanStateTierCachedWithCap(item.root, item.limitBytes, scanOpts, cacheMax);
      if (budget.entriesRead > beforeRead) lastConsumedPos = pos;
    }
    return lastConsumedPos >= 0 ? (lastConsumedPos + 1) % indices.length : start;
  };

  batchPendingCursor = runGroup(pendingIndices, batchPendingCursor);
  batchRefreshCursor = runGroup(doneIndices, batchRefreshCursor);

  return results;
}

// On darwin, `open(2)` supports `O_EXLOCK` (`flock(2)` exclusive lock), sharing the
// exact kernel lock table with native `ColdCacheManager`'s `flock(LOCK_EX | LOCK_NB)`
// active-segment lock (`crates/mlx-paged-attn/src/cold_cache/aligned_io.rs`).
const O_EXLOCK = 0x20;

/**
 * Whether this platform can acquire an atomic OS exclusive `flock(2)` lock on a
 * `.coldseg` segment in pure Node.js before unlinking it. Mirrors
 * `canLockNamespaces()` in `prefix-cache.ts`: only `darwin` exposes `O_EXLOCK`
 * via `node:fs`; on other platforms `.coldseg` files are left untouched so an
 * active native writer's segment is never unlinked mid-append.
 */
export function canLockColdSegments(): boolean {
  return process.platform === 'darwin';
}

export interface ColdCacheDeleteOptions {
  /** Override platform segment-lock capability check (tests). */
  canLockSegments?: boolean;
}

function sameFileIdentity(a: Stats, b: Stats): boolean {
  return a.dev === b.dev && a.ino === b.ino;
}

function rootStillAnchored(root: string, anchor: Stats): boolean {
  const probed = lstatOwnDir(root);
  return probed.kind === 'dir' && sameFileIdentity(probed.stat, anchor);
}

/**
 * Safely unlink a `.coldseg` segment ONLY after acquiring the per-open-file-description
 * exclusive `flock(2)` lock (`O_EXLOCK | O_NONBLOCK` on darwin) and verifying under
 * that lock that:
 * 1. no active native `ColdCacheManager` writer holds `flock(LOCK_EX)` on the file,
 * 2. the root directory is still the same non-symlink directory,
 * 3. the path still names the exact locked regular file `(dev, ino)` (not a symlink or
 *    replacement segment), and
 * 4. when `cutoffMs` is given (`evictOlderThan`), the locked file's `mtimeMs` is still
 *    strictly older than `cutoffMs`.
 *
 * Returns the unlinked file's byte size on success, or `null` when skipped (active
 * writer lock held, non-locking platform, symlink/replaced path, fresh mtime, or I/O error).
 */
function tryUnlinkColdSegment(
  root: string,
  rootAnchor: Stats,
  path: string,
  cutoffMs: number | undefined,
  canLock: boolean,
): number | null {
  if (!canLock || process.platform !== 'darwin') return null;
  let fd: number;
  try {
    fd = openSync(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK | O_EXLOCK);
  } catch {
    // EAGAIN/EWOULDBLOCK when an active native ColdCacheManager holds LOCK_EX,
    // ENOENT if vanished, ELOOP/EISDIR if replaced with symlink/directory: skip.
    return null;
  }
  try {
    const opened = fstatSync(fd);
    if (!opened.isFile()) return null;
    if (cutoffMs !== undefined && opened.mtimeMs >= cutoffMs) return null;
    if (!rootStillAnchored(root, rootAnchor)) return null;
    const at = lstatSync(path);
    if (at.isSymbolicLink() || !at.isFile() || !sameFileIdentity(at, opened)) return null;
    unlinkSync(path);
    return opened.size;
  } catch {
    return null;
  } finally {
    try {
      closeSync(fd);
    } catch {
      // Already closed.
    }
  }
}

/**
 * Remove every canonical cold object under `root` — per-object KV blocks,
 * unlocked coalesced `.coldseg` KV segments, and sidecars alike, since a
 * sidecar whose blocks are gone is unusable and would only occupy quota —
 * leaving `lock`, active locked `.coldseg` segments, quarantine, writer-temp
 * (`.seg-*.tmp`, `.*.tmp`), and any foreign file untouched.
 *
 * Each `.coldseg` segment is unlinked ONLY while holding the same exclusive
 * `flock(2)` lock native `ColdCacheManager` holds on its active append target
 * (`O_EXLOCK | O_NONBLOCK` on darwin; skipped on platforms where pure Node.js
 * cannot take that lock). Only files actually unlinked are counted, so a
 * concurrent removal or locked active segment never inflates the totals. A
 * missing root is a no-op.
 */
export function clearColdCache(
  root: string = defaultColdCacheDir(),
  opts: ColdCacheDeleteOptions = {},
): { removed: number; freedBytes: number } {
  const probed = lstatOwnDir(root);
  if (probed.kind !== 'dir') return { removed: 0, freedBytes: 0 };
  const canLock = opts.canLockSegments ?? canLockColdSegments();
  let removed = 0;
  let freedBytes = 0;
  for (const block of listBlocks(root, true)) {
    if (block.kind === 'segment') {
      const freed = tryUnlinkColdSegment(root, probed.stat, block.path, undefined, canLock);
      if (freed !== null) {
        removed += 1;
        freedBytes += freed;
      }
      continue;
    }
    try {
      if (!rootStillAnchored(root, probed.stat)) break;
      unlinkSync(block.path);
      removed += 1;
      freedBytes += block.size;
    } catch {
      // Vanished or unremovable: leave accounting to the files we truly cleared.
    }
  }
  return { removed, freedBytes };
}

/**
 * Remove canonical cold objects (blocks, unlocked `.coldseg` segments, and
 * sidecars) whose mtime is strictly older than `days` ago, leaving newer
 * objects, active locked `.coldseg` segments, `lock`, writer temps, and every
 * foreign file in place. A sidecar evicted ahead of its blocks is safe: the
 * restore path reconciles the candidate prefix down to the last boundary a
 * sidecar still backs. A missing root is a no-op.
 */
export function evictOlderThan(
  days: number,
  root: string = defaultColdCacheDir(),
  opts: ColdCacheDeleteOptions = {},
): { removed: number; freedBytes: number } {
  const probed = lstatOwnDir(root);
  if (probed.kind !== 'dir') return { removed: 0, freedBytes: 0 };
  const canLock = opts.canLockSegments ?? canLockColdSegments();
  const cutoff = Date.now() - days * DAY_MS;
  let removed = 0;
  let freedBytes = 0;
  for (const block of listBlocks(root, true)) {
    if (block.mtimeMs >= cutoff) continue;
    if (block.kind === 'segment') {
      const freed = tryUnlinkColdSegment(root, probed.stat, block.path, cutoff, canLock);
      if (freed !== null) {
        removed += 1;
        freedBytes += freed;
      }
      continue;
    }
    try {
      if (!rootStillAnchored(root, probed.stat)) break;
      unlinkSync(block.path);
      removed += 1;
      freedBytes += block.size;
    } catch {
      // Vanished or unremovable: skip.
    }
  }
  return { removed, freedBytes };
}
