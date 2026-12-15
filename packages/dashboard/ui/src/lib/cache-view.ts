/**
 * Pure view-model helpers for the unified Cache page, Overview storage tile,
 * and Overview health checks. Zero UI imports so Node vitest suites can test
 * every rule directly.
 */

import { coldObjectCounts, coldWindowTotals } from './cold-tier';
import { formatBytes, formatCount, formatCountNoun, formatNumber, formatPercent } from './format';
import type {
  CacheResponse,
  CacheStateTier,
  CacheTrendRow,
  CacheUnrootedFaults,
  ColdTierHealth,
  HostKind,
  PrefixCacheNamespace,
  PrefixCacheResponse,
  PrefixCacheRoot,
  PrefixLockState,
  StateTierDiskInfo,
} from './types';

export type CacheScopeId = 'all' | 'paged' | `state:${string}`;

export interface AgeBucket {
  label: string;
  count: number;
  bytes: number;
}

export interface WindowTotals {
  hits: number;
  misses: number;
  bytesWritten: number;
  bytesRestored: number;
}

export interface StateCacheEntry {
  id: `state:${string}`;
  kind: 'state';
  namespace: string;
  /** User-facing folder path (for display and copy). */
  root: string;
  /** Canonical path when known (for hover title). */
  canonicalRoot: string;
  /** Parent prefix-cache root folder (required for stepped deletion), or null if not in `/cache/prefix`. */
  parentRoot: string | null;
  isDefaultRoot: boolean;
  engineNote: string | null;
  model: string | null;
  label: string;
  lock: PrefixLockState;
  live: boolean;
  exists: boolean;
  openedMs: number | null;
  lastUsedMs: number | null;
  measuredAtMs: number | null;
  complete: boolean;
  readError: string | null;
  bytes: number;
  objects: number;
  files: number;
  stateCount: number;
  stateBytes: number;
  segmentCount: number;
  segmentBytes: number;
  blockCount: number;
  blockBytes: number;
  quotaBytes: number;
  quotaSource: StateTierDiskInfo['quotaSource'];
  oldestMtime: number | null;
  newestMtime: number | null;
  hasAgeData: boolean;
  ageHistogram: AgeBucket[];
  trend: CacheTrendRow[];
  totals: WindowTotals;
  health: ColdTierHealth;
  deletable: boolean;
}

export interface PagedCacheEntry {
  id: 'paged';
  kind: 'paged';
  label: string;
  root: string;
  canonicalRoot: string;
  isDefaultRoot: true;
  engineNote: null;
  exists: boolean;
  complete: true;
  bytes: number;
  objects: number;
  entryCount: number;
  sidecarCount: number;
  sidecarBytes: number;
  blockBytes: number;
  quotaBytes: number;
  oldestMtime: number | null;
  newestMtime: number | null;
  lastUsedMs: number | null;
  ageHistogram: AgeBucket[];
  trend: CacheTrendRow[];
  totals: WindowTotals;
  health: ColdTierHealth;
  active: boolean;
}

export type UnifiedCacheEntry = StateCacheEntry | PagedCacheEntry;

export interface PrefixRootError {
  root: string;
  code: string;
}

export interface CacheInventory {
  entries: UnifiedCacheEntry[];
  stateEntries: StateCacheEntry[];
  historicalStateTiers: CacheStateTier[];
  pagedEntry: PagedCacheEntry | null;
  volume: { availableBytes: number; sizeBytes: number } | null;
  canLock: boolean;
  counting: boolean;
  prefixErrors: PrefixRootError[];
  truncated: boolean;
}

export interface CacheView {
  scopeId: CacheScopeId;
  kind: 'all' | 'paged' | 'state';
  selectedEntry: UnifiedCacheEntry | null;
  pagedEntry: PagedCacheEntry | null;
  label: string;
  path: string | null;
  canonicalPath: string | null;
  exists: boolean;
  totalBytes: number;
  quotaBytes: number;
  usageHint: string;
  objects: number;
  objectsHint: string;
  totals: WindowTotals;
  oldestMtime: number | null;
  newestMtime: number | null;
  ageDataStatus: 'available' | 'partial' | 'unavailable';
  ageHistogram: AgeBucket[];
  trend: CacheTrendRow[];
  health: ColdTierHealth;
  showSidecarHealth: boolean;
  canEvictByAge: boolean;
  evictHistogram: AgeBucket[];
  excludedNotes: string[];
  excludedLookups: number;
  modelStateLookups: number;
}

export interface CombinedCacheSummary {
  totalBytes: number;
  objects: number;
  hits: number;
  misses: number;
  lookups: number;
  quotaBytes: number;
  health: ColdTierHealth;
}

const BUCKET_LABELS = ['<1d', '1-7d', '7-30d', '>30d'] as const;

const HOST_WORD: Record<HostKind, string> = {
  desktop: 'Portato',
  serve: 'mlx serve',
  launch: 'mlx launch',
  embedded: 'embedded',
};

function plural(n: number, one: string, many: string): string {
  return n === 1 ? one : many;
}

/** Strip trailing path separators without collapsing root paths (`/` or `C:\`). */
export function stripTrailingSep(path: string): string {
  const isWindows = path.includes('\\') && !path.includes('/');
  const sep = isWindows ? '\\' : '/';
  let end = path.length;
  while (end > 1) {
    if (path[end - 1] !== sep) break;
    if (isWindows && end === 3 && path[1] === ':') break;
    end -= 1;
  }
  return end === path.length ? path : path.slice(0, end);
}

/** Join a parent cache root and a child namespace folder using the root's separator style. */
export function joinPath(parent: string, child: string): string {
  const sep = parent.includes('\\') && !parent.includes('/') ? '\\' : '/';
  const base = stripTrailingSep(parent);
  return base.endsWith(sep) ? `${base}${child}` : `${base}${sep}${child}`;
}

/** Shortened 32-hex namespace display (`62132159…c211955d`). */
export function shortNamespace(namespace: string): string {
  if (namespace.length <= 16) return namespace;
  return `${namespace.slice(0, 8)}…${namespace.slice(-8)}`;
}

export function emptyAgeHistogram(): AgeBucket[] {
  return BUCKET_LABELS.map((label) => ({ label, count: 0, bytes: 0 }));
}

export function emptyColdTierHealth(): ColdTierHealth {
  return {
    enqueued: 0,
    queueDrops: 0,
    evictions: 0,
    corruptions: 0,
    corruptionsTotal: 0,
    queueDropsTotal: 0,
    writeErrors: 0,
    writeErrorsTotal: 0,
    restoreDeclines: 0,
    sidecarCaptureReached: 0,
    sidecarChainEmpty: 0,
    sidecarBoundarySkips: 0,
    sidecarAlreadyPersisted: 0,
    sidecarEnqueued: 0,
    sidecarQueueDrops: 0,
    sidecarInstalled: 0,
  };
}

/** Sum per-turn delta counters and take MAX of cumulative `*Total` counters. */
export function mergeHealth(list: readonly ColdTierHealth[]): ColdTierHealth {
  const out = emptyColdTierHealth();
  for (const h of list) {
    out.enqueued += h.enqueued;
    out.queueDrops += h.queueDrops;
    out.evictions += h.evictions;
    out.corruptions += h.corruptions;
    out.corruptionsTotal = Math.max(out.corruptionsTotal, h.corruptionsTotal);
    out.queueDropsTotal = Math.max(out.queueDropsTotal, h.queueDropsTotal);
    out.writeErrors += h.writeErrors;
    out.writeErrorsTotal = Math.max(out.writeErrorsTotal, h.writeErrorsTotal);
    out.restoreDeclines += h.restoreDeclines;
    out.sidecarCaptureReached += h.sidecarCaptureReached;
    out.sidecarChainEmpty += h.sidecarChainEmpty;
    out.sidecarBoundarySkips += h.sidecarBoundarySkips;
    out.sidecarAlreadyPersisted += h.sidecarAlreadyPersisted;
    out.sidecarEnqueued += h.sidecarEnqueued;
    out.sidecarQueueDrops += h.sidecarQueueDrops;
    out.sidecarInstalled += h.sidecarInstalled;
  }
  return out;
}

/** Merge daily trend rows across caches by day start `t`, sorted ascending. */
export function mergeTrends(lists: readonly (readonly CacheTrendRow[])[]): CacheTrendRow[] {
  const byDay = new Map<number, CacheTrendRow>();
  for (const rows of lists) {
    for (const row of rows) {
      const seen = byDay.get(row.t);
      if (seen === undefined) {
        byDay.set(row.t, {
          t: row.t,
          hits: row.hits,
          misses: row.misses,
          bytesWritten: row.bytesWritten,
          bytesRestored: row.bytesRestored,
        });
      } else {
        seen.hits += row.hits;
        seen.misses += row.misses;
        seen.bytesWritten += row.bytesWritten;
        seen.bytesRestored += row.bytesRestored;
      }
    }
  }
  return [...byDay.values()].sort((a, b) => a.t - b.t);
}

/** Merge 4-bucket age histograms across caches. */
export function mergeAgeHistograms(lists: readonly (readonly AgeBucket[])[]): AgeBucket[] {
  const out = emptyAgeHistogram();
  for (const buckets of lists) {
    for (let i = 0; i < out.length && i < buckets.length; i += 1) {
      out[i]!.count += buckets[i]!.count;
      out[i]!.bytes += buckets[i]!.bytes;
    }
  }
  return out;
}

function minNullable(values: readonly (number | null)[]): number | null {
  let best: number | null = null;
  for (const value of values) {
    if (value !== null && (best === null || value < best)) best = value;
  }
  return best;
}

function maxNullable(values: readonly (number | null)[]): number | null {
  let best: number | null = null;
  for (const value of values) {
    if (value !== null && (best === null || value > best)) best = value;
  }
  return best;
}

function engineNoteOf(root: PrefixCacheRoot): string | null {
  if (root.isDefault) return null;
  const engine = root.engines[0];
  if (engine === undefined) return null;
  return `${HOST_WORD[engine.host]} engine, pid ${String(engine.pid)}`;
}

function unrootedFaultsHealth(faults: CacheUnrootedFaults | undefined): ColdTierHealth | null {
  if (faults === undefined) return null;
  return {
    ...emptyColdTierHealth(),
    writeErrors: faults.writeErrors,
    writeErrorsTotal: faults.writeErrorsTotal,
    corruptions: faults.corruptions,
    corruptionsTotal: faults.corruptionsTotal,
    queueDrops: faults.queueDrops,
    queueDropsTotal: faults.queueDropsTotal,
  };
}

interface PrefixRecord {
  rootObj: PrefixCacheRoot;
  ns: PrefixCacheNamespace;
  folderPath: string;
  canonicalFolderPath: string;
  matched: boolean;
}

function makeStateEntry(
  stateTier: CacheStateTier | null,
  prefixRec: PrefixRecord | null,
  canLock: boolean,
  starts: readonly number[],
): StateCacheEntry {
  const namespace = stateTier?.namespace ?? prefixRec!.ns.namespace;
  const folderPath = prefixRec?.folderPath ?? stateTier!.root;
  const canonicalRoot = stateTier?.root ?? prefixRec!.canonicalFolderPath;
  const parentRoot = prefixRec?.rootObj.root ?? null;
  const isDefaultRoot = prefixRec?.rootObj.isDefault ?? true;
  const engineNote = prefixRec === null ? null : engineNoteOf(prefixRec.rootObj);
  const model = prefixRec?.ns.model ?? stateTier?.model ?? null;
  const label = model ?? shortNamespace(namespace);
  const lock: PrefixLockState = prefixRec !== null ? prefixRec.ns.lock : stateTier?.live === true ? 'held' : 'unknown';
  const live = stateTier?.live === true || lock === 'held';
  const exists = stateTier !== null ? stateTier.disk.exists : true;
  const openedMs = prefixRec?.ns.openedMs ?? null;
  const lastUsedMs = prefixRec?.ns.lastUsedMs ?? stateTier?.disk.newestMtime ?? null;
  const measuredAtMs = prefixRec?.ns.measuredAtMs ?? null;
  const readError = stateTier?.disk.readError ?? null;
  const hasReadError = readError !== null;
  const complete = (prefixRec?.ns.complete ?? true) && (stateTier?.disk.complete ?? true);

  const stateCount = stateTier?.disk.stateCount ?? 0;
  const stateBytes = stateTier?.disk.stateBytes ?? 0;
  const segmentCount = stateTier?.disk.segmentCount ?? 0;
  const segmentBytes = stateTier?.disk.segmentBytes ?? 0;
  const blockCount = stateTier?.disk.blockCount ?? 0;
  const blockBytes = stateTier?.disk.blockBytes ?? 0;
  const stateScannedObjects = stateCount + segmentCount + blockCount;

  const bytes =
    stateTier !== null && stateTier.disk.exists && (!hasReadError || stateTier.disk.totalBytes > 0)
      ? stateTier.disk.totalBytes
      : (prefixRec?.ns.bytes ?? stateTier?.disk.totalBytes ?? 0);
  const objects =
    stateTier !== null && (!hasReadError || stateScannedObjects > 0) ? stateScannedObjects : (prefixRec?.ns.files ?? 0);
  const files = prefixRec?.ns.files ?? objects;
  const quotaBytes = stateTier?.disk.quotaBytes ?? 0;
  const quotaSource = stateTier?.disk.quotaSource ?? 'none';
  const oldestMtime = stateTier?.disk.oldestMtime ?? null;
  const newestMtime = stateTier?.disk.newestMtime ?? prefixRec?.ns.lastUsedMs ?? null;
  const hasAgeData = stateTier !== null && !hasReadError && stateTier.disk.ageHistogram.length > 0;
  const ageHistogram = hasAgeData ? stateTier.disk.ageHistogram.map((bucket) => ({ ...bucket })) : emptyAgeHistogram();
  const trend = stateTier?.trend ?? [];
  const totals = coldWindowTotals(trend, starts);
  const health = stateTier?.health ?? emptyColdTierHealth();
  const deletable = canLock && lock === 'free' && openedMs !== null && parentRoot !== null;

  return {
    id: `state:${canonicalRoot}`,
    kind: 'state',
    namespace,
    root: folderPath,
    canonicalRoot,
    parentRoot,
    isDefaultRoot,
    engineNote,
    model,
    label,
    lock,
    live,
    exists,
    openedMs,
    lastUsedMs,
    measuredAtMs,
    complete,
    readError,
    bytes,
    objects,
    files,
    stateCount,
    stateBytes,
    segmentCount,
    segmentBytes,
    blockCount,
    blockBytes,
    quotaBytes,
    quotaSource,
    oldestMtime,
    newestMtime,
    hasAgeData,
    ageHistogram,
    trend,
    totals,
    health,
    deletable,
  };
}

/**
 * Join `cache.stateTiers` and `prefix.roots[].namespaces[]` into one deduplicated
 * inventory alongside the shared paged cache entry.
 */
export function buildCacheInventory(
  cache: CacheResponse | undefined,
  prefix: PrefixCacheResponse | undefined,
  starts: readonly number[],
): CacheInventory {
  const canLock = prefix?.canLock ?? true;
  const prefixRoots = prefix?.roots ?? [];

  const prefixErrors: PrefixRootError[] = [];
  let truncated = false;
  for (const root of prefixRoots) {
    if (root.readError !== null) prefixErrors.push({ root: root.root, code: root.readError });
    if (root.truncated) truncated = true;
  }

  const volume =
    prefixRoots.find((root) => root.isDefault && root.volume !== null)?.volume ??
    prefixRoots.find((root) => root.volume !== null)?.volume ??
    null;

  const prefixRecords: PrefixRecord[] = [];
  const prefixByPath = new Map<string, PrefixRecord>();
  for (const rootObj of prefixRoots) {
    const canonicalBase =
      rootObj.canonicalRoot !== undefined && rootObj.canonicalRoot.length > 0 ? rootObj.canonicalRoot : rootObj.root;
    for (const ns of rootObj.namespaces) {
      const folderPath = joinPath(rootObj.root, ns.namespace);
      const canonicalFolderPath =
        ns.canonicalFolder !== undefined && ns.canonicalFolder.length > 0
          ? ns.canonicalFolder
          : joinPath(canonicalBase, ns.namespace);
      const rec: PrefixRecord = {
        rootObj,
        ns,
        folderPath,
        canonicalFolderPath,
        matched: false,
      };
      prefixRecords.push(rec);
      if (!prefixByPath.has(canonicalFolderPath)) prefixByPath.set(canonicalFolderPath, rec);
    }
  }

  const rawStateEntries: StateCacheEntry[] = [];
  const historicalStateTiers: CacheStateTier[] = [];
  for (const tier of cache?.stateTiers ?? []) {
    const candidate = prefixByPath.get(tier.root);
    const match = candidate !== undefined && !candidate.matched ? candidate : null;
    if (match !== null) match.matched = true;
    if (match === null && !tier.disk.exists && !tier.live) {
      historicalStateTiers.push(tier);
      continue;
    }
    rawStateEntries.push(makeStateEntry(tier, match, canLock, starts));
  }

  for (const rec of prefixRecords) {
    if (rec.matched) continue;
    rawStateEntries.push(makeStateEntry(null, rec, canLock, starts));
  }

  const stateEntries: StateCacheEntry[] = rawStateEntries.sort(
    (a, b) =>
      Number(b.live) - Number(a.live) ||
      b.bytes - a.bytes ||
      a.label.localeCompare(b.label) ||
      a.root.localeCompare(b.root),
  );
  const counting =
    (prefix?.counting ?? false) || stateEntries.some((entry) => !entry.complete && entry.readError === null);

  let pagedEntry: PagedCacheEntry | null = null;
  if (cache !== undefined) {
    const counts = coldObjectCounts(cache.disk);
    const totals = coldWindowTotals(cache.trend, starts);
    const lookups = totals.hits + totals.misses;
    pagedEntry = {
      id: 'paged',
      kind: 'paged',
      label: 'Shared paged cache',
      root: cache.disk.root,
      canonicalRoot: cache.scope?.root ?? cache.disk.root,
      isDefaultRoot: true,
      engineNote: null,
      exists: cache.disk.exists,
      complete: true,
      bytes: cache.disk.totalBytes,
      objects: counts.objects,
      entryCount: counts.blocks,
      sidecarCount: counts.sidecars,
      sidecarBytes: cache.disk.sidecarBytes,
      blockBytes: Math.max(0, cache.disk.totalBytes - cache.disk.sidecarBytes),
      quotaBytes: cache.disk.quotaBytes,
      oldestMtime: cache.disk.oldestMtime,
      newestMtime: cache.disk.newestMtime,
      lastUsedMs: cache.disk.newestMtime,
      ageHistogram:
        cache.disk.ageHistogram.length > 0
          ? cache.disk.ageHistogram.map((bucket) => ({ ...bucket }))
          : emptyAgeHistogram(),
      trend: cache.trend,
      totals,
      health: cache.health,
      active: counts.objects > 0 || lookups > 0,
    };
  }

  const entries: UnifiedCacheEntry[] = pagedEntry === null ? [...stateEntries] : [...stateEntries, pagedEntry];

  return {
    entries,
    stateEntries,
    historicalStateTiers,
    pagedEntry,
    volume,
    canLock,
    counting,
    prefixErrors,
    truncated,
  };
}

/** Resolve a `?cache=` URL parameter against the known cache entries. */
export function resolveCacheScope(raw: string | null, entries: readonly UnifiedCacheEntry[]): CacheScopeId {
  if (raw === 'paged') return 'paged';
  if (raw !== null && raw.startsWith('state:') && entries.some((entry) => entry.id === raw)) {
    return raw as CacheScopeId;
  }
  return 'all';
}

function honestCombinedQuota(
  pagedBytes: number,
  pagedObjects: number,
  pagedQuotaBytes: number,
  states: ReadonlyArray<{ bytes: number; objects: number; quotaBytes: number }>,
): number {
  const hasPagedData = pagedBytes > 0 || pagedObjects > 0;
  const activeStates = states.filter((state) => state.bytes > 0 || state.objects > 0 || state.quotaBytes > 0);
  if (activeStates.length === 0) return pagedQuotaBytes;
  if (!hasPagedData && activeStates.length === 1 && activeStates[0]!.quotaBytes > 0) {
    return activeStates[0]!.quotaBytes;
  }
  return 0;
}

function stateBytesBreakdown(entry: StateCacheEntry): string | null {
  const parts: string[] = [];
  if (entry.segmentBytes > 0) parts.push(`${formatBytes(entry.segmentBytes)} segments`);
  if (entry.stateBytes > 0) parts.push(`${formatBytes(entry.stateBytes)} state`);
  if (entry.blockBytes > 0) parts.push(`${formatBytes(entry.blockBytes)} blocks`);
  if (parts.length > 0) {
    if (entry.complete) return parts.join(' + ');
    return entry.readError !== null
      ? `${parts.join(' + ')} (could not read: ${entry.readError})`
      : `${parts.join(' + ')} (counting…)`;
  }
  if (!entry.complete) {
    return entry.readError !== null ? `could not read folder (${entry.readError})` : 'counting files…';
  }
  return null;
}

function stateObjectsHint(entry: StateCacheEntry): string {
  const parts: string[] = [];
  if (entry.segmentCount > 0) parts.push(formatCountNoun(entry.segmentCount, 'segment', 'segments', formatCount));
  if (entry.stateCount > 0) parts.push(formatCountNoun(entry.stateCount, 'state file', 'state files', formatCount));
  if (entry.blockCount > 0) parts.push(formatCountNoun(entry.blockCount, 'block', 'blocks', formatCount));
  const suffix = entry.complete
    ? ''
    : entry.readError !== null
      ? ` (could not read: ${entry.readError})`
      : ' (counting…)';
  if (parts.length > 0) return `${parts.join(' · ')}${suffix}`;
  if (entry.files > 0) {
    return `${formatCountNoun(entry.files, 'file', 'files', formatCount)}${suffix}`;
  }
  if (!entry.complete) {
    return entry.readError !== null ? `could not read folder (${entry.readError})` : 'counting files…';
  }
  return 'empty cache';
}

function pagedUsageHint(paged: PagedCacheEntry): string {
  const quotaText =
    paged.quotaBytes > 0
      ? `${formatPercent(Math.min(1, paged.bytes / paged.quotaBytes))} of ${formatBytes(paged.quotaBytes)} quota`
      : 'no quota available';
  return `${quotaText} · ${formatBytes(paged.blockBytes)} blocks + ${formatBytes(paged.sidecarBytes)} sidecars`;
}

function pagedObjectsHint(paged: PagedCacheEntry): string {
  return `${formatCount(paged.entryCount)} prefix ${plural(paged.entryCount, 'block', 'blocks')} · ${formatCount(paged.sidecarCount)} state ${plural(paged.sidecarCount, 'sidecar', 'sidecars')}`;
}

function genuineExcludedNotes(cache: CacheResponse | undefined): { notes: string[]; lookups: number } {
  const scope = cache?.scope;
  if (scope === undefined) return { notes: [], lookups: 0 };
  const notes: string[] = [];
  const windowDays = scope.trendWindowDays ?? 30;
  const legacy = scope.legacy;
  const otherRoots = scope.otherRoots;
  const unattributed = scope.unattributed;
  if (legacy !== undefined && legacy.turns > 0) {
    notes.push(
      `${formatNumber(legacy.turns)} ${plural(legacy.turns, 'turn', 'turns')} recorded before cache attribution existed (${formatCountNoun(legacy.hits, 'hit', 'hits')} · ${formatCountNoun(legacy.misses, 'miss', 'misses')}) ${plural(legacy.turns, 'is', 'are')} excluded; they age out within ${String(windowDays)} days.`,
    );
  }
  if (otherRoots !== undefined && otherRoots.turns > 0) {
    notes.push(
      `${formatNumber(otherRoots.turns)} ${plural(otherRoots.turns, 'turn', 'turns')} ran against a different cache directory (${formatCountNoun(otherRoots.hits, 'hit', 'hits')} · ${formatCountNoun(otherRoots.misses, 'miss', 'misses')}) and ${plural(otherRoots.turns, 'is', 'are')} excluded too.`,
    );
  }
  if (unattributed !== undefined && unattributed.turns > 0) {
    notes.push(
      `${formatNumber(unattributed.turns)} ${plural(unattributed.turns, 'turn', 'turns')} ran with the disk cache on but recorded no cache directory (${formatCountNoun(unattributed.hits, 'hit', 'hits')} · ${formatCountNoun(unattributed.misses, 'miss', 'misses')}) and cannot be attributed.`,
    );
  }
  const lookups =
    (legacy?.hits ?? 0) +
    (legacy?.misses ?? 0) +
    (otherRoots?.hits ?? 0) +
    (otherRoots?.misses ?? 0) +
    (unattributed?.hits ?? 0) +
    (unattributed?.misses ?? 0);
  return { notes, lookups };
}

/**
 * Derive the uniform `CacheView` for the selected scope (`'all'`, `'paged'`, or `'state:<id>'`).
 */
export function selectCacheView(
  scopeId: CacheScopeId,
  cache: CacheResponse | undefined,
  inventory: CacheInventory,
  starts: readonly number[],
): CacheView {
  const paged = inventory.pagedEntry;
  const evictHistogram = paged?.ageHistogram ?? emptyAgeHistogram();
  const modelStateLookups =
    inventory.stateEntries.reduce((sum, entry) => sum + entry.totals.hits + entry.totals.misses, 0) +
    inventory.historicalStateTiers.reduce((sum, tier) => {
      const totals = coldWindowTotals(tier.trend, starts);
      return sum + totals.hits + totals.misses;
    }, 0);

  if (scopeId === 'paged') {
    const excluded = genuineExcludedNotes(cache);
    const totalBytes = paged?.bytes ?? 0;
    const quotaBytes = paged?.quotaBytes ?? 0;
    return {
      scopeId: 'paged',
      kind: 'paged',
      selectedEntry: paged,
      pagedEntry: paged,
      label: 'Shared paged cache',
      path: paged?.root ?? null,
      canonicalPath: paged?.canonicalRoot ?? null,
      exists: paged?.exists ?? false,
      totalBytes,
      quotaBytes,
      usageHint: paged === null ? 'no quota available' : pagedUsageHint(paged),
      objects: paged?.objects ?? 0,
      objectsHint: paged === null ? 'empty cache' : pagedObjectsHint(paged),
      totals: paged?.totals ?? { hits: 0, misses: 0, bytesWritten: 0, bytesRestored: 0 },
      oldestMtime: paged?.oldestMtime ?? null,
      newestMtime: paged?.newestMtime ?? null,
      ageDataStatus: 'available',
      ageHistogram: paged?.ageHistogram ?? emptyAgeHistogram(),
      trend: paged?.trend ?? [],
      health: paged?.health ?? emptyColdTierHealth(),
      showSidecarHealth: true,
      canEvictByAge: true,
      evictHistogram,
      excludedNotes: excluded.notes,
      excludedLookups: excluded.lookups,
      modelStateLookups,
    };
  }

  if (scopeId.startsWith('state:')) {
    const entry = inventory.stateEntries.find((candidate) => candidate.id === scopeId);
    if (entry !== undefined) {
      const quotaText =
        entry.quotaBytes > 0
          ? `${formatPercent(Math.min(1, entry.bytes / entry.quotaBytes))} of ${formatBytes(entry.quotaBytes)} limit`
          : 'no active limit reported';
      const breakdown = stateBytesBreakdown(entry);
      return {
        scopeId: entry.id,
        kind: 'state',
        selectedEntry: entry,
        pagedEntry: paged,
        label: entry.label,
        path: entry.root,
        canonicalPath: entry.canonicalRoot,
        exists: entry.exists,
        totalBytes: entry.bytes,
        quotaBytes: entry.quotaBytes,
        usageHint: breakdown === null ? quotaText : `${quotaText} · ${breakdown}`,
        objects: entry.objects,
        objectsHint: stateObjectsHint(entry),
        totals: entry.totals,
        oldestMtime: entry.oldestMtime,
        newestMtime: entry.newestMtime,
        ageDataStatus: entry.hasAgeData ? 'available' : 'unavailable',
        ageHistogram: entry.ageHistogram,
        trend: entry.trend,
        health: entry.health,
        showSidecarHealth: false,
        canEvictByAge: false,
        evictHistogram,
        excludedNotes: [],
        excludedLookups: 0,
        modelStateLookups,
      };
    }
  }

  // 'all' view: aggregates paged + all model state caches.
  const excluded = genuineExcludedNotes(cache);
  const stateBytes = inventory.stateEntries.reduce((sum, entry) => sum + entry.bytes, 0);
  const stateObjects = inventory.stateEntries.reduce((sum, entry) => sum + entry.objects, 0);
  const pagedBytes = paged?.bytes ?? 0;
  const pagedObjects = paged?.objects ?? 0;
  const totalBytes = pagedBytes + stateBytes;
  const objects = pagedObjects + stateObjects;
  const quotaBytes = honestCombinedQuota(pagedBytes, pagedObjects, paged?.quotaBytes ?? 0, inventory.stateEntries);

  let usageHint: string;
  if (inventory.stateEntries.length === 0 && paged !== null) {
    usageHint = pagedUsageHint(paged);
  } else {
    const parts: string[] = [];
    if (quotaBytes > 0) {
      const noun = pagedBytes === 0 && stateBytes > 0 ? 'limit' : 'quota';
      parts.push(`${formatPercent(Math.min(1, totalBytes / quotaBytes))} of ${formatBytes(quotaBytes)} ${noun}`);
    }
    if (stateBytes > 0 && pagedBytes > 0) {
      parts.push(`${formatBytes(stateBytes)} model · ${formatBytes(pagedBytes)} paged`);
    } else if (stateBytes > 0) {
      parts.push(
        `${formatBytes(stateBytes)} across ${formatCountNoun(inventory.stateEntries.length, 'model cache', 'model caches')}`,
      );
    } else if (paged !== null && pagedBytes > 0) {
      parts.push(`${formatBytes(paged.blockBytes)} blocks + ${formatBytes(paged.sidecarBytes)} sidecars`);
    } else if (inventory.counting) {
      parts.push('counting files…');
    } else if (parts.length === 0) {
      parts.push('no cached bytes on disk');
    }
    usageHint = parts.join(' · ');
  }

  let objectsHint: string;
  if (inventory.stateEntries.length === 0 && paged !== null) {
    objectsHint = pagedObjectsHint(paged);
  } else if (stateObjects > 0 && pagedObjects > 0) {
    objectsHint = `${formatCount(stateObjects)} model · ${formatCount(pagedObjects)} paged`;
  } else if (stateObjects > 0) {
    objectsHint = `${formatCount(stateObjects)} across ${formatCountNoun(inventory.stateEntries.length, 'model cache', 'model caches')}`;
  } else if (paged !== null && pagedObjects > 0) {
    objectsHint = pagedObjectsHint(paged);
  } else {
    objectsHint = 'no objects on disk';
  }

  const trend = mergeTrends([
    paged?.trend ?? [],
    ...inventory.stateEntries.map((entry) => entry.trend),
    ...inventory.historicalStateTiers.map((tier) => tier.trend),
  ]);
  const totals = coldWindowTotals(trend, starts);
  const ageHistogram = mergeAgeHistograms([
    paged?.ageHistogram ?? [],
    ...inventory.stateEntries.map((entry) => entry.ageHistogram),
  ]);
  const unrooted = unrootedFaultsHealth(cache?.scope?.unrootedFaults);
  const health = mergeHealth([
    ...(paged === null ? [] : [paged.health]),
    ...inventory.stateEntries.map((entry) => entry.health),
    ...inventory.historicalStateTiers.map((tier) => tier.health),
    ...(unrooted === null ? [] : [unrooted]),
  ]);
  const oldestMtime = minNullable([
    paged?.oldestMtime ?? null,
    ...inventory.stateEntries.map((entry) => entry.oldestMtime),
  ]);
  const newestMtime = maxNullable([
    paged?.newestMtime ?? null,
    ...inventory.stateEntries.map((entry) => entry.newestMtime),
  ]);
  const pagedLookups = paged === null ? 0 : paged.totals.hits + paged.totals.misses;
  const showSidecarHealth =
    pagedObjects > 0 ||
    pagedLookups > 0 ||
    (paged?.health.sidecarCaptureReached ?? 0) > 0 ||
    (paged?.health.sidecarAlreadyPersisted ?? 0) > 0 ||
    (cache?.scope?.unrootedSidecarCaptures ?? 0) > 0;

  const missingAgeState = inventory.stateEntries.some((entry) => !entry.hasAgeData && entry.objects > 0);
  const hasAnyAgeObjects = ageHistogram.some((bucket) => bucket.count > 0);
  const ageDataStatus: CacheView['ageDataStatus'] = !missingAgeState
    ? 'available'
    : hasAnyAgeObjects
      ? 'partial'
      : 'unavailable';

  return {
    scopeId: 'all',
    kind: 'all',
    selectedEntry: null,
    pagedEntry: paged,
    label: 'All caches',
    path: null,
    canonicalPath: null,
    exists: (paged?.exists ?? false) || inventory.stateEntries.some((entry) => entry.exists),
    totalBytes,
    quotaBytes,
    usageHint,
    objects,
    objectsHint,
    totals,
    oldestMtime,
    newestMtime,
    ageDataStatus,
    ageHistogram,
    trend,
    health,
    showSidecarHealth,
    canEvictByAge: pagedObjects > 0,
    evictHistogram,
    excludedNotes: excluded.notes,
    excludedLookups: excluded.lookups,
    modelStateLookups,
  };
}

/**
 * Combined summary across the shared paged cache and all model state tiers,
 * for the Overview storage tile and Overview health checks.
 */
export function combinedCacheSummary(
  cache: CacheResponse | undefined,
  starts?: readonly number[],
): CombinedCacheSummary | null {
  if (cache === undefined) return null;
  const pagedCounts = coldObjectCounts(cache.disk);
  const stateTiers = cache.stateTiers ?? [];
  let stateBytes = 0;
  let stateObjects = 0;
  const stateMeta: Array<{ bytes: number; objects: number; quotaBytes: number }> = [];
  for (const tier of stateTiers) {
    const tierObjects = tier.disk.stateCount + tier.disk.segmentCount + tier.disk.blockCount;
    stateBytes += tier.disk.totalBytes;
    stateObjects += tierObjects;
    stateMeta.push({ bytes: tier.disk.totalBytes, objects: tierObjects, quotaBytes: tier.disk.quotaBytes });
  }
  const trend = mergeTrends([cache.trend, ...stateTiers.map((tier) => tier.trend)]);
  let hits = 0;
  let misses = 0;
  if (starts !== undefined) {
    const windowTotals = coldWindowTotals(trend, starts);
    hits = windowTotals.hits;
    misses = windowTotals.misses;
  } else {
    for (const row of trend) {
      hits += row.hits;
      misses += row.misses;
    }
  }
  const unrooted = unrootedFaultsHealth(cache.scope?.unrootedFaults);
  const health = mergeHealth([
    cache.health,
    ...stateTiers.map((tier) => tier.health),
    ...(unrooted === null ? [] : [unrooted]),
  ]);
  const quotaBytes = honestCombinedQuota(cache.disk.totalBytes, pagedCounts.objects, cache.disk.quotaBytes, stateMeta);

  return {
    totalBytes: cache.disk.totalBytes + stateBytes,
    objects: pagedCounts.objects + stateObjects,
    hits,
    misses,
    lookups: hits + misses,
    quotaBytes,
    health,
  };
}
