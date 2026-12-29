import { type Dir, type Stats, lstatSync, opendirSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

import { canonicalCacheRoot, coldTierRestoreFamilyList } from '@mlx-node/agent/catalog';

import { clearColdCache, coldCacheRoot, evictOlderThan, scanColdCache, scanStateTiersBatch } from '../../cache.js';
import { canonicalFsRoot, isNamespaceName, NAMESPACES_MAX, ROOT_ENTRIES_MAX } from '../../prefix-cache.js';
import { ColdCell, type ColdField } from '../../trace-totals/cells.js';
import { metricsBuckets, readColdTier, type Group } from '../../trace-totals/read.js';
import { NO_ROOT } from '../../trace-totals/store.js';
import type { ApiPaths, ApiRequest, WorkerApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError, toFailure } from '../errors.js';
import { prefixCacheRoots } from './prefix-cache.js';

/** Local days the trend, the excluded buckets and the health counters cover: the Cache page's "last 30 days". */
export const CACHE_TREND_WINDOW_DAYS = 30;

/** Local midnight that opens the window: the first day of the UI's `alignedRange('30d')`. */
function trendWindowStart(now: number): number {
  const today = new Date(now);
  return new Date(today.getFullYear(), today.getMonth(), today.getDate() + 1 - CACHE_TREND_WINDOW_DAYS).getTime();
}

export interface ColdTierHealth {
  enqueued: number;
  queueDrops: number;
  evictions: number;
  corruptions: number;
  corruptionsTotal: number;
  queueDropsTotal: number;
  writeErrors: number;
  writeErrorsTotal: number;
  restoreDeclines: number;
  sidecarCaptureReached: number;
  sidecarChainEmpty: number;
  sidecarBoundarySkips: number;
  sidecarAlreadyPersisted: number;
  sidecarEnqueued: number;
  sidecarQueueDrops: number;
  sidecarInstalled: number;
}

/** The counters of {@link ColdTierHealth}: the totals use the same names. */
const HEALTH_FIELDS = [
  'enqueued',
  'queueDrops',
  'evictions',
  'corruptions',
  'corruptionsTotal',
  'queueDropsTotal',
  'writeErrors',
  'writeErrorsTotal',
  'restoreDeclines',
  'sidecarCaptureReached',
  'sidecarChainEmpty',
  'sidecarBoundarySkips',
  'sidecarAlreadyPersisted',
  'sidecarEnqueued',
  'sidecarQueueDrops',
  'sidecarInstalled',
] as const satisfies ReadonlyArray<ColdField & keyof ColdTierHealth>;

interface StateTierCandidate {
  /** Canonical namespace folder; the trace join key when the writer recorded it canonically. */
  root: string;
  namespace: string;
  model: string | null;
  /** Timestamp of the source that supplied `model` (`Infinity` for a live engine heartbeat). */
  modelTs: number;
  /** A running engine names this namespace in its heartbeat's `models[].stateNamespace`. */
  live: boolean;
  /** The limit of that engine's one open persistent tier, when exactly one namespace makes it unambiguous. */
  limitBytes: number | null;
  /** Every `cold_root` spelling seen in the 30-day trace window for this folder. */
  traceRoots: Set<string>;
}

/**
 * Valid on-disk model cache namespaces under `root`: mirrors `prefix-cache.ts`
 * (read at most `ROOT_ENTRIES_MAX` entries, sorted, capped at `NAMESPACES_MAX`,
 * real directory owned by the current user holding a regular non-symlink `lock` file).
 */
function listOnDiskNamespaces(root: string): string[] {
  let dir: Dir;
  try {
    dir = opendirSync(root);
  } catch {
    return [];
  }
  const names: string[] = [];
  try {
    for (let read = 0; read < ROOT_ENTRIES_MAX; read += 1) {
      const item = dir.readSync();
      if (item === null) break;
      if (isNamespaceName(item.name)) names.push(item.name);
    }
  } catch {
    // Best effort on a mid-walk error.
  } finally {
    try {
      dir.closeSync();
    } catch {
      // Already closed.
    }
  }
  names.sort();
  const valid: string[] = [];
  const euid = process.geteuid?.();
  for (const name of names.slice(0, NAMESPACES_MAX)) {
    const dirPath = join(root, name);
    let stat: Stats | undefined;
    try {
      stat = lstatSync(dirPath, { throwIfNoEntry: false });
    } catch {
      continue;
    }
    if (stat === undefined || !stat.isDirectory() || stat.isSymbolicLink()) continue;
    if (euid !== undefined && stat.uid !== euid) continue;
    let lockStat: Stats | undefined;
    try {
      lockStat = lstatSync(join(dirPath, 'lock'), { throwIfNoEntry: false });
    } catch {
      continue;
    }
    if (lockStat === undefined || lockStat.isSymbolicLink() || !lockStat.isFile()) continue;
    valid.push(name);
  }
  return valid;
}

/**
 * The model state tiers the Cache page can attribute, discovered from three
 * sources:
 * 1. Live engine heartbeats (`prefixRoot.models`),
 * 2. Trace rows in the 30-day window whose canonical `cold_root` lies under a
 *    known prefix-cache root,
 * 3. Idle locked namespace directories sitting on disk under each known
 *    prefix-cache root, so model caches without recent traces still appear with
 *    their disk breakdown, age histogram, and last-known model name.
 *
 * A model's SSD state tier is the folder `<prefix-cache>/<namespace>` its engine
 * opens for its own prefix KV blocks and saved states (Qwen3.5, Flash Next,
 * Hy4-flash, Inkling2). `cold_root` on those turns is that folder, not the
 * process cold tier, so the cold-tier cards cannot show their data under their
 * own scope. Recognizing the folders here lets the page show ONE panel per
 * folder, each scoped to its own trace rows, without merging any of them into
 * the process cold-tier numbers.
 */
function stateTierCandidates(
  ctx: WorkerApiContext,
  scopeRoot: string,
  windowRoots: ReadonlySet<string>,
  /** The newest turn of each `cold_root`, over all stored history: a folder on disk may have had its last turn before the window. */
  latest: ReadonlyMap<string, ColdCell['latest']>,
  now: number,
): StateTierCandidate[] {
  const roots = prefixCacheRoots(ctx, now);
  const byRoot = new Map<string, StateTierCandidate>();
  const add = (
    root: string,
    namespace: string,
    model: string | null,
    modelTs: number,
    live: boolean,
    limitBytes: number | null,
    traceRoot: string | null,
  ): void => {
    if (root === scopeRoot || !isNamespaceName(namespace)) return;
    let candidate = byRoot.get(root);
    if (candidate === undefined) {
      candidate = {
        root,
        namespace,
        model,
        modelTs: model !== null ? modelTs : -Infinity,
        live,
        limitBytes,
        traceRoots: new Set(traceRoot === null ? [] : [traceRoot]),
      };
      byRoot.set(root, candidate);
      return;
    }
    if (model !== null && (candidate.model === null || modelTs > candidate.modelTs)) {
      candidate.model = model;
      candidate.modelTs = modelTs;
    }
    if (live) candidate.live = true;
    if (candidate.limitBytes === null) candidate.limitBytes = limitBytes;
    if (traceRoot !== null) candidate.traceRoots.add(traceRoot);
  };

  for (const prefixRoot of roots) {
    for (const [namespace, model] of prefixRoot.models) {
      const folder = join(prefixRoot.canonical, namespace);
      add(folder, namespace, model, Infinity, true, prefixRoot.namespaceLimits.get(namespace) ?? null, null);
    }
  }

  const knownPrefixRoots = new Set(roots.map((root) => root.canonical));
  const latestModelFor = (coldRoot: string): { model: string | null; ts: number } =>
    latest.get(coldRoot) ?? { model: null, ts: -Infinity };
  for (const root of windowRoots) {
    if (root.length === 0) continue;
    const folder = canonicalFsRoot(root);
    const namespace = basename(folder);
    if (!isNamespaceName(namespace) || !knownPrefixRoots.has(dirname(folder))) continue;
    const last = latestModelFor(root);
    add(folder, namespace, last.model, last.ts, false, null, root);
  }

  for (const prefixRoot of roots) {
    for (const namespace of listOnDiskNamespaces(prefixRoot.canonical)) {
      const folder = join(prefixRoot.canonical, namespace);
      if (folder === scopeRoot) continue;
      const existing = byRoot.get(folder);
      if (existing !== undefined && existing.model !== null) continue;
      let last = latestModelFor(folder);
      if (last.model === null && prefixRoot.root !== prefixRoot.canonical) {
        last = latestModelFor(join(prefixRoot.root, namespace));
      }
      add(folder, namespace, last.model, last.ts, false, null, null);
    }
  }

  return [...byRoot.values()];
}

/** The groups of these `cold_root` spellings as one cell. */
function coldCellOf(days: ReadonlyArray<Group<ColdCell>>, roots: ReadonlySet<string>): ColdCell {
  const total = new ColdCell();
  for (const { subject, cell } of days) if (roots.has(subject)) total.add(cell);
  return total;
}

function countsOf<K extends ColdField>(cell: ColdCell, fields: readonly K[]): Record<K, number> {
  return Object.fromEntries(fields.map((field) => [field, Math.trunc(cell.value(field))])) as Record<K, number>;
}

/** One point per local day that has rows of these roots, oldest first. */
function trendForRoots(
  days: ReadonlyArray<Group<ColdCell>>,
  roots: ReadonlySet<string>,
): Array<{ t: number; hits: number; misses: number; bytesWritten: number; bytesRestored: number }> {
  const byDay = new Map<number, ColdCell>();
  for (const { t: key, subject, cell } of days) {
    if (!roots.has(subject)) continue;
    const t = typeof key === 'number' ? key : 0;
    const total = byDay.get(t) ?? new ColdCell();
    total.add(cell);
    byDay.set(t, total);
  }
  return [...byDay]
    .sort(([a], [b]) => a - b)
    .map(([t, cell]) => ({ t, ...countsOf(cell, ['hits', 'misses', 'bytesWritten', 'bytesRestored']) }));
}

/**
 * Health counters for one cache root (or one state tier's `cold_root` spellings).
 * Cumulative `*Total` counters reduce with MAX (each process restarts at 0);
 * per-turn deltas and declines reduce with SUM, and so do the seven sidecar
 * counters: they have no cumulative twin, and a MAX over deltas would only name
 * the busiest turn. `restoreDeclines` has a normal non-zero steady state (the
 * first turn of a prompt declines), so it must stay a count and not a latch.
 *
 * `sidecarEnqueued` / `sidecarQueueDrops` are the sidecar SHARE of `enqueued` /
 * `queueDrops` (one admission bumps both), so a consumer reads them as a subset
 * and never adds the pairs.
 */
function healthForRoots(days: ReadonlyArray<Group<ColdCell>>, roots: ReadonlySet<string>): ColdTierHealth {
  return countsOf(coldCellOf(days, roots), HEALTH_FIELDS);
}

export interface CacheUnrootedFaults {
  writeErrors: number;
  writeErrorsTotal: number;
  corruptions: number;
  corruptionsTotal: number;
  queueDrops: number;
  queueDropsTotal: number;
}

interface Lookups {
  turns: number;
  hits: number;
  misses: number;
}

interface ColdTurns {
  days: Array<Group<ColdCell>>;
  latest: Map<string, ColdCell['latest']>;
  /** Why there are none here although some may be recorded; null when all are here. */
  missing: string | null;
}

/** What the recorded turns say about the caches. Never throws: the disk numbers do not depend on it. */
function coldTurns({ dash: { sqlite } }: WorkerApiContext, since: number, missing: string | null): ColdTurns {
  if (missing !== null) return { days: [], latest: new Map(), missing };
  try {
    const days = readColdTier(sqlite, { from: since, to: null }, metricsBuckets('day'));
    const history = readColdTier(sqlite, { from: null, to: null }, null);
    return { days, latest: new Map(history.map(({ subject, cell }) => [subject, cell.latest])), missing };
  } catch (err) {
    return { days: [], latest: new Map(), missing: toFailure(err).message };
  }
}

/**
 * Cold-tier view for ONE cache root: the on-disk scan, the trace-derived trend
 * SCOPED TO THAT SAME ROOT, and an explicit account of everything the scope
 * excluded.
 *
 * The scoping is the whole point. Before it, `disk` was a filesystem scan of one
 * root while `trend` was an unfiltered `SUM()` over every trace row ever
 * ingested, so a dashboard pointed at an EMPTY cache dir reported
 * `exists: false, entryCount: 0` beside a hit rate summed from every cache
 * directory the machine had ever used. Two disjoint notions of "the cache" in
 * one payload.
 *
 * Rows the scope drops are REPORTED, never silently discarded. The buckets
 * below are disjoint AND EXHAUSTIVE over every trace row — that is the point of
 * them, and it is asserted directly (the sum of trend + legacy + stateTiers +
 * otherRoots + unattributed hits equals the table's own `SUM(cold_hits)`). An earlier
 * partition had a hole: `cold_enabled = 1` with a NULL `cold_root` matched no
 * arm at all, so a turn whose tier was open but whose root went unrecorded had
 * its hits vanish — the exact outcome the scope design exists to refuse.
 *  - `legacy` — written before the agent recorded a root (`cold_enabled` NULL).
 *    Counting these into the shown cache IS the original bug; dropping them
 *    without a word makes a real 16K-lookup history vanish next to a root path
 *    the user is staring at. The bucket is bounded and self-clearing: it only
 *    counts the last {@link CACHE_TREND_WINDOW_DAYS} local days, so it empties
 *    on its own once the recording build has shipped that long.
 *  - `stateTiers` — a recognized model state-tier folder under the
 *    prefix-cache root (`<prefix-cache>/<namespace>`): Qwen3.5 / Flash Next /
 *    Hy4-flash / Inkling2 turns that keep their own SSD tier there instead of
 *    the process cold tier. A model state tier is not a stray directory, so it
 *    gets its own bucket and its own `stateTiers[]` panels, each scoped to that
 *    folder's rows; the process cold-tier cards still exclude it.
 *  - `otherRoots` — genuinely a different (non-state-tier) cache directory. A
 *    different user story from `legacy`, so a different line.
 *  - `unattributed` — the tier was ON (`cold_enabled` truthy) but the turn
 *    carried no root. The writer no longer produces this (it gates the record
 *    on the CANONICAL root, the same emptiness test `canonicalCacheRoot`
 *    applies), so the bucket should stay empty; it exists so that if one ever
 *    appears the lookups are shown rather than dropped on the floor.
 *  - `disabledTurns` — the tier was off (`--no-persist-cache`, or a family off
 *    the restore allowlist). Their deltas are all zero, so they are counted but
 *    carry no lookups. Overlaps the buckets above by design: it is a TURN
 *    count, not a lookup bucket. A qwen3_5 / qwen3_5_moe / qwen4_exp / hy_v4_flash turn counts
 *    by its own disk cache, the SSD state tier (`state_tier`): off when that tier was
 *    `off` or only `temp` (gone at the engine's stop).
 *  - `enabledTurns` — the tier was on, whatever the root: with `disabledTurns`
 *    the measured answer to "did the turns run with the disk cache". A
 *    qwen3_5 / qwen3_5_moe / qwen4_exp / hy_v4_flash turn counts here when its state tier was
 *    `persistent`.
 *  - `unrootedSidecarCaptures` — the one delta a rootless turn can still carry,
 *    and the reason "their deltas are all zero" is true of the BLOCK counters
 *    only. `record_capture_reached()` is the first statement of every family's
 *    sidecar capture, above its `adapter.cold_tier()` guard
 *    (`crates/mlx-core/src/models/gemma4/model.rs:2839` vs `:2843`, and the
 *    same shape in qwen3_5 and qwen3_5_moe), so a hybrid turn with persistence
 *    off — or one whose tier failed to open — counts the capture and then
 *    returns with no tier to name a root from. Summed here rather than folded
 *    into `health`: `health` means "against the root above", and these rows
 *    name no root, so the root scoping cannot be widened to reach them without
 *    also letting `otherRoots` in. Dropping them is what let the page report
 *    "not reached — dense families" over a hybrid capture that ran every turn
 *    and failed before it acquired a tier.
 *
 * `health` carries the counters that are NOT lookups, and therefore cannot be
 * read off the hit rate at all:
 *  - `writeErrors` — writes the queue accepted that never reached disk. The
 *    native writer is fail-open and returns the error to nobody, so a root that
 *    is read-only, full or unmounted otherwise produces a spotless payload:
 *    zero drops, zero corruptions, and a hit rate computed over a cache that
 *    is storing nothing.
 *  - `restoreDeclines` — restores that were refused. A
 *    refusal performs no block lookup, so it moves neither `hits` nor `misses`
 *    and lands in `trend` as an absent row, which the UI would otherwise render
 *    as "no lookups recorded" — "nothing ran", when the truth is the opposite.
 *  - `sidecar*` — the family state that lives OUTSIDE the paged pool.
 *    `sidecarInstalled` is the only read-side one and the only counter in this
 *    payload that nothing else can stand in for: every
 *    `install_*_cold_sidecar` early-return falls through to a full O(prefix)
 *    replay that produces CORRECT state, so "restored and INSTALLED" and
 *    "restored and silently re-derived" agree on hits, cached tokens,
 *    corruptions and the emitted text alike.
 *
 * Every query reads the last {@link CACHE_TREND_WINDOW_DAYS} local days only.
 * Trace rows are kept forever, so without that bound every number here would
 * silently become all-time.
 *
 * The two families reduce differently and must not be swapped. `*Total` fields
 * are per-process cumulative counters reduced with MAX (see below); declines
 * have no total and are SUMMED, because unlike a corruption a decline has a
 * legitimate non-zero steady state — every prompt's first turn declines — so a
 * "did this ever happen" latch would be pinned on from the first minute.
 *
 * `turnsMissing` says why the recorded turns could not be read; every number
 * from them is then 0 or empty and means nothing. The disk numbers still hold.
 */
export function handleCacheGet(ctx: WorkerApiContext, turnsMissing: string | null = null): unknown {
  const requestedRoot = coldCacheRoot(ctx.cacheRoot);
  const disk = scanColdCache(requestedRoot);
  // Both sides of the join canonicalize through the SAME helper the agent used
  // when it wrote the row. A raw string compare would be a silent-zero trap:
  // the writer and the reader are different processes resolving the root from
  // their own environments, and on macOS `/tmp` → `/private/tmp` alone makes
  // two identical-looking spellings unequal.
  const scopeRoot = canonicalCacheRoot(requestedRoot);
  const now = Date.now();
  const since = trendWindowStart(now);
  // Local-day buckets on the same epoch-ms axis every other page uses.
  const { days, latest, missing } = coldTurns(ctx, since, turnsMissing);
  const windowRoots = new Set(days.map((day) => day.subject));
  windowRoots.delete(NO_ROOT);
  const stateCandidates = stateTierCandidates(ctx, scopeRoot, windowRoots, latest, now);
  const stateDisks = scanStateTiersBatch(
    stateCandidates.map((candidate) => ({ root: candidate.root, limitBytes: candidate.limitBytes })),
  );
  const stateTierLookups = (rows: readonly { hits: number; misses: number }[]): number =>
    rows.reduce((sum, row) => sum + row.hits + row.misses, 0);
  const stateTiers = stateCandidates
    .map((candidate, index) => {
      return {
        namespace: candidate.namespace,
        root: candidate.root,
        model: candidate.model,
        live: candidate.live,
        disk: stateDisks[index]!,
        trend: trendForRoots(days, candidate.traceRoots),
        health: healthForRoots(days, candidate.traceRoots),
        trendWindowDays: CACHE_TREND_WINDOW_DAYS,
      };
    })
    .sort(
      (a, b) =>
        Number(b.live) - Number(a.live) ||
        stateTierLookups(b.trend) - stateTierLookups(a.trend) ||
        b.disk.totalBytes - a.disk.totalBytes ||
        a.root.localeCompare(b.root),
    );
  const stateTierRoots = new Set(stateCandidates.flatMap((candidate) => [...candidate.traceRoots]));
  const scoped = new Set([scopeRoot]);

  // Ok turns only: failed turns carry no cold fields at all, so every one of them would count as a legacy turn.
  const stateLookups: Lookups = { turns: 0, hits: 0, misses: 0 };
  const otherLookups: Lookups = { turns: 0, hits: 0, misses: 0 };
  let [disabledTurns, enabledTurns] = [0, 0];
  for (const { subject, cell } of days) {
    disabledTurns += cell.value('disabledTurns');
    enabledTurns += cell.value('enabledTurns');
    if (subject === NO_ROOT || (subject === scopeRoot && !stateTierRoots.has(subject))) continue;
    const lookups = stateTierRoots.has(subject) ? stateLookups : otherLookups;
    lookups.turns += cell.value('okTurns');
    lookups.hits += cell.value('okHits');
    lookups.misses += cell.value('okMisses');
  }

  const unrooted = coldCellOf(days, new Set([NO_ROOT]));
  const unrootedFaults: CacheUnrootedFaults = countsOf(unrooted, [
    'writeErrors',
    'writeErrorsTotal',
    'corruptions',
    'corruptionsTotal',
    'queueDrops',
    'queueDropsTotal',
  ]);

  return {
    disk,
    turnsMissing: missing,
    trend: trendForRoots(days, scoped),
    scope: {
      root: scopeRoot,
      trendWindowDays: CACHE_TREND_WINDOW_DAYS,
      legacy: {
        turns: unrooted.value('legacyTurns'),
        hits: unrooted.value('legacyHits'),
        misses: unrooted.value('legacyMisses'),
      },
      otherRoots: otherLookups,
      // Lookups against a recognized model state tier folder. They stay out of
      // `trend` (the process cold tier is not that tier) and out of
      // `otherRoots` (a state tier is not a stray cache directory); the
      // `stateTiers` panels below show their own numbers.
      stateTiers: stateLookups,
      unattributed: {
        turns: unrooted.value('unattributedTurns'),
        hits: unrooted.value('unattributedHits'),
        misses: unrooted.value('unattributedMisses'),
      },
      disabledTurns,
      enabledTurns,
      // The one counter above that keeps moving after the root is gone, so the
      // one the buckets above cannot stand in for: they carry hits and misses,
      // and a tier-less turn has neither. Reported here rather than merged into
      // `health` because `health` means "this cache root", and these rows name
      // no root at all — merging them would put numbers from a run that never
      // touched the shown cache under a heading that promises it did.
      unrootedSidecarCaptures: unrooted.value('okSidecarCaptures'),
      unrootedFaults,
    },
    health: healthForRoots(days, scoped),
    // Sent over the wire rather than bundled into the SPA: the browser build
    // cannot import `@mlx-node/agent` (it transitively loads the native addon),
    // and a hardcoded copy in the UI would sit outside the drift guard in
    // `packages/agent/__test__/cold-tier-families.test.ts`.
    restoreFamilies: coldTierRestoreFamilyList(),
    stateTiers,
  };
}

export function handleCacheDelete(ctx: ApiPaths, req: ApiRequest): unknown {
  const body = requireBody(req);
  const parsed = body as { all?: unknown; olderThanDays?: unknown } | null;
  const all = parsed?.all;
  const olderThanDays = parsed?.olderThanDays;
  const root = ctx.cacheRoot;
  let result: { removed: number; freedBytes: number };
  // Clear-all needs an explicit `{"all": true}` discriminator; selective
  // eviction needs a positive finite `olderThanDays`. Anything else (absent,
  // string, zero, negative, misspelled) is a 400 — never a silent whole-cache
  // wipe from a typing slip.
  if (all === true) {
    result = root !== undefined ? clearColdCache(root) : clearColdCache();
  } else if (typeof olderThanDays === 'number' && Number.isFinite(olderThanDays) && olderThanDays > 0) {
    result = root !== undefined ? evictOlderThan(olderThanDays, root) : evictOlderThan(olderThanDays);
  } else {
    throw ApiError.badRequest(
      'Body must be {"all":true} to clear all, or {"olderThanDays":<positive number>} to evict',
    );
  }
  return result;
}
