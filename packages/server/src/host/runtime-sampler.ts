/**
 * The inference process's own state sampler: a `live-<pid>.json` heartbeat
 * (1 s busy / 5 s idle) and a runtime series (`sample` every 5 s busy / 60 s
 * idle, `sched` idle snapshots, `load`, `exit`) under
 * `~/.mlx-node/metrics/runtime/`.
 *
 * `schedulerStats()` is a scheduler BARRIER: while it is queued the model
 * thread admits no new turn until the running batch drains. It is therefore
 * only ever called on a model that is idle ({@link shouldSnapshotScheduler}).
 * Live concurrency comes from TS-side state instead. No sync fs here.
 */

import { readFile, readdir, mkdir, rename, unlink, writeFile } from 'node:fs/promises';
import { cpus, totalmem } from 'node:os';
import { join, resolve } from 'node:path';

import * as core from '@mlx-node/core';
import {
  hostFormFactor,
  memoryStats,
  type HostRuntimeStats,
  type RuntimeCapabilities,
  type SchedulerStats,
} from '@mlx-node/core';
import { MODEL_FAMILY_DATA } from '@mlx-node/lm/family-data';

import pkgJson from '../../package.json' with { type: 'json' };
import type { ServerHealthStatus } from '../health.js';
import { enumOf, metricsEnvDisabled, nonNegInt, TURN_FAIL_PHASES } from '../metrics-trace.js';
import {
  expertsLiveOf,
  LOAD_RESIDENCY_FIELDS,
  readLoadProgress,
  readPipelineStats,
  readResidency,
  type LoadProgress,
  type PipelineStats,
  type ResidencySnapshot,
  type WarmupReport,
} from '../native-progress.js';
import { queueRejections } from '../queue-rejections.js';
import type { ResidentModel } from '../registry.js';
import {
  collectAllowlistedEnvFlags,
  gitShaOf,
  metricsRuntimeDir,
  RUNTIME_RETENTION_DAYS,
  RuntimeTrace,
  THERMAL_STATES,
  type ClientSource,
  type HostFormFactor,
  type HostKind,
  type RuntimeCapability,
  type RuntimeGovernorDFlash2Snapshot,
  type RuntimeGovernorPressure,
  type RuntimeGovernorRecord,
  type RuntimeGovernorSchedulerSnapshot,
  type RuntimeHardwareFingerprint,
  type RuntimeLiveFile,
  type RuntimeLiveGovernor,
  type RuntimeLiveLoad,
  type RuntimeLiveModel,
  type RuntimeLoadRecord,
  type RuntimeLiveTurn,
  type RuntimeSampleRecord,
  type RuntimeSchedRecord,
  type RuntimeSlotReason,
} from '../runtime-trace.js';
import { setTurnEdgeListener, turnCounters, type LiveTurn, type TurnCounters } from '../turn-trace.js';
import { WORK, type LoadSpan, type WorkLedger, type WorkRates, type WorkTotals } from '../work-ledger.js';
import type { ColdCaptureBudget } from './persist-cache.js';
import { isProcessAlive } from './temp-root.js';

const WIN_RENAME_RETRY_DELAYS_MS = [2, 4, 8, 12, 20] as const;

function isTransientWinRenameError(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException | null)?.code;
  return code === 'EPERM' || code === 'EACCES' || code === 'EBUSY';
}

async function renameWithWinRetry(from: string, to: string): Promise<void> {
  if (process.platform !== 'win32') {
    await rename(from, to);
    return;
  }
  for (let attempt = 0; ; attempt += 1) {
    try {
      await rename(from, to);
      return;
    } catch (error) {
      const delayMs = WIN_RENAME_RETRY_DELAYS_MS[attempt];
      if (delayMs === undefined || !isTransientWinRenameError(error)) throw error;
      await new Promise((resolveDelay) => setTimeout(resolveDelay, delayMs));
    }
  }
}

export const HEARTBEAT_BUSY_MS = 1000;
export const HEARTBEAT_IDLE_MS = 5000;
export const SAMPLE_BUSY_MS = 5000;
export const SAMPLE_IDLE_MS = 60_000;
export const GOV_BUSY_MS = 30_000;
export const GOV_COUNTER_DEBOUNCE_MS = 5_000;
export const EDGE_COALESCE_MS = 250;
const MODEL_META_REFRESH_MS = SAMPLE_BUSY_MS;
export const SCHED_IDLE_SETTLE_MS = 500;
export const LIVE_TURNS_MAX = 32;
export const LIVE_DEAD_AFTER_MS = 300_000;
const GOV_DECISIONS_MAX = 32;
const GOV_DECISION_LEN_MAX = 240;
const GOV_ACCOUNTS_MAX = 32;
const GOV_SCHEDULERS_MAX = 16;
const LIVE_ERROR_LEN_MAX = 300;

const DAY_MS = 86_400_000;

/** The part of the server's health the heartbeat and governor snapshots read. */
export interface SamplerHealth {
  status: ServerHealthStatus;
  unhealthyModels?: Array<{ id: string; reason: string | null }>;
  lastLoad?: {
    label: string | null;
    startedAt: number;
    finishedAt?: number;
    ok?: boolean;
    error?: string | null;
  } | null;
  memory_governor?: {
    limit?: number;
    charged?: number;
    headroom?: number;
    pressure?: string;
    denied_reservations?: number;
    host?: {
      measured: boolean;
      available?: number;
      spare: number;
      spare_reserve: number;
      headroom: number;
      system_pressure: string;
      growth_allowed: boolean;
    };
    accounts?: Array<{ name: string; current: number }>;
    claims?: { waiting: number; bytes: number; oldest_ms: number };
    resource_waits?: {
      memory: number;
      concurrency: number;
      suspended: number;
      draining: boolean;
      held_behind_refusal: number;
      oldest_ms: number;
    };
    counters?: {
      replans?: number;
      resource_suspensions?: number;
      resource_resumptions?: number;
      resource_timeouts?: number;
      capacity_exhausted?: number;
      publications_refused: number;
      metal_out_of_memory: number;
    };
    ttft_parts_ms?: { own_prefill: number; claim_wait: number; decode: number; other_prefill: number };
    decode_gap_causes?: {
      prefill_unit: { gaps: number; ms: number };
      claim_wait: { gaps: number; ms: number };
      ssd_read: { gaps: number; ms: number };
      pool_release: { gaps: number; ms: number };
      replan: { gaps: number; ms: number };
      other: { gaps: number; ms: number };
      prefill_ms: number;
    };
    decode_gap_ms?: { p50: number; p99: number; max: number };
    decisions?: string[];
    scheduler?: Array<{
      model?: string;
      model_id: number;
      queued: number;
      waiting_resources: number;
      waiting_prefix: number;
      prefilling: number;
      decoding: number;
      prefill_batches: number;
      prefill_rows: number;
      decode_batches: number;
      decode_batches_by_width: Record<string, number>;
      decode_gap_target_ms: number;
      contended_prefill_ms: { p50: number; p95: number; p99: number; max: number; total: number; samples: number };
      prefill_units: number;
      bound_cuts: number;
      replans: number;
    }>;
    dflash2_states: {
      checkpoint_publications?: number;
      replay_state_publications?: number;
      junction_materializations?: number;
      checkpoint_publication_failures?: number;
      replay_state_publication_failures?: number;
      junction_materialization_failures?: number;
      deduplicated_state_publications?: number;
      recycled_state_publications?: number;
      checkpoint_retirements?: number;
      lazy_junctions?: number;
      checkpoint_evictions?: number;
      evictions?: number;
      entries?: number;
      bytes?: number;
      checkpoint_entries?: number;
      checkpoint_bytes?: number;
      in_use?: number;
      disk_entries?: number;
      disk_bytes?: number;
      offloads?: number;
      offload_failures?: number;
      invalidations?: number;
      disk_promotions?: number;
      disk_promotions_skipped?: number;
      disk_state_publications?: number;
      disk: {
        mode: string;
        limit_bytes: number;
        held_bytes?: number;
        taken_back?: { states: number };
        write_behind?: { waiting: number; durable: number; unneeded: number; refused: number };
      };
    };
  };
}

export interface RuntimeSamplerDeps {
  registry: { listResidentModels(): ResidentModel[] };
  health: () => SamplerHealth;
  /** The inventory now: name → family, window. */
  models: () => ReadonlyArray<{ name: string; modelType: string; contextWindow: number }>;
  host: {
    kind: HostKind;
    port: number;
    persistPagedCache: boolean;
    coldCapture: ColdCaptureBudget | null;
    /** `--cache-dir`; null for the default root. */
    cacheDir: string | null;
  };
  trace?: RuntimeTrace;
  /** Process start timestamp (ms since epoch) shared with turn traces' `procKey`; defaults to `now()`. */
  startedAt?: number;
  /** Environment source for allowlisted `MLX_*` perf flags on the `proc` record; defaults to `process.env`. */
  env?: Readonly<Record<string, string | undefined>>;
  now?: () => number;
  memory?: () => { activeBytes: number; peakBytes: number; cacheBytes: number; kvPoolBytes?: number };
  /** Process-level OS footprint (`ri_phys_footprint`) and host swap usage; defaults to the native addon. */
  processMemory?: () => ProcessMemorySample | null;
  /** Host VM memory and macOS thermal / low-power snapshot (periodic sample only); defaults to the native addon. */
  hostRuntimeStats?: () => HostRuntimeStats | null | undefined;
  wiredLimit?: () => number;
  /** Laptop or desktop; defaults to the native addon, read once per sampler. */
  formFactor?: () => HostFormFactor | null;
  /** Runtime backend/GPU capabilities; defaults to the native addon, read once per sampler. */
  runtimeCapabilities?: () => Partial<RuntimeCapabilities> | null;
  /** Free device VRAM reader (CUDA); defaults to the native addon when backend is `'cuda'`. */
  freeDeviceMemory?: () => number | null;
  /** Runtime directory; defaults to {@link metricsRuntimeDir}. */
  dir?: string;
  /** Liveness probe for the start-up sweep. */
  isAlive?: (pid: number) => boolean;
  /** Native progress of the load of `path`; defaults to the native addon. */
  loadProgress?: (path: string) => LoadProgress | null;
  /** Process-wide pipeline counter; defaults to the native addon. Null while the counter is off. */
  pipelineStats?: () => PipelineStats | null;
  /** Lane time ledger the sampler advances; defaults to the process-wide one the traced turns credit. */
  work?: WorkLedger;
}

/** What {@link RuntimeSampler.timedLoad} records about one load. */
export interface TimedLoadInfo<T> {
  model: string;
  modelType: string;
  capability: RuntimeCapability;
  /** The exact path the native load receives: the key of its load progress. */
  path: string;
  /** The warm-up report of a loaded model; null when the load ran none. */
  warmupOf?: (result: T) => WarmupReport | null;
  /** The expert residency of a loaded model; null for a model without one. */
  residencyOf?: (result: T) => ResidencySnapshot | null;
}

export interface RuntimeSampler {
  /** Wrap a real load. Records one `load` record and an entry of the live `loading` list. */
  timedLoad<T>(info: TimedLoadInfo<T>, load: () => Promise<T>): Promise<T>;
  /** Final sample + `exit` record, flush, remove the live file. Idempotent. */
  stop(): Promise<void>;
}

/** The idle-only rule for `schedulerStats()`. True only for a model with no work at all. */
export function shouldSnapshotScheduler(s: {
  now: number;
  activeDispatches: number;
  queueDepth: number;
  live: number;
  begun: number;
  lastSettleAt: number;
  pending: boolean;
  /** `begun` at the last snapshot of this model object; undefined before the first one. */
  snapshotBegun: number | undefined;
}): boolean {
  if (s.activeDispatches !== 0 || s.queueDepth !== 0 || s.live !== 0) return false;
  if (s.now - s.lastSettleAt < SCHED_IDLE_SETTLE_MS) return false;
  if (s.pending) return false;
  return s.snapshotBegun === undefined || s.snapshotBegun !== s.begun;
}

const INERT: RuntimeSampler = {
  timedLoad: (_info, load) => load(),
  stop: async () => {},
};

let running = false;
let activeStartedAt: number | null = null;
let processRuntimeStartedAt: number | undefined;

/**
 * Synchronously reserve and return the process-wide runtime `startedAt`
 * timestamp before any async server bootstrap, so overlapping
 * `createInferenceHost` calls share the same `procKey` before the singleton
 * sampler starts.
 */
export function reserveRuntimeStartedAt(nowFn: () => number = Date.now): number {
  return activeStartedAt ?? (processRuntimeStartedAt ??= Math.round(nowFn()));
}

/** `startedAt` timestamp (ms since epoch) of the process-wide active runtime sampler, if one is running. */
export function getActiveRuntimeStartedAt(): number | undefined {
  return running && activeStartedAt !== null ? activeStartedAt : undefined;
}

/** Process identity key (`<startedAt>-<pid>`) of the active runtime sampler, if one is running. */
export function getActiveRuntimeProcKey(): string | undefined {
  const startedAt = getActiveRuntimeStartedAt();
  return startedAt !== undefined ? `${startedAt}-${process.pid}` : undefined;
}

function safeMemory(): { activeBytes: number; peakBytes: number; cacheBytes: number; kvPoolBytes?: number } {
  try {
    const m = memoryStats() as { active: number; peak: number; cache: number; kvPool?: unknown };
    const kvPoolBytes = nonNegOrNull(m.kvPool);
    return {
      activeBytes: m.active,
      peakBytes: m.peak,
      cacheBytes: m.cache,
      ...(kvPoolBytes !== null ? { kvPoolBytes } : {}),
    };
  } catch {
    return { activeBytes: 0, peakBytes: 0, cacheBytes: 0 };
  }
}

function safeWiredLimit(): number {
  try {
    return memoryStats().wiredLimit;
  } catch {
    return 0;
  }
}

/** Process-level OS footprint, disk reads, swap, and memorystatus sample. */
export interface ProcessMemorySample {
  physFootprint: number;
  peakPhysFootprint: number;
  swapUsed?: number | null;
  diskReadBytes?: number | null;
  swapTotal?: number | null;
  memorystatusLevel?: number | null;
}

/** True when `proc_pid_rusage()` actually measured the process (non-zero footprint vs unsupported `(0, 0, 0)` sentinel). */
function hasMeasuredRusage(stats: ProcessMemorySample): boolean {
  return typeof stats.physFootprint === 'number' && Number.isFinite(stats.physFootprint) && stats.physFootprint > 0;
}

interface CoreProcessMemoryModule {
  processMemoryStats?: () => {
    physFootprint: number;
    peakPhysFootprint: number;
    diskReadBytes?: number | null;
    swapUsed?: number | null;
    swapTotal?: number | null;
    memorystatusLevel?: number | null;
  };
  hostRuntimeStats?: () => HostRuntimeStats;
}

function safeHostRuntimeStats(): HostRuntimeStats | undefined {
  try {
    const read = (core as unknown as CoreProcessMemoryModule).hostRuntimeStats;
    if (typeof read !== 'function') return undefined;
    const stats = read();
    return stats && typeof stats === 'object' ? stats : undefined;
  } catch {
    return undefined;
  }
}

function safeProcessMemory(): ProcessMemorySample | null {
  try {
    const read = (core as unknown as CoreProcessMemoryModule).processMemoryStats;
    if (typeof read !== 'function') return null;
    const stats = read();
    if (!stats || typeof stats !== 'object') return null;
    const measuredRusage =
      typeof stats.physFootprint === 'number' && Number.isFinite(stats.physFootprint) && stats.physFootprint > 0;
    const peakPhysFootprint = measuredRusage
      ? typeof stats.peakPhysFootprint === 'number' &&
        Number.isFinite(stats.peakPhysFootprint) &&
        stats.peakPhysFootprint >= 0
        ? stats.peakPhysFootprint
        : stats.physFootprint
      : 0;
    const swapUsed =
      typeof stats.swapUsed === 'number' && Number.isFinite(stats.swapUsed) && stats.swapUsed >= 0
        ? stats.swapUsed
        : null;
    const diskReadBytes =
      measuredRusage &&
      typeof stats.diskReadBytes === 'number' &&
      Number.isFinite(stats.diskReadBytes) &&
      stats.diskReadBytes >= 0
        ? stats.diskReadBytes
        : null;
    const swapTotal =
      typeof stats.swapTotal === 'number' && Number.isFinite(stats.swapTotal) && stats.swapTotal >= 0
        ? stats.swapTotal
        : null;
    const memorystatusLevel =
      typeof stats.memorystatusLevel === 'number' &&
      Number.isFinite(stats.memorystatusLevel) &&
      stats.memorystatusLevel >= 0
        ? stats.memorystatusLevel
        : null;
    if (!measuredRusage && swapUsed === null && swapTotal === null && memorystatusLevel === null) {
      return null;
    }
    return {
      physFootprint: measuredRusage ? stats.physFootprint : 0,
      peakPhysFootprint,
      swapUsed,
      ...(diskReadBytes !== null ? { diskReadBytes } : {}),
      ...(swapTotal !== null ? { swapTotal } : {}),
      ...(memorystatusLevel !== null ? { memorystatusLevel } : {}),
    };
  } catch {
    return null;
  }
}

function safeRuntimeCapabilities(): Partial<RuntimeCapabilities> | null {
  try {
    const read = (core as { getRuntimeCapabilities?: () => Partial<RuntimeCapabilities> }).getRuntimeCapabilities;
    if (typeof read !== 'function') return null;
    const caps = read();
    return caps && typeof caps === 'object' ? caps : null;
  } catch {
    return null;
  }
}

function hardwareFingerprintOf(caps: Partial<RuntimeCapabilities> | null): RuntimeHardwareFingerprint {
  if (!caps) return {};
  const out: RuntimeHardwareFingerprint = {};
  if (typeof caps.backend === 'string' && caps.backend.trim().length > 0) out.backend = caps.backend.trim();
  if (typeof caps.gpuName === 'string' && caps.gpuName.trim().length > 0) out.gpuName = caps.gpuName.trim();
  if (typeof caps.gpuCoreCount === 'number' && Number.isInteger(caps.gpuCoreCount) && caps.gpuCoreCount > 0) {
    out.gpuCoreCount = caps.gpuCoreCount;
  }
  if (typeof caps.appleGpuGen === 'number' && Number.isInteger(caps.appleGpuGen) && caps.appleGpuGen > 0) {
    out.appleGpuGen = caps.appleGpuGen;
  }
  if (typeof caps.metalNax === 'boolean') out.metalNax = caps.metalNax;
  if (typeof caps.cudaSmMajor === 'number' && Number.isInteger(caps.cudaSmMajor) && caps.cudaSmMajor >= 0) {
    out.cudaSmMajor = caps.cudaSmMajor;
  }
  if (typeof caps.cudaSmMinor === 'number' && Number.isInteger(caps.cudaSmMinor) && caps.cudaSmMinor >= 0) {
    out.cudaSmMinor = caps.cudaSmMinor;
  }
  if (typeof caps.isUnifiedMemory === 'boolean') out.isUnifiedMemory = caps.isUnifiedMemory;
  if (typeof caps.mlxVersion === 'string' && caps.mlxVersion.trim().length > 0) out.mlxVersion = caps.mlxVersion.trim();
  return out;
}

function safeFreeDeviceMemory(backend: string | undefined): number | null {
  if (backend !== 'cuda') return null;
  try {
    const read = (core as { queryFreeDeviceMemoryBytes?: () => number | null }).queryFreeDeviceMemoryBytes;
    if (typeof read !== 'function') return null;
    const bytes = read();
    return typeof bytes === 'number' && Number.isFinite(bytes) && bytes >= 0 ? bytes : null;
  } catch {
    return null;
  }
}

function sanitizeLineText(value: unknown, maxLen: number): string | undefined {
  if (typeof value !== 'string') return undefined;
  const cleaned = value.replace(/[\r\n]+/g, ' ').trim();
  if (cleaned.length === 0) return undefined;
  return cleaned.length > maxLen ? cleaned.slice(0, maxLen) : cleaned;
}

function safeFormFactor(): HostFormFactor | null {
  try {
    const value = hostFormFactor();
    return value === 'laptop' || value === 'desktop' ? value : null;
  } catch {
    return null;
  }
}

function finiteOr0(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0;
}

function roundedOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? Math.round(value) : null;
}

function roundedWorkMs(ms: WorkTotals['ms']): WorkTotals['ms'] {
  return {
    loading: Math.round(ms.loading),
    waiting: Math.round(ms.waiting),
    prepare: Math.round(ms.prepare),
    prefill: Math.round(ms.prefill),
    decode: Math.round(ms.decode),
    running: Math.round(ms.running),
  };
}

/** Rounded `now - prev`, taken on the rounded totals so the deltas of all samples sum to the rounded total. */
function workDeltas(
  now: WorkTotals,
  prev: WorkTotals,
): Pick<
  RuntimeSampleRecord,
  | 'loadingMs'
  | 'waitingMs'
  | 'prepareMs'
  | 'prefillMs'
  | 'decodeMs'
  | 'runningMs'
  | 'rateOutTokens'
  | 'rateOutMs'
  | 'ratePrefillTokens'
  | 'ratePrefillMs'
> {
  const d = (a: number, b: number): number => Math.round(a) - Math.round(b);
  return {
    loadingMs: d(now.ms.loading, prev.ms.loading),
    waitingMs: d(now.ms.waiting, prev.ms.waiting),
    prepareMs: d(now.ms.prepare, prev.ms.prepare),
    prefillMs: d(now.ms.prefill, prev.ms.prefill),
    decodeMs: d(now.ms.decode, prev.ms.decode),
    runningMs: d(now.ms.running, prev.ms.running),
    rateOutTokens: d(now.outTokens, prev.outTokens),
    rateOutMs: d(now.outMs, prev.outMs),
    ratePrefillTokens: d(now.prefillTokens, prev.prefillTokens),
    ratePrefillMs: d(now.prefillMs, prev.prefillMs),
  };
}

function livePhase(value: unknown): RuntimeLiveTurn['phase'] {
  for (const phase of TURN_FAIL_PHASES) if (phase === value) return phase;
  return null;
}

const SLOT_REASONS: readonly RuntimeSlotReason[] = ['exclusive', 'coalesce', 'prefill_order', 'memory', 'lane'];

function liveSlotReason(value: unknown): RuntimeSlotReason | null {
  for (const reason of SLOT_REASONS) if (reason === value) return reason;
  return null;
}

const CLIENT_SOURCES: readonly ClientSource[] = ['delegate'];

function liveClientSource(value: unknown): ClientSource | undefined {
  for (const source of CLIENT_SOURCES) if (source === value) return source;
  return undefined;
}

function warmupFields(report: WarmupReport): Partial<RuntimeLoadRecord> {
  return {
    warmupMs: report.ms,
    warmupSteps: report.steps,
    warmupSkipped: report.skipped,
    warmupReset: report.reset,
    warmupPipelines: report.pipelines,
    warmupCompileMs: report.compileMs,
    warmupPeakBytes: report.peakBytes,
  };
}

function residencyFields(snapshot: ResidencySnapshot): Partial<RuntimeLoadRecord> {
  const fields: Partial<RuntimeLoadRecord> = {
    residency: snapshot.residency,
    expertSlots: snapshot.expertSlots,
    expertCount: snapshot.expertCount,
  };
  for (const key of LOAD_RESIDENCY_FIELDS) {
    const value = snapshot.load[key];
    if (value !== undefined) fields[key] = value;
  }
  return fields;
}

/**
 * Model types whose loads publish a state tier to `memory_governor.dflash2_states.disk`;
 * `''` is a resident of unknown type (counted conservatively so a summed limit is never
 * attributed to one tier). Families with `acceptsCacheDisk` that omit
 * `publishesGovernorStateDisk` (`qwen4_exp`, `hy_v4_flash`) do not publish to
 * `dflash2_states` and are intentionally excluded here.
 */
const STATE_TIER_TYPES: ReadonlySet<string> = new Set([
  ...MODEL_FAMILY_DATA.filter(
    (row) => 'publishesGovernorStateDisk' in row && row.publishesGovernorStateDisk === true,
  ).map((row) => row.id),
  '',
]);

export interface StateRootModelInfo {
  modelType: string;
  stateNamespace?: string | null;
  stateLimitBytes?: number | null;
}

/**
 * One persistent state tier's limit, or null when the figure cannot be attributed
 * unambiguously to one open persistent tier:
 * - Governor-published families (`STATE_TIER_TYPES`, plus unknown `''`) share
 *   `memory_governor.dflash2_states.disk` (which sums across them and reports the
 *   largest mode).
 * - Non-governor families with a per-model disk tier (such as `qwen4_exp`) report
 *   their own open persistent `stateNamespace` and `stateLimitBytes` (from
 *   `coldCacheStats().quotaBytes`).
 * Whenever total persistent state-tier models across both groups is not 1, return
 * `null` so a limit is never misattributed.
 */
export function stateRootLimit(
  disk: { mode: string; limit_bytes: number } | undefined,
  models: readonly (string | StateRootModelInfo)[],
): number | null {
  let governorTiers = 0;
  let nonGovernorTiers = 0;
  let modelLimit: number | null = null;
  for (const entry of models) {
    const modelType = typeof entry === 'string' ? entry : entry.modelType;
    if (STATE_TIER_TYPES.has(modelType)) {
      governorTiers += 1;
      continue;
    }
    if (typeof entry === 'string') continue;
    const hasNamespace = typeof entry.stateNamespace === 'string' && entry.stateNamespace.length > 0;
    if (!hasNamespace) continue;
    nonGovernorTiers += 1;
    modelLimit =
      typeof entry.stateLimitBytes === 'number' && Number.isFinite(entry.stateLimitBytes) && entry.stateLimitBytes > 0
        ? entry.stateLimitBytes
        : null;
  }
  if (governorTiers + nonGovernorTiers !== 1) return null;
  if (governorTiers === 1) {
    if (disk === undefined || disk.mode !== 'persistent') return null;
    return Number.isFinite(disk.limit_bytes) && disk.limit_bytes > 0 ? disk.limit_bytes : null;
  }
  return modelLimit;
}

/** The model's `stateTierNamespace()`: a weak read of its tier, no call into the model thread. */
function stateNamespaceOf(model: object): string | null {
  const read = (model as { stateTierNamespace?: () => unknown }).stateTierNamespace;
  if (typeof read !== 'function') return null;
  try {
    const namespace = read.call(model);
    return typeof namespace === 'string' && namespace.length > 0 ? namespace : null;
  } catch {
    return null;
  }
}

/**
 * The model's own persistent state-tier disk limit (`coldCacheStats().quotaBytes`),
 * read without blocking the model thread. Only returned when the tier is persistent,
 * open (`enabled === true`), has a namespace, and has a positive finite quota.
 */
function stateLimitBytesOf(model: object, stateNamespace: string | null): number | null {
  if (stateNamespace === null) return null;
  const readMode = (model as { stateTierMode?: () => unknown }).stateTierMode;
  const readStats = (model as { coldCacheStats?: () => unknown }).coldCacheStats;
  if (typeof readMode !== 'function' || typeof readStats !== 'function') return null;
  try {
    if (readMode.call(model) !== 'persistent') return null;
    const stats = readStats.call(model) as { enabled?: unknown; quotaBytes?: unknown } | null | undefined;
    if (!stats || typeof stats !== 'object' || stats.enabled !== true) return null;
    return typeof stats.quotaBytes === 'number' && Number.isFinite(stats.quotaBytes) && stats.quotaBytes > 0
      ? stats.quotaBytes
      : null;
  } catch {
    return null;
  }
}

function imagesOf(model: object): boolean | null {
  const ask = (model as { supportsImages?: () => unknown }).supportsImages;
  if (typeof ask !== 'function') return false;
  try {
    return ask.call(model) === true;
  } catch {
    return null;
  }
}

function liveExperts(model: object): RuntimeLiveModel['experts'] {
  const snapshot = readResidency(model);
  return snapshot === null ? null : expertsLiveOf(snapshot);
}

interface LivePoolStatsLike {
  at?: unknown;
  blockCapacity?: unknown;
  allocatedBlocks?: unknown;
  freeBlocks?: unknown;
  reclaimableBlocks?: unknown;
}

/** Lock-free read of the model's paged KV pool counters; never queues a scheduler barrier. */
function livePoolOf(model: object, now: number): RuntimeLiveModel['pool'] {
  const read = (model as { livePoolStats?: () => LivePoolStatsLike | null | undefined }).livePoolStats;
  if (typeof read !== 'function') return null;
  try {
    const stats = read.call(model);
    if (!stats || typeof stats !== 'object') return null;
    const blockCapacity = nonNegOrNull(stats.blockCapacity);
    if (blockCapacity === null || blockCapacity <= 0) return null;
    const observedAt = nonNegOrNull(stats.at);
    return {
      at: observedAt !== null && observedAt > 0 ? observedAt : now,
      blockCapacity,
      allocatedBlocks: nonNegOr0(stats.allocatedBlocks),
      freeBlocks: nonNegOr0(stats.freeBlocks),
      reclaimableBlocks: nonNegOr0(stats.reclaimableBlocks),
    };
  } catch {
    return null;
  }
}

function liveColdCapture(budget: ColdCaptureBudget | null): RuntimeLiveFile['coldCapture'] {
  return budget === null ? null : { blocks: budget.blocksPerTurn, ms: budget.budgetMs };
}

const GOVERNOR_PRESSURES: readonly RuntimeGovernorPressure[] = ['normal', 'warning', 'critical'];

function governorPressure(value: unknown): RuntimeGovernorPressure | null {
  for (const candidate of GOVERNOR_PRESSURES) if (candidate === value) return candidate;
  return null;
}

function nonNegOr0(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0;
}

function nonNegOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

function liveGovernor(gov: SamplerHealth['memory_governor']): RuntimeLiveGovernor | null {
  if (gov === undefined || gov.host === undefined || gov.counters === undefined) return null;
  const pressure = governorPressure(gov.pressure);
  const hostPressure = governorPressure(gov.host.system_pressure);
  if (pressure === null || hostPressure === null || typeof gov.host.growth_allowed !== 'boolean') return null;
  const measured = gov.host.measured === true;
  return {
    pressure,
    hostPressure,
    growthAllowed: gov.host.growth_allowed,
    hostSpareBytes: measured ? nonNegOrNull(gov.host.spare) : null,
    hostSpareReserveBytes: nonNegOr0(gov.host.spare_reserve),
    hostHeadroomBytes: measured ? nonNegOrNull(gov.host.headroom) : null,
    publicationsRefused: nonNegOr0(gov.counters.publications_refused),
    diskStatePublications: nonNegOr0(gov.dflash2_states.disk_state_publications),
    deniedReservations: nonNegOr0(gov.denied_reservations),
    metalOutOfMemory: nonNegOr0(gov.counters.metal_out_of_memory),
  };
}

function buildGovernorRecord(
  gov: SamplerHealth['memory_governor'],
  ts: number,
  startedAt: number,
): RuntimeGovernorRecord | null {
  if (gov === undefined || gov.host === undefined || gov.counters === undefined) return null;
  const pressure = governorPressure(gov.pressure);
  const hostPressure = governorPressure(gov.host.system_pressure);
  if (pressure === null || hostPressure === null || typeof gov.host.growth_allowed !== 'boolean') return null;
  const rec: RuntimeGovernorRecord = {
    v: 1,
    k: 'gov',
    ts,
    pid: process.pid,
    startedAt,
    pressure,
    hostPressure,
    growthAllowed: gov.host.growth_allowed,
    limitBytes: nonNegOr0(gov.limit),
    chargedBytes: nonNegOr0(gov.charged),
    headroomBytes: nonNegOr0(gov.headroom),
    replans: nonNegOr0(gov.counters.replans),
    resourceSuspensions: nonNegOr0(gov.counters.resource_suspensions),
    resourceResumptions: nonNegOr0(gov.counters.resource_resumptions),
    resourceTimeouts: nonNegOr0(gov.counters.resource_timeouts),
    capacityExhausted: nonNegOr0(gov.counters.capacity_exhausted),
    metalOutOfMemory: nonNegOr0(gov.counters.metal_out_of_memory),
    publicationsRefused: nonNegOr0(gov.counters.publications_refused),
    deniedReservations: nonNegOr0(gov.denied_reservations),
  };
  if (gov.ttft_parts_ms !== undefined) {
    rec.ttftPartsMs = {
      ownPrefill: nonNegOr0(gov.ttft_parts_ms.own_prefill),
      claimWait: nonNegOr0(gov.ttft_parts_ms.claim_wait),
      decode: nonNegOr0(gov.ttft_parts_ms.decode),
      otherPrefill: nonNegOr0(gov.ttft_parts_ms.other_prefill),
    };
  }
  if (gov.decode_gap_ms !== undefined) {
    rec.decodeGapMs = {
      p50: nonNegOr0(gov.decode_gap_ms.p50),
      p99: nonNegOr0(gov.decode_gap_ms.p99),
      max: nonNegOr0(gov.decode_gap_ms.max),
    };
  }
  if (gov.decode_gap_causes !== undefined) {
    const gc = gov.decode_gap_causes;
    rec.decodeGapCauses = {
      prefillUnit: { gaps: nonNegOr0(gc.prefill_unit?.gaps), ms: nonNegOr0(gc.prefill_unit?.ms) },
      claimWait: { gaps: nonNegOr0(gc.claim_wait?.gaps), ms: nonNegOr0(gc.claim_wait?.ms) },
      ssdRead: { gaps: nonNegOr0(gc.ssd_read?.gaps), ms: nonNegOr0(gc.ssd_read?.ms) },
      poolRelease: { gaps: nonNegOr0(gc.pool_release?.gaps), ms: nonNegOr0(gc.pool_release?.ms) },
      replan: { gaps: nonNegOr0(gc.replan?.gaps), ms: nonNegOr0(gc.replan?.ms) },
      other: { gaps: nonNegOr0(gc.other?.gaps), ms: nonNegOr0(gc.other?.ms) },
      prefillMs: nonNegOr0(gc.prefill_ms),
    };
  }
  if (gov.claims !== undefined) {
    rec.claims = {
      waiting: nonNegOr0(gov.claims.waiting),
      bytes: nonNegOr0(gov.claims.bytes),
      oldestMs: nonNegOr0(gov.claims.oldest_ms),
    };
  }
  if (gov.resource_waits !== undefined) {
    rec.resourceWaits = {
      memory: nonNegOr0(gov.resource_waits.memory),
      concurrency: nonNegOr0(gov.resource_waits.concurrency),
      suspended: nonNegOr0(gov.resource_waits.suspended),
      draining: gov.resource_waits.draining === true,
      heldBehindRefusal: nonNegOr0(gov.resource_waits.held_behind_refusal),
      oldestMs: nonNegOr0(gov.resource_waits.oldest_ms),
    };
  }
  if (Array.isArray(gov.accounts) && gov.accounts.length > 0) {
    const accounts: Array<{ name: string; current: number }> = [];
    for (const acc of gov.accounts) {
      if (accounts.length >= GOV_ACCOUNTS_MAX) break;
      const name = sanitizeLineText(acc?.name, 64);
      if (name !== undefined) accounts.push({ name, current: nonNegOr0(acc.current) });
    }
    if (accounts.length > 0) rec.accounts = accounts;
  }
  if (Array.isArray(gov.scheduler) && gov.scheduler.length > 0) {
    const schedulers: RuntimeGovernorSchedulerSnapshot[] = [];
    for (const s of gov.scheduler) {
      if (schedulers.length >= GOV_SCHEDULERS_MAX) break;
      const model = sanitizeLineText(s.model, 128);
      const byWidth: Record<string, number> = {};
      if (s.decode_batches_by_width && typeof s.decode_batches_by_width === 'object') {
        for (const [k, v] of Object.entries(s.decode_batches_by_width)) {
          const safeKey = sanitizeLineText(k, 16);
          if (safeKey !== undefined) byWidth[safeKey] = nonNegOr0(v);
        }
      }
      schedulers.push({
        ...(model !== undefined ? { model } : {}),
        modelId: nonNegOr0(s.model_id),
        queued: nonNegOr0(s.queued),
        waitingResources: nonNegOr0(s.waiting_resources),
        waitingPrefix: nonNegOr0(s.waiting_prefix),
        prefilling: nonNegOr0(s.prefilling),
        decoding: nonNegOr0(s.decoding),
        prefillBatches: nonNegOr0(s.prefill_batches),
        prefillRows: nonNegOr0(s.prefill_rows),
        decodeBatches: nonNegOr0(s.decode_batches),
        decodeBatchesByWidth: byWidth,
        decodeGapTargetMs: nonNegOr0(s.decode_gap_target_ms),
        contendedPrefillMs: {
          p50: nonNegOr0(s.contended_prefill_ms?.p50),
          p95: nonNegOr0(s.contended_prefill_ms?.p95),
          p99: nonNegOr0(s.contended_prefill_ms?.p99),
          max: nonNegOr0(s.contended_prefill_ms?.max),
          total: nonNegOr0(s.contended_prefill_ms?.total),
          samples: nonNegOr0(s.contended_prefill_ms?.samples),
        },
        prefillUnits: nonNegOr0(s.prefill_units),
        boundCuts: nonNegOr0(s.bound_cuts),
        replans: nonNegOr0(s.replans),
      });
    }
    if (schedulers.length > 0) rec.scheduler = schedulers;
  }
  if (gov.dflash2_states !== undefined) {
    const ds = gov.dflash2_states;
    const snapshot: RuntimeGovernorDFlash2Snapshot = {
      entries: nonNegOr0(ds.entries),
      bytes: nonNegOr0(ds.bytes),
      checkpointEntries: nonNegOr0(ds.checkpoint_entries),
      checkpointBytes: nonNegOr0(ds.checkpoint_bytes),
      inUse: nonNegOr0(ds.in_use),
      evictions: nonNegOr0(ds.evictions),
      checkpointEvictions: nonNegOr0(ds.checkpoint_evictions),
      diskEntries: nonNegOr0(ds.disk_entries),
      diskBytes: nonNegOr0(ds.disk_bytes),
      offloads: nonNegOr0(ds.offloads),
      offloadFailures: nonNegOr0(ds.offload_failures),
      invalidations: nonNegOr0(ds.invalidations),
      diskPromotions: nonNegOr0(ds.disk_promotions),
      diskPromotionsSkipped: nonNegOr0(ds.disk_promotions_skipped),
      diskStatePublications: nonNegOr0(ds.disk_state_publications),
      checkpointPublications: nonNegOr0(ds.checkpoint_publications),
      replayStatePublications: nonNegOr0(ds.replay_state_publications),
      junctionMaterializations: nonNegOr0(ds.junction_materializations),
      checkpointPublicationFailures: nonNegOr0(ds.checkpoint_publication_failures),
      replayStatePublicationFailures: nonNegOr0(ds.replay_state_publication_failures),
      junctionMaterializationFailures: nonNegOr0(ds.junction_materialization_failures),
      deduplicatedStatePublications: nonNegOr0(ds.deduplicated_state_publications),
      recycledStatePublications: nonNegOr0(ds.recycled_state_publications),
      checkpointRetirements: nonNegOr0(ds.checkpoint_retirements),
      lazyJunctions: nonNegOr0(ds.lazy_junctions),
      disk: {
        mode: sanitizeLineText(ds.disk?.mode, 32) ?? 'off',
        limitBytes: nonNegOr0(ds.disk?.limit_bytes),
        heldBytes: nonNegOr0(ds.disk?.held_bytes),
        takenBack: nonNegOr0(ds.disk?.taken_back?.states),
        writeBehind: {
          waiting: nonNegOr0(ds.disk?.write_behind?.waiting),
          durable: nonNegOr0(ds.disk?.write_behind?.durable),
          unneeded: nonNegOr0(ds.disk?.write_behind?.unneeded),
          refused: nonNegOr0(ds.disk?.write_behind?.refused),
        },
      },
    };
    rec.dflash2States = snapshot;
  }
  if (Array.isArray(gov.decisions) && gov.decisions.length > 0) {
    const tail = gov.decisions.slice(-GOV_DECISIONS_MAX);
    const decisions: string[] = [];
    for (const line of tail) {
      const cleaned = sanitizeLineText(line, GOV_DECISION_LEN_MAX);
      if (cleaned !== undefined) decisions.push(cleaned);
    }
    if (decisions.length > 0) rec.decisions = decisions;
  }
  return rec;
}

function governorPressureKey(rec: RuntimeGovernorRecord): string {
  return `${rec.pressure}:${rec.hostPressure}:${rec.growthAllowed ? 1 : 0}`;
}

function governorCounterKey(rec: RuntimeGovernorRecord): string {
  return [
    rec.replans,
    rec.resourceSuspensions,
    rec.resourceResumptions,
    rec.resourceTimeouts,
    rec.capacityExhausted,
    rec.metalOutOfMemory,
    rec.publicationsRefused,
    rec.deniedReservations,
  ].join(':');
}

function allDigits(text: string): boolean {
  if (text.length === 0) return false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 48 || c > 57) return false;
  }
  return true;
}

/** pid of a `live-<pid>.json` name, or null. */
export function liveFilePid(name: string): number | null {
  if (!name.startsWith('live-') || !name.endsWith('.json')) return null;
  const digits = name.slice(5, name.length - 5);
  return allDigits(digits) ? Number(digits) : null;
}

/** `YYYY-MM-DD` date of a `<YYYY-MM-DD>-<pid>.jsonl` name, or null. */
function seriesFileDay(name: string): string | null {
  if (!name.endsWith('.jsonl') || name.length < 17) return null;
  const day = name.slice(0, 10);
  if (day.charCodeAt(4) !== 45 || day.charCodeAt(7) !== 45 || name.charCodeAt(10) !== 45) return null;
  if (!allDigits(day.slice(0, 4)) || !allDigits(day.slice(5, 7)) || !allDigits(day.slice(8, 10))) return null;
  if (!allDigits(name.slice(11, name.length - 6))) return null;
  return day;
}

/** Remove live files (and their `.tmp`) of dead writers and series files past retention. Best effort. */
async function sweepRuntimeDir(dir: string, now: number, isAlive: (pid: number) => boolean): Promise<void> {
  let names: string[];
  try {
    names = await readdir(dir);
  } catch {
    return;
  }
  const cutoff = new Date(now - RUNTIME_RETENTION_DAYS * DAY_MS).toISOString().slice(0, 10);
  await Promise.all(
    names.map(async (name) => {
      try {
        if (name.endsWith('.tmp')) {
          const tmpPid = liveFilePid(name.slice(0, name.length - 4));
          if (tmpPid !== null && tmpPid !== process.pid && !isAlive(tmpPid)) await unlink(join(dir, name));
          return;
        }
        const pid = liveFilePid(name);
        if (pid !== null) {
          if (pid === process.pid) return;
          let stale = !isAlive(pid);
          if (!stale) {
            const parsed = JSON.parse(await readFile(join(dir, name), 'utf8')) as { ts?: unknown };
            stale = typeof parsed.ts === 'number' && now - parsed.ts >= LIVE_DEAD_AFTER_MS;
          }
          if (stale) await unlink(join(dir, name));
          return;
        }
        const day = seriesFileDay(name);
        if (day !== null && day < cutoff) await unlink(join(dir, name));
      } catch {
        // Best effort: an unreadable file is left for the next sweep.
      }
    }),
  );
}

interface SchedState {
  pending: boolean;
  snapshotBegun: number | undefined;
  pool: RuntimeLiveModel['pool'];
}

interface ModelFacts {
  ctxWindow: number | undefined;
  paged: boolean;
  images: boolean | null;
  hasStateNamespace: boolean;
  hasModelColdLimit: boolean;
  hasResidency: boolean;
  stateNamespace: string | null;
  stateLimitBytes: number | null;
  stateNamespaceAt: number | null;
  experts: RuntimeLiveModel['experts'];
  expertsAt: number | null;
}

interface TickSnapshot {
  counters: TurnCounters;
  inFlight: number;
  queued: number;
  mem?: { activeBytes: number; peakBytes: number; cacheBytes: number; kvPoolBytes?: number };
  procMem?: ProcessMemorySample | null;
  freeVramBytes?: number | null;
  rss?: number;
  rejected?: number;
  health?: SamplerHealth | null;
}

interface BindingView {
  entry: ResidentModel;
  name: string;
  turns: LiveTurn[];
  stats: { live: number; begun: number; lastSettleAt: number };
  active: number;
  queued: number;
}

class Sampler implements RuntimeSampler {
  private readonly now: () => number;
  private readonly trace: RuntimeTrace;
  private readonly dir: string;
  readonly startedAt: number;
  private readonly memory: () => { activeBytes: number; peakBytes: number; cacheBytes: number; kvPoolBytes?: number };
  private readonly processMemory: () => ProcessMemorySample | null;
  private readonly hostRuntimeStats: () => HostRuntimeStats | null | undefined;
  private readonly freeDeviceMemory: () => number | null;
  private readonly wiredLimit: number;
  private readonly formFactor: HostFormFactor | null;
  private readonly hardware: RuntimeHardwareFingerprint;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private nextTickAt = 0;
  private stopped = false;
  private stopPromise: Promise<void> | null = null;

  private busy = false;
  private busySince: number | null = null;
  private busyAccumMs = 0;
  /** Busy since the last sample, also when no tick saw it: a burst between two ticks still gets its sample. */
  private busySinceSample = false;

  private lastSampleAt: number | null = null;
  private lastSampleBusy = false;
  private lastResidentKey = '';
  private lastGovAt: number | null = null;
  private lastGovPressureKey = '';
  private lastGovCounterKey = '';
  private prevCounters: TurnCounters;
  private prevRejected: number;

  /** One entry per load in flight; two loads of one model or one path keep their own entries. */
  private readonly loading = new Set<{ model: string; startedAt: number; path: string }>();
  /** Loads that ended since the last ledger advance, which still folds their time. */
  private readonly endedLoads: LoadSpan[] = [];
  private loads = 0;
  private readonly loaded = new Map<string, { loadedAt: number; loadMs: number }>();

  private readonly sched = new WeakMap<object, SchedState>();
  private readonly facts = new WeakMap<object, ModelFacts>();
  private readonly modelIds = new WeakMap<object, number>();
  private nextModelId = 1;

  private liveWrite: Promise<void> | null = null;
  private liveDirReady = false;
  private readonly work: WorkLedger;
  /** Ledger totals at the previous sample. */
  private prevWork: WorkTotals;

  constructor(private readonly deps: RuntimeSamplerDeps) {
    this.now = deps.now ?? Date.now;
    this.startedAt =
      typeof deps.startedAt === 'number' && Number.isFinite(deps.startedAt) && deps.startedAt >= 0
        ? Math.round(deps.startedAt)
        : (processRuntimeStartedAt ?? this.now());
    this.dir = deps.dir ?? metricsRuntimeDir();
    this.memory = deps.memory ?? safeMemory;
    this.processMemory = deps.processMemory ?? safeProcessMemory;
    this.hostRuntimeStats = deps.hostRuntimeStats ?? safeHostRuntimeStats;
    this.wiredLimit = finiteOr0((deps.wiredLimit ?? safeWiredLimit)());
    this.formFactor = (deps.formFactor ?? safeFormFactor)();
    let caps: Partial<RuntimeCapabilities> | null = null;
    try {
      caps = (deps.runtimeCapabilities ?? safeRuntimeCapabilities)();
    } catch {
      caps = null;
    }
    this.hardware = hardwareFingerprintOf(caps);
    const gitSha = gitShaOf(caps?.gitSha);
    const envFlags = collectAllowlistedEnvFlags(deps.env ?? process.env);
    this.freeDeviceMemory = deps.freeDeviceMemory ?? (() => safeFreeDeviceMemory(this.hardware.backend));
    this.trace =
      deps.trace ??
      new RuntimeTrace({
        dir: this.dir,
        proc: {
          v: 1,
          k: 'proc',
          pid: process.pid,
          startedAt: this.startedAt,
          host: deps.host.kind,
          version: String(pkgJson.version),
          port: deps.host.port,
          wiredLimitBytes: this.wiredLimit,
          totalMemBytes: totalmem(),
          chip: (cpus()[0]?.model ?? '').trim(),
          ...this.hardware,
          ...(gitSha !== undefined ? { gitSha } : {}),
          ...(envFlags !== undefined ? { envFlags } : {}),
        },
      });
    this.prevCounters = turnCounters();
    this.prevRejected = queueRejections();
    this.work = deps.work ?? WORK;
    this.prevWork = this.work.totals();
  }

  start(): void {
    void sweepRuntimeDir(this.dir, this.now(), this.deps.isAlive ?? isProcessAlive);
    setTurnEdgeListener(() => this.onEdge());
    this.tick();
  }

  private livePath(): string {
    return join(this.dir, `live-${process.pid}.json`);
  }

  private onEdge(): void {
    if (this.stopped) return;
    this.noteBusy(this.now(), this.busyNow());
    this.pullIn();
  }

  /**
   * Busy from property reads only; no progress reads. `activeDispatches` stays out: the lane is released
   * after the settle edge with no edge of its own, so counting it stretches every burst to the next tick.
   */
  private busyNow(): boolean {
    if (this.loading.size > 0) return true;
    for (const entry of this.deps.registry.listResidentModels()) {
      const sessions = entry.sessions;
      if (sessions.turnStats().live > 0 || sessions.queueDepth > 0) return true;
    }
    return false;
  }

  private pullIn(): void {
    if (this.stopped) return;
    const at = this.now() + EDGE_COALESCE_MS;
    if (this.timer !== null && this.nextTickAt <= at) return;
    this.schedule(EDGE_COALESCE_MS);
  }

  private schedule(delayMs: number, now = this.now()): void {
    if (this.timer !== null) clearTimeout(this.timer);
    this.nextTickAt = now + delayMs;
    const timer = setTimeout(() => {
      this.timer = null;
      this.tick();
    }, delayMs);
    timer.unref?.();
    this.timer = timer;
  }

  private collect(): BindingView[] {
    const out: BindingView[] = [];
    for (const entry of this.deps.registry.listResidentModels()) {
      const sessions = entry.sessions;
      out.push({
        entry,
        name: this.nameOf(entry),
        turns: sessions.liveTurns(),
        stats: sessions.turnStats(),
        active: sessions.activeDispatches,
        queued: sessions.queueDepth,
      });
    }
    return out;
  }

  private computeBusy(views: BindingView[]): boolean {
    if (this.loading.size > 0) return true;
    for (const view of views) {
      if (view.stats.live > 0 || view.queued > 0) return true;
    }
    return false;
  }

  private noteBusy(now: number, busy: boolean): void {
    if (busy) this.busySinceSample = true;
    if (busy && !this.busy) this.busySince = now;
    else if (!busy && this.busy && this.busySince !== null) {
      this.busyAccumMs += now - this.busySince;
      this.busySince = null;
    }
    this.busy = busy;
  }

  private nameOf(entry: ResidentModel): string {
    const modelId = entry.sessions.identity?.modelId;
    if (modelId !== undefined) return modelId;
    const listed = this.deps.models();
    for (const name of entry.names) if (listed.some((m) => m.name === name)) return name;
    return entry.names[0] ?? 'unknown';
  }

  private modelKey(model: object): string {
    let id = this.modelIds.get(model);
    if (id === undefined) {
      id = this.nextModelId++;
      this.modelIds.set(model, id);
    }
    return String(id);
  }

  private factsOf(entry: ResidentModel): ModelFacts {
    const model = entry.model as object;
    let facts = this.facts.get(model);
    if (facts === undefined) {
      const ctxWindow = entry.sessions.servedWindowTokens;
      let paged = false;
      try {
        paged =
          'hasBlockPagedCache' in entry.model && typeof entry.model.hasBlockPagedCache === 'function'
            ? entry.model.hasBlockPagedCache() === true
            : false;
      } catch {
        // Facts stay at their defaults.
      }
      const hasStateNamespace = typeof (model as { stateTierNamespace?: unknown }).stateTierNamespace === 'function';
      const hasModelColdLimit =
        hasStateNamespace &&
        typeof (model as { stateTierMode?: unknown }).stateTierMode === 'function' &&
        typeof (model as { coldCacheStats?: unknown }).coldCacheStats === 'function';
      const hasResidency = typeof (model as { residencyInfo?: unknown }).residencyInfo === 'function';
      facts = {
        ctxWindow,
        paged,
        images: imagesOf(model),
        hasStateNamespace,
        hasModelColdLimit,
        hasResidency,
        stateNamespace: null,
        stateLimitBytes: null,
        stateNamespaceAt: null,
        experts: null,
        expertsAt: null,
      };
      this.facts.set(model, facts);
    }
    return facts;
  }

  private snapshotTick(views: BindingView[]): TickSnapshot {
    let inFlight = 0;
    let queued = 0;
    for (const view of views) {
      inFlight += view.entry.kind === 'decision' ? view.active : view.turns.length;
      queued += view.queued;
    }
    return { counters: turnCounters(), inFlight, queued };
  }

  /** Fold the ledger up to `now`. The views were collected first: that read credits each live turn's progress. */
  private advanceWork(now: number): WorkTotals {
    const loads: LoadSpan[] = [...this.endedLoads];
    for (const load of this.loading) loads.push({ startedAt: load.startedAt, endedAt: null });
    this.endedLoads.length = 0;
    return this.work.advance(now, loads);
  }

  private memOf(snap: TickSnapshot): {
    activeBytes: number;
    peakBytes: number;
    cacheBytes: number;
    kvPoolBytes?: number;
  } {
    snap.mem ??= this.memory();
    return snap.mem;
  }

  private procMemOf(snap: TickSnapshot): ProcessMemorySample | null {
    if (snap.procMem === undefined) {
      try {
        snap.procMem = this.processMemory();
      } catch {
        snap.procMem = null;
      }
    }
    return snap.procMem;
  }

  private readHostRuntimeStats(): HostRuntimeStats | undefined {
    try {
      const stats = this.hostRuntimeStats();
      return stats && typeof stats === 'object' ? stats : undefined;
    } catch {
      return undefined;
    }
  }

  private freeVramOf(snap: TickSnapshot): number | null {
    if (snap.freeVramBytes === undefined) {
      try {
        const value = this.freeDeviceMemory();
        snap.freeVramBytes = typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
      } catch {
        snap.freeVramBytes = null;
      }
    }
    return snap.freeVramBytes;
  }

  private rssOf(snap: TickSnapshot): number {
    snap.rss ??= process.memoryUsage.rss();
    return snap.rss;
  }

  private rejectedOf(snap: TickSnapshot): number {
    snap.rejected ??= queueRejections();
    return snap.rejected;
  }

  private healthOf(snap: TickSnapshot): SamplerHealth | null {
    if (snap.health === undefined) {
      try {
        snap.health = this.deps.health();
      } catch {
        snap.health = null;
      }
    }
    return snap.health;
  }

  private tick(): void {
    if (this.stopped) return;
    let busy = this.busy;
    let settleDelay: number | null = null;
    let tickOk = false;
    try {
      const now = this.now();
      const views = this.collect();
      busy = this.computeBusy(views);
      this.noteBusy(now, busy);
      const snap = this.snapshotTick(views);
      const work = this.advanceWork(now);
      const rates = this.work.rates(now);
      this.writeLive(now, views, busy, snap, work, rates);
      const residentKey = views.map((v) => this.modelKey(v.entry.model as object)).join(',');
      const interval = busy ? SAMPLE_BUSY_MS : SAMPLE_IDLE_MS;
      if (
        this.lastSampleAt === null ||
        now - this.lastSampleAt >= interval ||
        busy !== this.lastSampleBusy ||
        (!busy && this.busySinceSample) ||
        residentKey !== this.lastResidentKey
      ) {
        this.writeSample(now, views, busy, snap, work);
        this.lastResidentKey = residentKey;
      }
      this.maybeWriteGovernor(now, busy, this.healthOf(snap), false);
      this.snapshotSchedulers(now, views);
      settleDelay = this.nextSchedulerSettleDelayMs(now, views);
      tickOk = true;
    } catch {
      // A sampler failure must never reach inference; the next tick retries.
    }
    if (!this.stopped) {
      const scheduleNow = this.now();
      let delayMs = busy ? HEARTBEAT_BUSY_MS : HEARTBEAT_IDLE_MS;
      if (tickOk && this.lastSampleAt !== null) {
        const interval = busy ? SAMPLE_BUSY_MS : SAMPLE_IDLE_MS;
        const sampleDelay = Math.max(1, interval - (scheduleNow - this.lastSampleAt));
        if (sampleDelay < delayMs) delayMs = sampleDelay;
      }
      if (settleDelay !== null && settleDelay < delayMs) delayMs = settleDelay;
      this.schedule(delayMs, scheduleNow);
    }
  }

  private writeSample(now: number, views: BindingView[], busy: boolean, snap: TickSnapshot, work: WorkTotals): void {
    const mem = this.memOf(snap);
    const memKvPool = nonNegOrNull(mem.kvPoolBytes);
    const counters = snap.counters;
    const rejected = this.rejectedOf(snap);
    const busyMs = this.busyAccumMs + (this.busySince !== null ? now - this.busySince : 0);
    this.busyAccumMs = 0;
    if (this.busySince !== null) this.busySince = now;
    const rec: RuntimeSampleRecord = {
      v: 1,
      k: 'sample',
      ts: now,
      pid: process.pid,
      startedAt: this.startedAt,
      dtMs: this.lastSampleAt === null ? 0 : now - this.lastSampleAt,
      busy,
      busyMs,
      health: this.healthOf(snap)?.status ?? 'error',
      memActive: finiteOr0(mem.activeBytes),
      memPeak: finiteOr0(mem.peakBytes),
      memCache: finiteOr0(mem.cacheBytes),
      ...(memKvPool !== null ? { memKvPool } : {}),
      rss: this.rssOf(snap),
      inFlight: snap.inFlight,
      queued: snap.queued,
      resident: views.length,
      dOk: counters.ok - this.prevCounters.ok,
      dError: counters.error - this.prevCounters.error,
      dCancelled: counters.cancelled - this.prevCounters.cancelled,
      dOutTokens: counters.outputTokens - this.prevCounters.outputTokens,
      dRejected: rejected - this.prevRejected,
      ...workDeltas(work, this.prevWork),
    };
    const dropped = this.trace.takeDropped();
    if (dropped > 0) rec.dropped = dropped;
    const procMem = this.procMemOf(snap);
    if (procMem !== null) {
      if (hasMeasuredRusage(procMem)) {
        rec.physFootprint = procMem.physFootprint;
        if (
          typeof procMem.peakPhysFootprint === 'number' &&
          Number.isFinite(procMem.peakPhysFootprint) &&
          procMem.peakPhysFootprint >= 0
        ) {
          rec.peakPhysFootprint = procMem.peakPhysFootprint;
        }
        if (
          typeof procMem.diskReadBytes === 'number' &&
          Number.isFinite(procMem.diskReadBytes) &&
          procMem.diskReadBytes >= 0
        ) {
          rec.diskReadBytes = procMem.diskReadBytes;
        }
      }
      if (typeof procMem.swapUsed === 'number' && Number.isFinite(procMem.swapUsed) && procMem.swapUsed >= 0) {
        rec.swapUsed = procMem.swapUsed;
      }
      if (typeof procMem.swapTotal === 'number' && Number.isFinite(procMem.swapTotal) && procMem.swapTotal >= 0) {
        rec.swapTotal = procMem.swapTotal;
      }
      if (
        typeof procMem.memorystatusLevel === 'number' &&
        Number.isFinite(procMem.memorystatusLevel) &&
        procMem.memorystatusLevel >= 0
      ) {
        rec.memorystatusLevel = procMem.memorystatusLevel;
      }
    }
    const hostStats = this.readHostRuntimeStats();
    if (hostStats !== undefined) {
      const hostAvailableBytes = nonNegInt(hostStats.hostAvailableBytes);
      if (hostAvailableBytes !== undefined) rec.hostAvailableBytes = hostAvailableBytes;
      const hostWiredBytes = nonNegInt(hostStats.hostWiredBytes);
      if (hostWiredBytes !== undefined) rec.hostWiredBytes = hostWiredBytes;
      const hostCompressorBytes = nonNegInt(hostStats.hostCompressorBytes);
      if (hostCompressorBytes !== undefined) rec.hostCompressorBytes = hostCompressorBytes;
      const thermalState = enumOf(hostStats.thermalState, THERMAL_STATES);
      if (thermalState !== undefined) rec.thermalState = thermalState;
      if (typeof hostStats.lowPowerMode === 'boolean') rec.lowPowerMode = hostStats.lowPowerMode;
    }
    const freeVramBytes = this.freeVramOf(snap);
    if (freeVramBytes !== null) rec.freeVramBytes = freeVramBytes;
    const pipelines = this.pipelineStats();
    if (pipelines !== null) rec.pipelinesCreatedWhileServing = pipelines.createdServing;
    this.prevCounters = counters;
    this.prevRejected = rejected;
    this.prevWork = work;
    this.lastSampleAt = now;
    this.lastSampleBusy = busy;
    this.busySinceSample = busy;
    this.trace.append(rec);
  }

  private maybeWriteGovernor(now: number, busy: boolean, health: SamplerHealth | null, forceOnSched: boolean): void {
    const gov = health?.memory_governor;
    if (gov === undefined) return;
    const rec = buildGovernorRecord(gov, now, this.startedAt);
    if (rec === null) return;
    const pressureKey = governorPressureKey(rec);
    const counterKey = governorCounterKey(rec);
    const elapsed = this.lastGovAt === null ? Infinity : now - this.lastGovAt;
    const shouldWrite =
      this.lastGovAt === null ||
      forceOnSched ||
      pressureKey !== this.lastGovPressureKey ||
      (counterKey !== this.lastGovCounterKey && elapsed >= GOV_COUNTER_DEBOUNCE_MS) ||
      (busy && elapsed >= GOV_BUSY_MS);
    if (!shouldWrite) return;
    this.lastGovAt = now;
    this.lastGovPressureKey = pressureKey;
    this.lastGovCounterKey = counterKey;
    this.trace.append(rec);
  }

  private snapshotSchedulers(now: number, views: BindingView[]): void {
    for (const view of views) {
      const model = view.entry.model as unknown as { schedulerStats?: () => Promise<SchedulerStats> };
      if (typeof model.schedulerStats !== 'function') continue;
      let state = this.sched.get(model);
      if (state === undefined) {
        state = { pending: false, snapshotBegun: undefined, pool: null };
        this.sched.set(model, state);
      }
      const ok = shouldSnapshotScheduler({
        now,
        activeDispatches: view.active,
        queueDepth: view.queued,
        live: view.stats.live,
        begun: view.stats.begun,
        lastSettleAt: view.stats.lastSettleAt,
        pending: state.pending,
        snapshotBegun: state.snapshotBegun,
      });
      if (!ok) continue;
      const current = state;
      const name = view.name;
      const schedulerStats = model.schedulerStats;
      let request: Promise<SchedulerStats> | null;
      try {
        request = view.entry.sessions.tryIdleProbe(() => schedulerStats.call(model));
      } catch {
        current.snapshotBegun = view.stats.begun;
        continue;
      }
      if (request === null) continue;
      const turns = view.stats.begun;
      current.pending = true;
      current.snapshotBegun = turns;
      request.then(
        (stats) => {
          current.pending = false;
          this.onSchedulerStats(name, current, stats, turns);
        },
        () => {
          current.pending = false;
        },
      );
    }
  }

  /**
   * Shortest remaining settle wait for any idle model that still owes a `schedulerStats()`
   * snapshot. Without this, an edge-coalesced idle tick at +250 ms (`< SCHED_IDLE_SETTLE_MS`)
   * sleeps a full `HEARTBEAT_IDLE_MS` (5 s), so models with brief idle gaps never take a reading.
   */
  private nextSchedulerSettleDelayMs(now: number, views: BindingView[]): number | null {
    let soonest: number | null = null;
    for (const view of views) {
      const model = view.entry.model as unknown as { schedulerStats?: () => Promise<SchedulerStats> };
      if (typeof model.schedulerStats !== 'function') continue;
      if (view.active !== 0 || view.queued !== 0 || view.stats.live !== 0) continue;
      const state = this.sched.get(model);
      if (state?.pending) continue;
      if (state !== undefined && state.snapshotBegun !== undefined && state.snapshotBegun === view.stats.begun) {
        continue;
      }
      const remaining = view.stats.lastSettleAt + SCHED_IDLE_SETTLE_MS - now;
      if (remaining <= 0) continue;
      if (soonest === null || remaining < soonest) soonest = remaining;
    }
    return soonest;
  }

  private onSchedulerStats(name: string, state: SchedState, stats: SchedulerStats, turns: number): void {
    if (this.stopped) return;
    if (stats.blockCapacity === 0 && stats.globalSteps === 0) return;
    const ts = this.now();
    const rec: RuntimeSchedRecord = {
      v: 1,
      k: 'sched',
      ts,
      pid: process.pid,
      startedAt: this.startedAt,
      model: name,
      turns,
      blockCapacity: finiteOr0(stats.blockCapacity),
      allocatedBlocks: finiteOr0(stats.allocatedBlocks),
      freeBlocks: finiteOr0(stats.freeBlocks),
      reclaimableBlocks: finiteOr0(stats.reclaimableBlocks),
      watermarkBlocks: finiteOr0(stats.watermarkBlocks),
      reservedBlocks: finiteOr0(stats.reservedBlocks),
      memoryCapacityBytes: finiteOr0(stats.memoryCapacityBytes),
      memoryWatermarkBytes: finiteOr0(stats.memoryWatermarkBytes),
      reservedBlockBytes: finiteOr0(stats.reservedBlockBytes),
      reservedStateBytes: finiteOr0(stats.reservedStateBytes),
      globalSteps: finiteOr0(stats.globalSteps),
      admitted: finiteOr0(stats.admitted),
      completed: finiteOr0(stats.completed),
      maxBatchOccupancy: finiteOr0(stats.maxBatchOccupancy),
      fusedGreedyEpilogueSteps: finiteOr0(stats.fusedGreedyEpilogueSteps),
      admissionDeferredBlocks: finiteOr0(stats.admissionDeferredBlocks),
      admissionDeferredState: finiteOr0(stats.admissionDeferredState),
      rowsAllocEvicted: finiteOr0(stats.rowsAllocEvicted),
      preemptions: finiteOr0(stats.preemptions),
      preemptionsRecompute: finiteOr0(stats.preemptionsRecompute),
      preemptionsSsd: finiteOr0(stats.preemptionsSsd),
      ssdRestoreWaiting: finiteOr0(stats.ssdRestoreWaiting),
      ssdRestoreBytes: finiteOr0(stats.ssdRestoreBytes),
      ssdRestoreWaitMs: finiteOr0(stats.ssdRestoreWaitMs),
      prefillTokens: finiteOr0(stats.prefillTokens),
      prefillMicros: finiteOr0(stats.prefillMicros),
      replans: finiteOr0(stats.replans),
      occHist: (stats.decodeBatchOccupancyHist ?? []).map((b) => [finiteOr0(b.occupancy), finiteOr0(b.steps)]),
    };
    state.pool = {
      at: ts,
      blockCapacity: rec.blockCapacity,
      allocatedBlocks: rec.allocatedBlocks,
      freeBlocks: rec.freeBlocks,
      reclaimableBlocks: rec.reclaimableBlocks,
    };
    this.trace.append(rec);
    try {
      this.maybeWriteGovernor(ts, false, this.deps.health(), true);
    } catch {
      // Best-effort governor flush alongside idle scheduler stats.
    }
  }

  private liveModel(view: BindingView, now: number, busy: boolean): RuntimeLiveModel {
    const sessions = view.entry.sessions;
    const identity = sessions.identity;
    const discovered = this.deps.models().find((m) => m.name === view.name);
    const model = view.entry.model as object;
    const facts = this.factsOf(view.entry);
    if (
      facts.hasStateNamespace &&
      (facts.stateNamespaceAt === null || !busy || now - facts.stateNamespaceAt >= MODEL_META_REFRESH_MS)
    ) {
      facts.stateNamespace = stateNamespaceOf(model);
      facts.stateLimitBytes = facts.hasModelColdLimit ? stateLimitBytesOf(model, facts.stateNamespace) : null;
      facts.stateNamespaceAt = now;
    }
    if (facts.hasResidency && (facts.expertsAt === null || !busy || now - facts.expertsAt >= MODEL_META_REFRESH_MS)) {
      facts.experts = liveExperts(model);
      facts.expertsAt = now;
    }
    const loaded = this.loaded.get(view.name);
    const schedState = this.sched.get(model);
    const livePool = livePoolOf(model, now);
    if (livePool !== null && schedState !== undefined) {
      schedState.pool = livePool;
    }
    return {
      name: view.name,
      modelType: identity?.modelType ?? discovered?.modelType ?? '',
      ctxWindow: facts.ctxWindow ?? identity?.contextWindow ?? discovered?.contextWindow ?? 0,
      paged: facts.paged,
      maxConcurrent: sessions.concurrentAdmissionLimit,
      loadedAt: loaded?.loadedAt ?? null,
      loadMs: loaded?.loadMs ?? null,
      inFlight: view.entry.kind === 'decision' ? view.active : view.turns.length,
      queued: view.queued,
      queueLimit: sessions.queueDepthLimit ?? null,
      pool: livePool ?? schedState?.pool ?? null,
      stateNamespace: facts.stateNamespace,
      experts: facts.experts,
      images: facts.images,
    };
  }

  private liveTurns(views: BindingView[]): RuntimeLiveTurn[] {
    const all: LiveTurn[] = [];
    for (const view of views) for (const turn of view.turns) all.push(turn);
    all.sort((a, b) => a.startedAt - b.startedAt);
    return all.slice(0, LIVE_TURNS_MAX).map((turn) => {
      const p = turn.progress;
      const phase = livePhase(p?.phase);
      const cached = p?.cachedTokens ?? null;
      const prefillTotal = p?.prefillTotal ?? null;
      const slotDetail = phase === 'slot' ? liveSlotReason(p?.slotReason) : null;
      const clientSource = liveClientSource(turn.clientSource);
      return {
        traceId: turn.traceId,
        model: turn.model,
        modelId: turn.modelId,
        ctxWindow: turn.ctxWindow,
        startedAt: turn.startedAt,
        stream: turn.stream,
        dispatch: turn.dispatch,
        phase,
        waitMs: roundedOrNull(p?.waitMs),
        slotMs: roundedOrNull(p?.slotMs),
        slotReason: slotDetail === 'exclusive' ? 'exclusive' : null,
        ...(slotDetail !== null ? { slotDetail } : {}),
        prepareMs: roundedOrNull(p?.prepareMs),
        prefillElapsedMs: roundedOrNull(p?.prefillElapsedMs),
        prefillOwnMs: roundedOrNull(p?.prefillOwnMs),
        decodeElapsedMs: roundedOrNull(p?.decodeElapsedMs),
        promptTokens: cached !== null && prefillTotal !== null ? cached + prefillTotal : null,
        cachedTokens: cached,
        prefillTotal,
        prefillDone: p?.prefillDone ?? null,
        generatedTokens: p?.generatedTokens ?? null,
        clientSession: turn.clientSession,
        ...(clientSource !== undefined ? { clientSource } : {}),
      };
    });
  }

  private buildLive(
    now: number,
    views: BindingView[],
    busy: boolean,
    snap: TickSnapshot,
    work: WorkTotals,
    rates: WorkRates,
  ): RuntimeLiveFile {
    const mem = this.memOf(snap);
    const kvPool = nonNegOrNull(mem.kvPoolBytes);
    const procMem = this.procMemOf(snap);
    const freeVramBytes = this.freeVramOf(snap);
    const counters = snap.counters;
    const health = this.healthOf(snap);
    const models = views.map((view) => this.liveModel(view, now, busy));
    const unhealthyModels =
      health?.unhealthyModels && health.unhealthyModels.length > 0
        ? health.unhealthyModels.map((entry) => ({
            name: sanitizeLineText(entry.id, 128) ?? 'unknown',
            reason: sanitizeLineText(entry.reason, LIVE_ERROR_LEN_MAX) ?? 'unhealthy',
          }))
        : undefined;
    let lastLoad: RuntimeLiveFile['lastLoad'];
    if (
      health?.lastLoad != null &&
      typeof health.lastLoad.startedAt === 'number' &&
      Number.isFinite(health.lastLoad.startedAt)
    ) {
      const error = sanitizeLineText(health.lastLoad.error, LIVE_ERROR_LEN_MAX);
      lastLoad = {
        label: sanitizeLineText(health.lastLoad.label, 128) ?? 'unknown',
        startedAt: health.lastLoad.startedAt,
        ...(typeof health.lastLoad.finishedAt === 'number' && Number.isFinite(health.lastLoad.finishedAt)
          ? { finishedAt: health.lastLoad.finishedAt }
          : {}),
        ...(typeof health.lastLoad.ok === 'boolean' ? { ok: health.lastLoad.ok } : {}),
        ...(error !== undefined ? { error } : {}),
      };
    }
    return {
      v: 3,
      pid: process.pid,
      startedAt: this.startedAt,
      ts: now,
      intervalMs: busy ? HEARTBEAT_BUSY_MS : HEARTBEAT_IDLE_MS,
      host: this.deps.host.kind,
      version: String(pkgJson.version),
      port: this.deps.host.port,
      ...this.hardware,
      formFactor: this.formFactor,
      persistPagedCache: this.deps.host.persistPagedCache,
      coldCapture: liveColdCapture(this.deps.host.coldCapture),
      stateCache: {
        dir: this.deps.host.cacheDir === null ? null : resolve(this.deps.host.cacheDir),
        limitBytes: stateRootLimit(
          health?.memory_governor?.dflash2_states.disk,
          views.map((view, idx) => {
            const model = models[idx]!;
            const facts = this.facts.get(view.entry.model as object);
            return {
              modelType: model.modelType,
              stateNamespace: model.stateNamespace,
              stateLimitBytes: facts?.stateLimitBytes ?? null,
            };
          }),
        ),
      },
      health: health?.status ?? 'error',
      mem: {
        active: finiteOr0(mem.activeBytes),
        peak: finiteOr0(mem.peakBytes),
        cache: finiteOr0(mem.cacheBytes),
        ...(kvPool !== null ? { kvPool } : {}),
        wiredLimit: this.wiredLimit,
        rss: this.rssOf(snap),
        ...(procMem === null
          ? {}
          : {
              ...(hasMeasuredRusage(procMem)
                ? {
                    physFootprint: procMem.physFootprint,
                    ...(typeof procMem.peakPhysFootprint === 'number' &&
                    Number.isFinite(procMem.peakPhysFootprint) &&
                    procMem.peakPhysFootprint >= 0
                      ? { peakPhysFootprint: procMem.peakPhysFootprint }
                      : {}),
                    ...(typeof procMem.diskReadBytes === 'number' &&
                    Number.isFinite(procMem.diskReadBytes) &&
                    procMem.diskReadBytes >= 0
                      ? { diskReadBytes: procMem.diskReadBytes }
                      : {}),
                  }
                : {}),
              ...(typeof procMem.swapUsed === 'number' && Number.isFinite(procMem.swapUsed) && procMem.swapUsed >= 0
                ? { swapUsed: procMem.swapUsed }
                : {}),
              ...(typeof procMem.swapTotal === 'number' && Number.isFinite(procMem.swapTotal) && procMem.swapTotal >= 0
                ? { swapTotal: procMem.swapTotal }
                : {}),
              ...(typeof procMem.memorystatusLevel === 'number' &&
              Number.isFinite(procMem.memorystatusLevel) &&
              procMem.memorystatusLevel >= 0
                ? { memorystatusLevel: procMem.memorystatusLevel }
                : {}),
            }),
        ...(freeVramBytes === null ? {} : { freeVramBytes }),
      },
      governor: liveGovernor(health?.memory_governor),
      ...(unhealthyModels !== undefined ? { unhealthyModels } : {}),
      ...(lastLoad !== undefined ? { lastLoad } : {}),
      work: { ms: roundedWorkMs(work.ms) },
      rates: { windowMs: rates.windowMs, outputTps: rates.outputTps, prefillTps: rates.prefillTps },
      loading: this.liveLoads(),
      counters: {
        ok: counters.ok,
        error: counters.error,
        cancelled: counters.cancelled,
        outputTokens: counters.outputTokens,
        loads: this.loads,
        rejected: this.rejectedOf(snap),
      },
      models,
      turns: this.liveTurns(views),
    };
  }

  private pipelineStats(): PipelineStats | null {
    try {
      return (this.deps.pipelineStats ?? readPipelineStats)();
    } catch {
      return null;
    }
  }

  private liveLoads(): RuntimeLiveLoad[] {
    const read = this.deps.loadProgress ?? readLoadProgress;
    return [...this.loading]
      .sort((a, b) => a.startedAt - b.startedAt)
      .map((load) => {
        let progress: LoadProgress | null = null;
        try {
          progress = read(load.path);
        } catch {
          progress = null;
        }
        return {
          model: load.model,
          startedAt: load.startedAt,
          phase: progress?.phase ?? 'weights',
          stepsDone: progress?.stepsDone ?? null,
          steps: progress?.steps ?? null,
        };
      });
  }

  private writeLive(
    now: number,
    views: BindingView[],
    busy: boolean,
    snap: TickSnapshot,
    work: WorkTotals,
    rates: WorkRates,
  ): void {
    if (this.liveWrite !== null || !this.trace.enabled) return;
    const body = JSON.stringify(this.buildLive(now, views, busy, snap, work, rates));
    const path = this.livePath();
    const tmp = `${path}.tmp`;
    this.liveWrite = (async () => {
      try {
        if (!this.liveDirReady) {
          await mkdir(this.dir, { recursive: true });
          this.liveDirReady = true;
        }
        await writeFile(tmp, body);
        await renameWithWinRetry(tmp, path);
      } catch {
        this.liveDirReady = false;
        await unlink(tmp).catch(() => undefined);
      } finally {
        this.liveWrite = null;
      }
    })();
  }

  async timedLoad<T>(info: TimedLoadInfo<T>, load: () => Promise<T>): Promise<T> {
    if (this.stopped) return load();
    const startedAt = this.now();
    const entry = { model: info.model, startedAt, path: info.path };
    this.loading.add(entry);
    this.noteBusy(startedAt, true);
    this.pullIn();
    let ok = false;
    let warmup: WarmupReport | null = null;
    let residency: ResidencySnapshot | null = null;
    try {
      const result = await load();
      ok = true;
      try {
        warmup = info.warmupOf?.(result) ?? null;
      } catch {
        warmup = null;
      }
      try {
        residency = info.residencyOf?.(result) ?? null;
      } catch {
        residency = null;
      }
      return result;
    } finally {
      const end = this.now();
      const ms = Math.max(0, end - startedAt);
      this.loading.delete(entry);
      if (!this.stopped) this.endedLoads.push({ startedAt, endedAt: end });
      this.loads += 1;
      if (ok) this.loaded.set(info.model, { loadedAt: end, loadMs: ms });
      if (!this.stopped) {
        this.trace.append({
          v: 1,
          k: 'load',
          ts: end,
          pid: process.pid,
          startedAt: this.startedAt,
          model: info.model,
          modelType: info.modelType,
          capability: info.capability,
          ms,
          ok,
          ...(warmup === null ? {} : warmupFields(warmup)),
          ...(residency === null ? {} : residencyFields(residency)),
        });
        this.noteBusy(end, this.busyNow());
        this.pullIn();
      }
    }
  }

  stop(): Promise<void> {
    this.stopPromise ??= this.doStop();
    return this.stopPromise;
  }

  private async doStop(): Promise<void> {
    try {
      const now = this.now();
      try {
        const views = this.collect();
        const busy = this.computeBusy(views);
        this.noteBusy(now, busy);
        const snap = this.snapshotTick(views);
        this.writeSample(now, views, busy, snap, this.advanceWork(now));
      } catch {
        // The exit record still goes out.
      }
      this.stopped = true;
      if (this.timer !== null) clearTimeout(this.timer);
      this.timer = null;
      setTurnEdgeListener(null);
      this.trace.append({
        v: 1,
        k: 'exit',
        ts: now,
        pid: process.pid,
        startedAt: this.startedAt,
        uptimeMs: now - this.startedAt,
      });
      await this.trace.close();
      if (this.liveWrite !== null) await this.liveWrite;
      await unlink(this.livePath()).catch(() => undefined);
      await unlink(`${this.livePath()}.tmp`).catch(() => undefined);
    } finally {
      running = false;
      activeStartedAt = null;
      processRuntimeStartedAt = undefined;
    }
  }
}

/**
 * Start the sampler. Inert (writes nothing) when `MLX_AGENT_METRICS` is off,
 * and for every call after the first in the same process until it stops.
 */
export function startRuntimeSampler(deps: RuntimeSamplerDeps): RuntimeSampler {
  if (metricsEnvDisabled() || running) return INERT;
  running = true;
  const prevReserved = processRuntimeStartedAt;
  try {
    const sampler = new Sampler(deps);
    activeStartedAt = sampler.startedAt;
    processRuntimeStartedAt = sampler.startedAt;
    sampler.start();
    return sampler;
  } catch (err) {
    running = false;
    activeStartedAt = null;
    processRuntimeStartedAt = prevReserved;
    throw err;
  }
}
