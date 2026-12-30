/**
 * Runtime time series of the inference process, appended as JSON Lines to
 * `$HOME/.mlx-node/metrics/runtime/<YYYY-MM-DD>-<pid>.jsonl`, plus the record
 * types of the `live-<pid>.json` heartbeat. Read by the Control Panel ingest
 * (`packages/dashboard/src/ingest/runtime.ts`) and live watcher.
 *
 * Every field is a number, a closed enum or an identifier. The sink is fully
 * async and never throws: telemetry must never stall or break inference.
 */

import { appendFile, mkdir, readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { resolveMlxNodeHome } from './host/paths.js';
import { metricsEnvDisabled, type ExpertResidency } from './metrics-trace.js';
import type { ClientSource } from './turn-trace.js';
import type { WorkMs } from './work-ledger.js';

export type { ClientSource, WorkMs };

export type HostKind = 'serve' | 'launch' | 'desktop' | 'embedded';
export const HOST_KINDS: readonly HostKind[] = ['serve', 'launch', 'desktop', 'embedded'];

export type RuntimeHealth = 'ok' | 'loading' | 'degraded' | 'error';
export type HostFormFactor = 'laptop' | 'desktop';
export type RuntimeCapability = 'chat' | 'audio' | 'rerank' | 'decision' | 'image';
export type ThermalState = 'nominal' | 'fair' | 'serious' | 'critical';
export const THERMAL_STATES: readonly ThermalState[] = ['nominal', 'fair', 'serious', 'critical'];

export type EnvFlagSpec = 'boolean' | 'number' | 'presence' | 'zero_off' | readonly string[];

/**
 * Strict per-key typed schema of performance-tuning `MLX_*` env vars persisted on
 * {@link RuntimeProcRecord.envFlags}. Never includes paths, auth tokens, URLs, or
 * arbitrary user text.
 */
export const ALLOWLISTED_PERF_ENV_SCHEMA: Readonly<Record<string, EnvFlagSpec>> = {
  MLX_QWEN4_METAL_PREFILL_PASS_MS: 'number',
  MLX_QWEN4_CUDA_PREFILL_PASS_MS: 'number',
  MLX_QWEN4_KV_FORMAT: ['bf16', 'int8', 'nvfp4', 'auto'],
  MLX_QWEN4_MAX_LANES: 'number',
  MLX_QWEN4_PAGED: 'boolean',
  MLX_QWEN4_CUDA_FAST: 'zero_off',
  MLX_QWEN4_SSD_KV: 'boolean',
  MLX_QWEN4_SSD_KV_LAYER_PREFILL: 'zero_off',
  MLX_QWEN4_SSD_KV_HOT_SLOTS: 'number',
  MLX_QWEN4_SSD_KV_EVICT: ['lru', 'clock'],
  MLX_QWEN4_SSD_KV_PREFETCH: ['auto', '1', 'true', 'yes', 'on', 'step_ahead', '0', 'false', 'no', 'off'],
  MLX_QWEN4_PREFILL_CHUNK: 'number',
  MLX_QWEN4_PREFIX_STATE_FP32: 'boolean',
  MLX_QWEN4_TREE: 'boolean',
  MLX_QWEN4_GPU_TREE: 'boolean',
  MLX_QWEN4_MULTI_LANE_TREE: 'boolean',
  MLX_QWEN4_TREE_MAX_NODES: 'number',
  MLX_QWEN4_TREE_MIN_NODES: 'number',
  MLX_QWEN4_PREFILL_MOE_LEGACY: 'boolean',
  MLX_DFLASH2_DRAFT_LM_HEAD_Q4: 'boolean',
  MLX_SCHED_MAX_NUM_SEQS: 'number',
  MLX_SCHED_WATERMARK_FRACTION: 'number',
  MLX_SCHED_LONG_PREFILL_TOKENS: 'number',
  MLX_SERVE_FORCE_SERIAL: 'boolean',
  MLX_PAGED_PER_SEQ_CTX: 'boolean',
  MLX_PERSIST_PAGED_CACHE: 'boolean',
  MLX_ENABLE_TF32: 'zero_off',
  MLX_MTP_ADAPTIVE_DEPTH_MODE: ['throughput', 'expected-value', 'expected_value', 'ev'],
  MLX_MTP_CHAINED_CYCLES: 'boolean',
  MLX_GOVERNOR_PHYS_FOOTPRINT_GATE: 'boolean',
  MLX_PROFILE_DECODE: 'presence',
  MLX_AGENT_METRICS: 'boolean',
  MLX_PIPELINE_COUNTER: 'boolean',
};

/**
 * Explicit allowlist of numeric / boolean / enum performance-tuning `MLX_*` env
 * vars persisted on {@link RuntimeProcRecord.envFlags}. Never includes paths,
 * auth tokens, URLs, or arbitrary user text.
 */
export const ALLOWLISTED_PERF_ENV_FLAGS: readonly string[] = Object.keys(ALLOWLISTED_PERF_ENV_SCHEMA);

export type AllowlistedPerfEnvFlag = (typeof ALLOWLISTED_PERF_ENV_FLAGS)[number];

/** Maximum serialized UTF-8 byte length of {@link RuntimeProcRecord.envFlags}. */
export const ENV_FLAGS_MAX_BYTES = 1024;

const SORTED_PERF_ENV_FLAGS: readonly AllowlistedPerfEnvFlag[] = [...ALLOWLISTED_PERF_ENV_FLAGS].sort();
const GIT_SHA_MIN = 7;
const GIT_SHA_MAX = 40;
const ENV_FLAG_VALUE_MAX = 32;

/** `value` when it is 7–40 lowercase hex chars (`0-9`, `a-f`); otherwise `undefined`. */
export function gitShaOf(value: unknown): string | undefined {
  if (typeof value !== 'string' || value.length < GIT_SHA_MIN || value.length > GIT_SHA_MAX) return undefined;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const digit = c >= 48 && c <= 57;
    const hexLower = c >= 97 && c <= 102;
    if (!digit && !hexLower) return undefined;
  }
  return value;
}

function parseDecimalNumber(value: string): number | undefined {
  if (value.length === 0 || value.length > ENV_FLAG_VALUE_MAX) return undefined;
  let i = 0;
  if (value.charCodeAt(0) === 45) {
    i = 1;
  }
  const intStart = i;
  while (i < value.length) {
    const c = value.charCodeAt(i);
    if (c < 48 || c > 57) break;
    i++;
  }
  if (i === intStart) return undefined;
  if (i < value.length) {
    if (value.charCodeAt(i) !== 46) return undefined;
    i++;
    const fracStart = i;
    while (i < value.length) {
      const c = value.charCodeAt(i);
      if (c < 48 || c > 57) break;
      i++;
    }
    if (i === fracStart) return undefined;
  }
  const num = Number(value);
  if (!Number.isFinite(num)) return undefined;
  return num === 0 ? 0 : num;
}

/**
 * Parse and validate one allowlisted env flag value according to its strict
 * per-key {@link EnvFlagSpec}. Rejects any value outside the key's exact type
 * or closed enum set.
 */
export function parseAllowlistedEnvFlagValue(spec: EnvFlagSpec, raw: unknown): string | number | boolean | undefined {
  if (spec === 'presence') {
    return raw === true ? true : undefined;
  }
  if (spec === 'zero_off') {
    return typeof raw === 'boolean' ? raw : undefined;
  }
  if (spec === 'boolean') {
    if (typeof raw === 'boolean') return raw;
    if (typeof raw !== 'string') return undefined;
    const trimmed = raw.trim();
    if (trimmed.length === 0 || trimmed.length > ENV_FLAG_VALUE_MAX) return undefined;
    const lower = trimmed.toLowerCase();
    if (lower === '1' || lower === 'true' || lower === 'on') return true;
    if (lower === '0' || lower === 'false' || lower === 'off') return false;
    return undefined;
  }
  if (spec === 'number') {
    if (typeof raw === 'number') {
      if (!Number.isFinite(raw)) return undefined;
      return raw === 0 ? 0 : raw;
    }
    if (typeof raw !== 'string') return undefined;
    return parseDecimalNumber(raw.trim());
  }
  if (typeof raw !== 'string') return undefined;
  const trimmed = raw.trim();
  if (trimmed.length === 0 || trimmed.length > ENV_FLAG_VALUE_MAX) return undefined;
  const lower = trimmed.toLowerCase();
  return spec.includes(lower) ? lower : undefined;
}

function sanitizeEnvFlagsInner(
  raw: unknown,
  fromProcessEnv: boolean,
): Record<string, string | number | boolean> | undefined {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return undefined;
  const source = raw as Record<string, unknown>;
  const out: Record<string, string | number | boolean> = {};
  let count = 0;
  for (const key of SORTED_PERF_ENV_FLAGS) {
    if (!Object.hasOwn(source, key)) continue;
    const spec = ALLOWLISTED_PERF_ENV_SCHEMA[key];
    if (spec === undefined) continue;
    const value = source[key];
    let parsed: string | number | boolean | undefined;
    if (fromProcessEnv && spec === 'presence') {
      parsed = value !== undefined ? true : undefined;
    } else if (fromProcessEnv && spec === 'zero_off') {
      if (typeof value === 'boolean') {
        parsed = value;
      } else if (typeof value === 'string') {
        const trimmed = value.trim();
        if (trimmed.length > 0) {
          parsed = trimmed !== '0';
        }
      }
    } else {
      parsed = parseAllowlistedEnvFlagValue(spec, value);
    }
    if (parsed === undefined) continue;
    out[key] = parsed;
    if (Buffer.byteLength(JSON.stringify(out), 'utf8') > ENV_FLAGS_MAX_BYTES) {
      delete out[key];
      break;
    }
    count += 1;
  }
  return count > 0 ? out : undefined;
}

/**
 * Sanitize an untrusted `envFlags` map against {@link ALLOWLISTED_PERF_ENV_SCHEMA},
 * preserving deterministic sorted key order and the {@link ENV_FLAGS_MAX_BYTES} cap.
 * Returns `undefined` when no valid allowlisted flags remain.
 */
export function sanitizeEnvFlags(raw: unknown): Record<string, string | number | boolean> | undefined {
  return sanitizeEnvFlagsInner(raw, false);
}

/**
 * Extract, validate, and size-cap the allowlisted `MLX_*` performance-tuning
 * env vars into a deterministic sorted map (`<= ENV_FLAGS_MAX_BYTES` serialized).
 * Presence-only flags (such as `MLX_PROFILE_DECODE`) emit `true` whenever the
 * env var is defined (even as `""`, `"0"`, or `"off"`). Zero-off flags (such as
 * `MLX_QWEN4_CUDA_FAST` and `MLX_ENABLE_TF32`, matching native `is_explicit_zero`)
 * emit `false` only when trimmed to `"0"`, `true` for any other non-empty string,
 * and are omitted when empty.
 * Returns `undefined` when no valid allowlisted flags are set.
 */
export function collectAllowlistedEnvFlags(
  env: Readonly<Record<string, string | number | boolean | undefined>>,
): Record<string, string | number | boolean> | undefined {
  return sanitizeEnvFlagsInner(env, true);
}

/** Per file; beyond it only `load` and `exit` records are appended. */
export const RUNTIME_FILE_MAX_BYTES = 16 * 1024 * 1024;
/** Per-file sub-quota for `gov` records so snapshots never crowd out `sample` / `sched` telemetry. */
export const RUNTIME_GOV_FILE_MAX_BYTES = 4 * 1024 * 1024;
/** Pending appends; the oldest `sample` is dropped first. */
export const SINK_QUEUE_MAX = 256;
/** Days a runtime series file is kept. */
export const RUNTIME_RETENTION_DAYS = 14;
/** One record is one line shorter than this (except `gov`, which has a larger cap). */
const LINE_MAX_BYTES = 4096;
/** One `gov` snapshot record (with up to 32 decision lines + scheduler + dflash2 state) stays under this. */
const GOV_LINE_MAX_BYTES = 16 * 1024;
/** `close()` waits at most this long for the queue to drain. */
const CLOSE_DRAIN_MS = 1000;

/** Directory holding `<YYYY-MM-DD>-<pid>.jsonl` series and `live-<pid>.json` heartbeats. */
export function metricsRuntimeDir(): string {
  return join(resolveMlxNodeHome(), 'metrics', 'runtime');
}

interface RuntimeBase {
  v: 1;
  ts: number;
  pid: number;
  /** Process start (ms since epoch). `${startedAt}-${pid}` is the process key. */
  startedAt: number;
}

/** Backend and GPU hardware fingerprint read once from `getRuntimeCapabilities()`. */
export interface RuntimeHardwareFingerprint {
  backend?: string;
  gpuName?: string;
  gpuCoreCount?: number;
  appleGpuGen?: number;
  metalNax?: boolean;
  cudaSmMajor?: number;
  cudaSmMinor?: number;
  isUnifiedMemory?: boolean;
  mlxVersion?: string;
}

/** First line of every file. */
export interface RuntimeProcRecord extends RuntimeBase, RuntimeHardwareFingerprint {
  k: 'proc';
  host: HostKind;
  /** `@mlx-node/server` package version. */
  version: string;
  port: number;
  wiredLimitBytes: number;
  totalMemBytes: number;
  /** `os.cpus()[0].model`, e.g. `Apple M5 Max`. */
  chip: string;
  /** Short lowercase git commit SHA compiled into the native addon (7–40 hex chars). */
  gitSha?: string;
  /** Allowlisted numeric/boolean/enum `MLX_*` performance-tuning flags effective in this process. */
  envFlags?: Record<string, string | number | boolean>;
}

export interface RuntimeSampleRecord extends RuntimeBase {
  k: 'sample';
  /** Milliseconds since this process's previous sample (0 for the first). */
  dtMs: number;
  /** Busy state at the moment of the sample. */
  busy: boolean;
  /** Milliseconds the process was busy since its previous sample, measured from busy edges. */
  busyMs: number;
  health: RuntimeHealth;
  memActive: number;
  memPeak: number;
  memCache: number;
  /** Exact live resident paged KV cache pool bytes (disjoint from `memActive` and `memCache`); absent when unavailable. */
  memKvPool?: number;
  /** `process.memoryUsage.rss()`. */
  rss: number;
  /** Darwin `ri_phys_footprint` in bytes; absent off macOS or when unavailable. */
  physFootprint?: number;
  /** Darwin `ri_lifetime_max_phys_footprint` in bytes; absent off macOS or when unavailable. */
  peakPhysFootprint?: number;
  /** Host `vm.swapusage` used bytes; absent off macOS or when unavailable. */
  swapUsed?: number;
  /** Host `vm.swapusage` total bytes; absent off macOS or when unavailable. */
  swapTotal?: number;
  /** Darwin `ri_diskio_bytesread` cumulative bytes; absent off macOS or when unavailable. */
  diskReadBytes?: number;
  /** Host `kern.memorystatus_level` percentage; absent off macOS or when unavailable. */
  memorystatusLevel?: number;
  /** Host available memory (free + clean file cache) in bytes; absent when unavailable. */
  hostAvailableBytes?: number;
  /** Host wired memory in bytes; absent when unavailable. */
  hostWiredBytes?: number;
  /** Host VM compressor pool physical bytes; absent when unavailable. */
  hostCompressorBytes?: number;
  /** macOS `NSProcessInfo.thermalState`; absent off macOS or when unavailable. */
  thermalState?: ThermalState;
  /** macOS `NSProcessInfo.isLowPowerModeEnabled`; absent off macOS or when unavailable. */
  lowPowerMode?: boolean;
  /** Free device VRAM in bytes (CUDA); absent on unified-memory hosts or when unavailable. */
  freeVramBytes?: number;
  /** Turns in native flight, all models. */
  inFlight: number;
  /** Requests parked in admission lanes, all models. */
  queued: number;
  /** Distinct resident model objects. */
  resident: number;
  dOk: number;
  dError: number;
  dCancelled: number;
  dOutTokens: number;
  /** Requests answered with HTTP 429 since the previous sample. */
  dRejected: number;
  /** Records the sink dropped since the previous sample. Omitted when 0. */
  dropped?: number;
  /** GPU pipelines created while serving since the process started (cumulative); absent while the counter is off. */
  pipelinesCreatedWhileServing?: number;
  /** Lane-ms per state since the previous sample (`work.ms` of the live file); `loadingMs` is wall ms. */
  loadingMs?: number;
  waitingMs?: number;
  prepareMs?: number;
  prefillMs?: number;
  decodeMs?: number;
  runningMs?: number;
  /** Output tokens after each lane's first, and the ms with at least one lane decoding, since the previous sample. */
  rateOutTokens?: number;
  rateOutMs?: number;
  /** Rated prefill tokens (256+ token prefills) and their lane prefill ms, since the previous sample. */
  ratePrefillTokens?: number;
  ratePrefillMs?: number;
}

/** One idle snapshot of a model's scheduler. Counters are cumulative for the model's lifetime. */
export interface RuntimeSchedRecord extends RuntimeBase {
  k: 'sched';
  model: string;
  /** Turns sent to this model object since its load, read when the stats call was sent. All lanes, not only scheduled. */
  turns: number;
  blockCapacity: number;
  allocatedBlocks: number;
  freeBlocks: number;
  reclaimableBlocks: number;
  watermarkBlocks: number;
  reservedBlocks: number;
  memoryCapacityBytes: number;
  memoryWatermarkBytes: number;
  reservedBlockBytes: number;
  reservedStateBytes: number;
  globalSteps: number;
  admitted: number;
  completed: number;
  maxBatchOccupancy: number;
  fusedGreedyEpilogueSteps: number;
  admissionDeferredBlocks: number;
  admissionDeferredState: number;
  rowsAllocEvicted: number;
  preemptions: number;
  preemptionsRecompute: number;
  preemptionsSsd: number;
  ssdRestoreWaiting: number;
  ssdRestoreBytes: number;
  ssdRestoreWaitMs: number;
  prefillTokens?: number;
  prefillMicros?: number;
  replans?: number;
  /** `[occupancy, steps]` pairs. */
  occHist: Array<[number, number]>;
}

export interface RuntimeGovernorGapCause {
  gaps: number;
  ms: number;
}

export interface RuntimeGovernorSchedulerSnapshot {
  model?: string;
  modelId: number;
  queued: number;
  waitingResources: number;
  waitingPrefix: number;
  prefilling: number;
  decoding: number;
  prefillBatches: number;
  prefillRows: number;
  decodeBatches: number;
  decodeBatchesByWidth: Record<string, number>;
  decodeGapTargetMs: number;
  contendedPrefillMs: { p50: number; p95: number; p99: number; max: number; total: number; samples: number };
  prefillUnits: number;
  boundCuts: number;
  replans: number;
}

export interface RuntimeGovernorDFlash2Snapshot {
  entries: number;
  bytes: number;
  checkpointEntries: number;
  checkpointBytes: number;
  inUse: number;
  evictions: number;
  checkpointEvictions: number;
  diskEntries: number;
  diskBytes: number;
  offloads: number;
  offloadFailures: number;
  invalidations: number;
  diskPromotions: number;
  diskPromotionsSkipped: number;
  diskStatePublications: number;
  checkpointPublications: number;
  replayStatePublications: number;
  junctionMaterializations: number;
  checkpointPublicationFailures: number;
  replayStatePublicationFailures: number;
  junctionMaterializationFailures: number;
  deduplicatedStatePublications: number;
  recycledStatePublications: number;
  checkpointRetirements: number;
  lazyJunctions: number;
  disk: {
    mode: string;
    limitBytes: number;
    heldBytes: number;
    takenBack: number;
    writeBehind: { waiting: number; durable: number; unneeded: number; refused: number };
  };
}

/** Low-cadence persistent snapshot of the process-wide memory governor (`k: 'gov'`). */
export interface RuntimeGovernorRecord extends RuntimeBase {
  k: 'gov';
  pressure: RuntimeGovernorPressure;
  hostPressure: RuntimeGovernorPressure;
  growthAllowed: boolean;
  limitBytes: number;
  chargedBytes: number;
  headroomBytes: number;
  replans: number;
  resourceSuspensions: number;
  resourceResumptions: number;
  resourceTimeouts: number;
  capacityExhausted: number;
  metalOutOfMemory: number;
  publicationsRefused: number;
  deniedReservations: number;
  ttftPartsMs?: { ownPrefill: number; claimWait: number; decode: number; otherPrefill: number };
  decodeGapMs?: { p50: number; p99: number; max: number };
  decodeGapCauses?: {
    prefillUnit: RuntimeGovernorGapCause;
    claimWait: RuntimeGovernorGapCause;
    ssdRead: RuntimeGovernorGapCause;
    poolRelease: RuntimeGovernorGapCause;
    replan: RuntimeGovernorGapCause;
    other: RuntimeGovernorGapCause;
    prefillMs: number;
  };
  claims?: { waiting: number; bytes: number; oldestMs: number };
  resourceWaits?: {
    memory: number;
    concurrency: number;
    suspended: number;
    draining: boolean;
    heldBehindRefusal: number;
    oldestMs: number;
  };
  accounts?: Array<{ name: string; current: number }>;
  scheduler?: RuntimeGovernorSchedulerSnapshot[];
  dflash2States?: RuntimeGovernorDFlash2Snapshot;
  decisions?: string[];
}

export interface RuntimeLoadRecord extends RuntimeBase {
  k: 'load';
  model: string;
  modelType: string;
  capability: RuntimeCapability;
  ms: number;
  ok: boolean;
  /** The load-time warm-up, when the load ran one. */
  warmupMs?: number;
  warmupSteps?: number;
  warmupSkipped?: number;
  warmupReset?: number;
  warmupPipelines?: number;
  warmupCompileMs?: number;
  warmupPeakBytes?: number;
  /**
   * Where the routed experts live after the load, the slots per layer (the expert count on a direct store) and
   * the checkpoint's experts per layer; models with `residencyInfo()` only.
   */
  residency?: ExpertResidency;
  expertSlots?: number;
  expertCount?: number;
  /** The bank bytes the host gate admits beside what stays anonymous, read when residency was chosen. */
  bankBudgetBytes?: number;
  /** Wired + compressor + anonymous − purgeable at that read, and its four parts. */
  liveNonReclaimableBytes?: number;
  hostWiredBytes?: number;
  hostCompressorBytes?: number;
  hostAnonymousBytes?: number;
  hostPurgeableBytes?: number;
  /** What the plan holds beside the experts. */
  anonymousNeedBytes?: number;
  /** This process's MLX active plus cache bytes when residency was chosen. */
  selfMlxBytes?: number;
}

/** Clean shutdown only. A killed process leaves none. */
export interface RuntimeExitRecord extends RuntimeBase {
  k: 'exit';
  uptimeMs: number;
}

export type RuntimeTraceRecord =
  | RuntimeProcRecord
  | RuntimeSampleRecord
  | RuntimeSchedRecord
  | RuntimeGovernorRecord
  | RuntimeLoadRecord
  | RuntimeExitRecord;

export interface RuntimeLiveModel {
  name: string;
  modelType: string;
  ctxWindow: number;
  paged: boolean;
  maxConcurrent: number;
  loadedAt: number | null;
  loadMs: number | null;
  inFlight: number;
  queued: number;
  queueLimit: number | null;
  /** Live atomic pool snapshot when available, else last idle scheduler snapshot; null without a pool. */
  pool: {
    at: number;
    blockCapacity: number;
    allocatedBlocks: number;
    freeBlocks: number;
    reclaimableBlocks: number;
  } | null;
  /** The directory name of the model's open persistent state cache under its cache root; null without one. */
  stateNamespace: string | null;
  /**
   * Routed experts per layer held in memory, the checkpoint's experts per layer, and whether the others stream
   * from the SSD; null for a model without `residencyInfo()`.
   */
  experts: { inMemory: number; total: number; streaming: boolean } | null;
  /** The loaded model's `supportsImages()` is true; false without the method; null when the call threw. */
  images: boolean | null;
}

export type RuntimeSlotReason = 'exclusive' | 'coalesce' | 'prefill_order' | 'memory' | 'lane';

export interface RuntimeLiveTurn {
  traceId: string;
  model: string;
  modelId: string | null;
  ctxWindow: number | null;
  startedAt: number;
  stream: boolean;
  dispatch: 'start' | 'continue' | 'continue_tool';
  phase: 'queued' | 'slot' | 'prepare' | 'prefill' | 'decode' | null;
  /** Creation → pickup by the model thread, rounded to ms; null when native does not report it. */
  waitMs: number | null;
  /** Time the scheduler could not start the turn, rounded to ms; null before pickup or when not reported. */
  slotMs: number | null;
  /** Wire-compatible slot reason (`'exclusive'` or null); older remote desktops reject other strings. */
  slotReason: 'exclusive' | null;
  /** Granular slot wait reason while in `slot`; omitted outside `slot` or when unspecified. */
  slotDetail?: RuntimeSlotReason | null;
  /** Time spent preparing the prompt before its prefill, rounded to ms; null before pickup or when not reported. */
  prepareMs: number | null;
  /** Prefill start to the first token (or to now), rounded to ms; null before the prefill. */
  prefillElapsedMs: number | null;
  /** Active GPU time in this turn's own scheduled prefill slices, rounded to ms; null/absent when unavailable. */
  prefillOwnMs?: number | null;
  /** Time since the first token, rounded to ms; null before it. */
  decodeElapsedMs: number | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  prefillTotal: number | null;
  prefillDone: number | null;
  generatedTokens: number | null;
  /** The session the client named on the request (`x-grok-session-id`); null when it named none. */
  clientSession: string | null;
  /** Allowlisted client source the request named (`x-mlx-client`); omitted when absent. */
  clientSource?: ClientSource;
}

/** One model load in flight. `stepsDone` / `steps` are null when native reports no progress for it. */
export interface RuntimeLiveLoad {
  model: string;
  startedAt: number;
  phase: 'weights' | 'kernels';
  stepsDone: number | null;
  steps: number | null;
}

export type RuntimeGovernorPressure = 'normal' | 'warning' | 'critical';

/** Memory governor pressure and publication counters from the last health poll. */
export interface RuntimeLiveGovernor {
  pressure: RuntimeGovernorPressure;
  hostPressure: RuntimeGovernorPressure;
  growthAllowed: boolean;
  hostSpareBytes: number | null;
  hostSpareReserveBytes: number;
  hostHeadroomBytes: number | null;
  publicationsRefused: number;
  diskStatePublications: number;
  deniedReservations: number;
  metalOutOfMemory: number;
}

/** `live-<pid>.json`: replaced atomically (tmp + rename). */
export interface RuntimeLiveFile extends RuntimeHardwareFingerprint {
  v: 3;
  pid: number;
  startedAt: number;
  ts: number;
  /** The writer promises the next write within this many ms. */
  intervalMs: number;
  host: HostKind;
  version: string;
  port: number;
  /** This machine: a Mac with an internal battery is a laptop, any other Mac a desktop; null off macOS. */
  formFactor: HostFormFactor | null;
  /** Whether this engine's model loads see the paged KV disk cache switched on. */
  persistPagedCache: boolean;
  /** The per-turn capture limits the paged loads read; null when the disk cache is off. */
  coldCapture: { blocks: number; ms: number } | null;
  /** The stored states' cache folder (`--cache-dir`, null for the default) and one open tier's limit, else null. */
  stateCache: { dir: string | null; limitBytes: number | null };
  health: RuntimeHealth;
  mem: {
    active: number;
    peak: number;
    cache: number;
    kvPool?: number;
    wiredLimit: number;
    rss: number;
    physFootprint?: number;
    peakPhysFootprint?: number;
    swapUsed?: number;
    swapTotal?: number;
    diskReadBytes?: number;
    memorystatusLevel?: number;
    freeVramBytes?: number;
  };
  /** Memory governor pressure and publication counters from the last health poll; null while inactive. */
  governor: RuntimeLiveGovernor | null;
  /** Resident models whose native model thread panicked or exited abnormally (omitted when healthy). */
  unhealthyModels?: Array<{ name: string; reason: string }>;
  /** Outcome of the most recent load bracket (omitted when no load has settled yet). */
  lastLoad?: { label: string; startedAt: number; finishedAt?: number; ok?: boolean; error?: string };
  /** Lane-ms per state since the process started, rounded; `loading` is wall ms with a load in flight. */
  work: { ms: WorkMs };
  /**
   * Over the last `windowMs`: output tokens per second while at least one lane decodes (all lanes, each lane's first
   * token left out), and prefill tokens per second of lane prefill time (prefills of 256+ tokens, cached prefix not
   * counted). Null when the window holds no such time.
   */
  rates: { windowMs: number; outputTps: number | null; prefillTps: number | null };
  /** Loads in flight, oldest first; empty when idle. */
  loading: RuntimeLiveLoad[];
  counters: { ok: number; error: number; cancelled: number; outputTokens: number; loads: number; rejected: number };
  models: RuntimeLiveModel[];
  /** At most 32, oldest first. */
  turns: RuntimeLiveTurn[];
}

export interface RuntimeTraceOptions {
  dir?: string;
  /** The `proc` record each new day file starts with, stamped with the write time. */
  proc: Omit<RuntimeProcRecord, 'ts'>;
}

/** UTC day of an epoch-ms instant, `YYYY-MM-DD`. */
function utcDay(ts: number): string {
  return new Date(ts).toISOString().slice(0, 10);
}

const GOV_NEEDLE = Buffer.from('"gov"');

/**
 * Sum UTF-8 byte lengths (including line terminators) of existing `k: 'gov'` records in a reopened
 * daily file so the per-file governor sub-quota survives process/sink restarts.
 */
async function measureExistingGovBytes(file: string, existingSize: number): Promise<number> {
  if (existingSize <= 0) return 0;
  if (existingSize >= RUNTIME_FILE_MAX_BYTES) return RUNTIME_GOV_FILE_MAX_BYTES;
  try {
    const buf = await readFile(file);
    let govBytes = 0;
    let offset = 0;
    while (offset < buf.length) {
      const nl = buf.indexOf(0x0a, offset);
      const lineEnd = nl === -1 ? buf.length : nl;
      const nextOffset = nl === -1 ? buf.length : nl + 1;
      if (lineEnd > offset) {
        if (buf.subarray(offset, lineEnd).includes(GOV_NEEDLE)) {
          try {
            const parsed = JSON.parse(buf.toString('utf8', offset, lineEnd)) as { k?: unknown };
            if (parsed !== null && typeof parsed === 'object' && parsed.k === 'gov') {
              govBytes += nextOffset - offset;
            }
          } catch {
            // Ignore torn or unparseable lines.
          }
        }
      }
      offset = nextOffset;
    }
    return govBytes;
  } catch {
    return Math.min(existingSize, RUNTIME_GOV_FILE_MAX_BYTES);
  }
}

/**
 * Async append-only sink: one `appendFile` in flight, FIFO queue capped at
 * {@link SINK_QUEUE_MAX}, day rotation by the record's UTC date, never throws.
 */
export class RuntimeTrace {
  readonly enabled: boolean;
  private readonly dir: string;
  private readonly proc: Omit<RuntimeProcRecord, 'ts'>;
  private readonly queue: RuntimeTraceRecord[] = [];
  private draining: Promise<void> | null = null;
  private dropped = 0;
  private closed = false;
  private file: string | null = null;
  private fileBytes = 0;
  private govFile: string | null = null;
  private govBytesWritten = 0;
  private headerFile: string | null = null;
  private dirReady = false;
  /** The open file may end in a torn line: the next append starts with a line break. */
  private lead = false;

  constructor(opts: RuntimeTraceOptions) {
    this.enabled = !metricsEnvDisabled();
    this.dir = opts.dir ?? metricsRuntimeDir();
    const { gitSha: rawGitSha, envFlags: rawEnvFlags, ...restProc } = opts.proc;
    const gitSha = gitShaOf(rawGitSha);
    const envFlags = rawEnvFlags !== undefined ? sanitizeEnvFlags(rawEnvFlags) : undefined;
    this.proc = {
      ...restProc,
      ...(gitSha !== undefined ? { gitSha } : {}),
      ...(envFlags !== undefined ? { envFlags } : {}),
    };
  }

  fileFor(ts: number): string {
    return join(this.dir, `${utcDay(ts)}-${this.proc.pid}.jsonl`);
  }

  /** Queue one record. Never blocks, never throws. */
  append(rec: RuntimeTraceRecord): void {
    if (!this.enabled || this.closed) return;
    this.queue.push(rec);
    if (this.queue.length > SINK_QUEUE_MAX) {
      let victim = -1;
      for (let i = 0; i < this.queue.length; i++) {
        if (this.queue[i]!.k === 'sample') {
          victim = i;
          break;
        }
      }
      this.queue.splice(victim === -1 ? 0 : victim, 1);
      this.dropped += 1;
    }
    this.draining ??= this.drain();
  }

  /** Records dropped since the last call; resets the count. */
  takeDropped(): number {
    const count = this.dropped;
    this.dropped = 0;
    return count;
  }

  /** Drain the queue (at most {@link CLOSE_DRAIN_MS}), then accept nothing more. */
  async close(): Promise<void> {
    if (this.closed) return;
    const pending = this.draining;
    if (pending !== null) {
      let timer: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([
        pending,
        new Promise<void>((resolve) => {
          timer = setTimeout(resolve, CLOSE_DRAIN_MS);
        }),
      ]);
      if (timer !== undefined) clearTimeout(timer);
    }
    this.closed = true;
    this.queue.length = 0;
  }

  private async drain(): Promise<void> {
    try {
      while (this.queue.length > 0) {
        const rec = this.queue.shift()!;
        try {
          await this.write(rec);
        } catch {
          // A failed append is lost; the next one re-creates the directory and re-stats the file.
          this.dirReady = false;
          this.file = null;
        }
      }
    } finally {
      this.draining = null;
    }
  }

  private async write(rec: RuntimeTraceRecord): Promise<void> {
    const file = this.fileFor(rec.ts);
    if (file !== this.file) {
      if (!this.dirReady) {
        await mkdir(this.dir, { recursive: true });
        this.dirReady = true;
      }
      const fileBytes = await stat(file).then(
        (s) => s.size,
        () => 0,
      );
      if (file !== this.govFile) {
        this.govFile = file;
        this.govBytesWritten = await measureExistingGovBytes(file, fileBytes);
      } else if (fileBytes === 0) {
        this.govBytesWritten = 0;
      }
      this.file = file;
      this.fileBytes = fileBytes;
      this.lead = fileBytes > 0;
    }
    let preSerialized: string | undefined;
    if (rec.k === 'gov') {
      if (this.govBytesWritten >= RUNTIME_GOV_FILE_MAX_BYTES || this.fileBytes >= RUNTIME_FILE_MAX_BYTES) {
        this.dropped += 1;
        return;
      }
      preSerialized = `${JSON.stringify(rec)}\n`;
      const recBytes = Buffer.byteLength(preSerialized);
      if (recBytes >= GOV_LINE_MAX_BYTES) {
        this.dropped += 1;
        return;
      }
      const leadBytes = this.headerFile === file && this.lead ? 1 : 0;
      if (
        this.govBytesWritten + recBytes + leadBytes > RUNTIME_GOV_FILE_MAX_BYTES ||
        this.fileBytes + recBytes + leadBytes > RUNTIME_FILE_MAX_BYTES
      ) {
        this.dropped += 1;
        return;
      }
    } else if (this.fileBytes >= RUNTIME_FILE_MAX_BYTES && rec.k !== 'load' && rec.k !== 'exit') {
      if (rec.k === 'sample' || rec.k === 'sched') this.dropped += 1;
      return;
    }
    if (this.headerFile !== file && rec.k !== 'proc') {
      // An earlier process with the same pid may own this day file: every sink writes its own header.
      this.headerFile = file;
      try {
        await this.appendLine(file, { ...this.proc, ts: rec.ts });
      } catch (err) {
        this.headerFile = null;
        throw err;
      }
    }
    await this.appendLine(file, rec, preSerialized);
    if (rec.k === 'proc') this.headerFile = file;
  }

  private async appendLine(file: string, rec: RuntimeTraceRecord, preSerialized?: string): Promise<void> {
    const json = preSerialized ?? `${JSON.stringify(rec)}\n`;
    const maxBytes = rec.k === 'gov' ? GOV_LINE_MAX_BYTES : LINE_MAX_BYTES;
    if (Buffer.byteLength(json) >= maxBytes) {
      if (rec.k !== 'proc') this.dropped += 1;
      return;
    }
    const line = this.lead ? `\n${json}` : json;
    const lineBytes = Buffer.byteLength(line);
    if (
      rec.k === 'gov' &&
      (this.govBytesWritten + lineBytes > RUNTIME_GOV_FILE_MAX_BYTES ||
        this.fileBytes + lineBytes > RUNTIME_FILE_MAX_BYTES)
    ) {
      this.dropped += 1;
      return;
    }
    if (!this.dirReady) {
      await mkdir(this.dir, { recursive: true });
      this.dirReady = true;
    }
    await appendFile(file, line);
    this.lead = false;
    this.fileBytes += lineBytes;
    if (rec.k === 'gov') this.govBytesWritten += lineBytes;
  }
}
