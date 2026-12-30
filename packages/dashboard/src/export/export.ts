/**
 * Export for debug on the database worker: the snapshot of a session, its scan, and the zip saved from it.
 */

import { createHash, randomUUID } from 'node:crypto';
import {
  closeSync,
  existsSync,
  linkSync,
  lstatSync,
  mkdirSync,
  openSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, sep } from 'node:path';

import type { AgentSessionsReader, SessionRef } from '../agent-sessions/reader.js';
import type { DashboardDb } from '../db/open.js';
import { gitShaOrNull, parseEnvFlags } from '../ingest/runtime.js';
import { collectSession, type ExportOmission, type ScopedOmission, type SessionPick } from './collect.js';
import {
  AGENT_KINDS,
  isCredentialSpan,
  ruleSpans,
  type AgentKind,
  type FindingKind,
  type RuleNames,
} from './detect.js';
import { FindingTable, redactPieces, type Finding, type RedactContext } from './findings.js';
import { buildPerfSummary, type PerfSummary } from './perf-summary.js';
import { PictureBox, processFile, type SnapFile } from './process.js';
import { isRewoundTrace, type RewindCut } from './rewind.js';
import { scrubOf, type ScrubSystem } from './scrub.js';
import {
  EXPORT_GROUPS,
  FINDINGS_SHOWN_MAX,
  type ExportCheckRun,
  type ExportExtra,
  type ExportFinding,
  type ExportGroup,
  type ExportGroupInfo,
  type ExportScanResponse,
  type ExportSaveResponse,
  type PersonalScan,
} from './types.js';
import { writeZip, type ZipEntry } from './zip.js';

export interface ExportHostGpu {
  backend: string;
  totalMemoryBytes: number;
  isUnifiedMemory?: boolean;
}

export interface NativeErrorLogCapture {
  text: string;
  bytes: number;
  limit: number;
  truncated: boolean;
}

/** What only the transport thread knows: the app's secrets, this computer's names, and the setup facts. */
export interface ExportHostInput {
  needles: string[];
  /** False when a key store did not answer in time or failed: `needles` may miss a key. */
  keysComplete: boolean;
  names: ScrubSystem;
  setup: SetupFacts;
  /** The engine's supervisor as the app sees it, free text already scrubbed; null when it does not answer. */
  engine: EngineFacts | null;
  /** Tail of `MLX_NATIVE_ERROR_FILE`, if configured and readable. Redacted by `scanSnapshot`/`saveExport`. */
  nativeErrorLog?: NativeErrorLogCapture | null;
}

export interface EngineProcessModelFacts {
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
  pool: {
    at: number;
    blockCapacity: number;
    allocatedBlocks: number;
    freeBlocks: number;
    reclaimableBlocks: number;
  } | null;
  experts: { inMemory: number; total: number; streaming: boolean } | null;
  images: boolean | null;
}

export interface EngineProcessLoadFacts {
  model: string;
  startedAt: number;
  phase: string;
  stepsDone: number | null;
  steps: number | null;
}

export interface EngineProcessFacts {
  status: string;
  ageMs: number;
  pid: number;
  startedAt: number;
  host: string;
  version: string;
  backend?: string;
  gpuName?: string;
  gpuCoreCount?: number;
  appleGpuGen?: number;
  metalNax?: boolean;
  cudaSmMajor?: number;
  cudaSmMinor?: number;
  isUnifiedMemory?: boolean;
  mlxVersion?: string;
  formFactor: string | null;
  persistPagedCache: boolean | null;
  coldCapture: { blocks: number; ms: number } | null;
  health: string;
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
  governor: {
    pressure: string;
    hostPressure: string;
    growthAllowed: boolean;
    hostSpareBytes: number | null;
    hostSpareReserveBytes: number;
    hostHeadroomBytes: number | null;
    publicationsRefused: number;
    diskStatePublications: number;
    deniedReservations: number;
    metalOutOfMemory: number;
  } | null;
  work?: {
    ms: {
      loading: number;
      waiting: number;
      prepare: number;
      prefill: number;
      decode: number;
      running: number;
    };
  };
  loading?: EngineProcessLoadFacts[];
  unhealthyModels?: Array<{ name: string; reason: string }>;
  lastLoad?: { label: string; startedAt: number; finishedAt?: number; ok?: boolean; error?: string };
  rates: { windowMs: number; outputTps: number | null; prefillTps: number | null };
  counters: { ok: number; error: number; cancelled: number; outputTokens: number; loads: number; rejected: number };
  models: EngineProcessModelFacts[];
}

export interface EngineFacts {
  status: string;
  supervisor: {
    state: string;
    generation: number;
    streak: number;
    shortLivedFailures: number;
    health: string | null;
    lastExit: { verdict: string; code: number | null; signal: string | null; ageMs: number } | null;
    /** `3`, or `20+` at the supervisor's cap. */
    nativeErrors: string;
    lastNativeError: string | null;
    lastNativeErrorAgeMs: number | null;
    startFailure: string | null;
  } | null;
  processes: EngineProcessFacts[];
}

export interface EngineRuntimeProc {
  procKey: string;
  pid: number;
  startedAt: number;
  host: string | null;
  version: string | null;
  chip: string | null;
  wiredLimitBytes: number | null;
  totalMemBytes: number | null;
  backend: string | null;
  gpuName: string | null;
  gpuCoreCount: number | null;
  appleGpuGen: number | null;
  metalNax: boolean | null;
  cudaSmMajor: number | null;
  cudaSmMinor: number | null;
  isUnifiedMemory: boolean | null;
  mlxVersion: string | null;
  gitSha: string | null;
  envFlags: Record<string, string | number | boolean> | null;
  firstTs: number;
  lastTs: number;
  exitTs: number | null;
  uptimeMs: number | null;
}

export interface EngineRuntimeLoad {
  procKey: string;
  ts: number;
  model: string;
  modelType: string | null;
  capability: string | null;
  ms: number | null;
  ok: boolean | null;
  residency: string | null;
  expertSlots: number | null;
  expertCount: number | null;
  bankBudgetBytes: number | null;
  liveNonReclaimableBytes: number | null;
  hostWiredBytes: number | null;
  hostCompressorBytes: number | null;
  hostAnonymousBytes: number | null;
  hostPurgeableBytes: number | null;
  anonymousNeedBytes: number | null;
  selfMlxBytes: number | null;
  warmupMs: number | null;
  warmupSteps: number | null;
  warmupSkipped: number | null;
  warmupReset: number | null;
  warmupPipelines: number | null;
  warmupCompileMs: number | null;
  warmupPeakBytes: number | null;
}

export interface EngineRuntimeSchedDelta {
  baselineTs: number | null;
  globalSteps: number | null;
  admitted: number | null;
  completed: number | null;
  preemptions: number | null;
  preemptionsRecompute: number | null;
  preemptionsSsd: number | null;
  admissionDeferredBlocks: number | null;
  admissionDeferredState: number | null;
  rowsAllocEvicted: number | null;
  ssdRestoreBytes: number | null;
  ssdRestoreWaitMs: number | null;
  prefillTokens: number | null;
  prefillMicros: number | null;
  replans: number | null;
  turns: number | null;
  occHistDelta: Array<[number, number]> | null;
}

export interface EngineRuntimeSched {
  procKey: string;
  ts: number;
  model: string;
  blockCapacity: number | null;
  allocatedBlocks: number | null;
  freeBlocks: number | null;
  reclaimableBlocks: number | null;
  watermarkBlocks: number | null;
  reservedBlocks: number | null;
  memoryCapacityBytes: number | null;
  memoryWatermarkBytes: number | null;
  reservedBlockBytes: number | null;
  reservedStateBytes: number | null;
  globalSteps: number | null;
  admitted: number | null;
  completed: number | null;
  maxBatchOccupancy: number | null;
  fusedGreedyEpilogueSteps: number | null;
  admissionDeferredBlocks: number | null;
  admissionDeferredState: number | null;
  rowsAllocEvicted: number | null;
  preemptions: number | null;
  preemptionsRecompute: number | null;
  preemptionsSsd: number | null;
  ssdRestoreWaiting: number | null;
  ssdRestoreBytes: number | null;
  ssdRestoreWaitMs: number | null;
  prefillTokens: number | null;
  prefillMicros: number | null;
  replans: number | null;
  turns: number | null;
  occHist: Array<[number, number]> | null;
  delta?: EngineRuntimeSchedDelta | null;
}

export interface EngineRuntimeFacts {
  procs: EngineRuntimeProc[];
  loads: EngineRuntimeLoad[];
  sched: EngineRuntimeSched[];
}

export interface SetupHardwareGpu {
  backend: string | null;
  name: string | null;
  coreCount: number | null;
  appleGpuGen: number | null;
  metalNax: boolean | null;
  cudaSm: string | null;
  totalMemoryBytes: number | null;
  freeMemoryBytes: number | null;
  isUnifiedMemory: boolean | null;
  mlxVersion: string | null;
}

export interface SetupHardware {
  platform: string;
  release: string;
  arch: string;
  chip: string | null;
  memoryBytes: number | null;
  diskFreeBytes: number | null;
  gpu: SetupHardwareGpu | null;
}

/** The keys the transport thread read again for a save. */
export interface ExportKeys {
  needles: string[];
  complete: boolean;
}

export interface SetupFacts {
  portato: string;
  platform: string;
  release: string;
  arch: string;
  chip: string | null;
  memoryBytes: number | null;
  diskFreeBytes?: number | null;
  gpu?: ExportHostGpu | null;
  agent: string | null;
  browser?: { available: boolean };
  models: Array<{
    id: string;
    format: string;
    variant: string;
    family: string | null;
    contextTokens: number | null;
  }>;
}

export interface Snapshot {
  id: string;
  sessionId: string;
  takenAt: number;
  files: SnapFile[];
  subagents: number;
  host: ExportHostInput;
  /** The scan's findings: a kept id names one of these. */
  table: FindingTable;
  /** The privacy-filter layer's state at the scan; null before it. */
  personal: PersonalScan | null;
  /** The session's own ids: never taken for a token. */
  knownIds: ReadonlySet<string>;
  /** The session's model, from its files. */
  model: string | null;
  /** Files or tables skipped, truncated, or row-capped during collection. */
  omissions: ScopedOmission[];
  /** Pre-computed perf digest, also summarized in `README.md`. */
  perfSummary: PerfSummary | null;
  /** Root-only `metrics/perf_summary.json` raw text when subagents exist and are excluded at save time. */
  perfSummaryRootOnlyJson?: string | null;
  /** Root-only replacements (or `null` to omit) for session-wide files when subagents are excluded at save time. */
  rootOnlyFiles?: ReadonlyMap<string, string | null>;
  /** Omissions scoped to the root session only when subagents are excluded at save time. */
  rootOnlyOmissions?: ScopedOmission[];
}

const SNAPSHOTS_KEPT = 2;
const SNAPSHOT_TTL_MS = 30 * 60 * 1000;

/** The worker's snapshots: the two newest, each for half an hour. */
export class SnapshotStore {
  private readonly snapshots = new Map<string, Snapshot>();

  private readonly now: () => number;

  constructor(now: () => number = Date.now) {
    this.now = now;
  }

  put(snapshot: Snapshot): void {
    this.prune();
    this.snapshots.set(snapshot.id, snapshot);
    while (this.snapshots.size > SNAPSHOTS_KEPT) {
      const oldest = this.snapshots.keys().next().value;
      if (oldest === undefined) break;
      this.snapshots.delete(oldest);
    }
  }

  get(id: string): Snapshot | null {
    this.prune();
    return this.snapshots.get(id) ?? null;
  }

  private prune(): void {
    const now = this.now();
    for (const [id, snapshot] of this.snapshots) {
      if (now - snapshot.takenAt > SNAPSHOT_TTL_MS) this.snapshots.delete(id);
    }
  }
}

function ruleNames(names: ScrubSystem): RedactContext['names'] {
  const scrub = scrubOf(names, []);
  return { homes: scrub.homes, user: scrub.user, hosts: scrub.host };
}

const ENGINE_SESSION_ERRORS_MAX = 20;
const ENGINE_GLOBAL_ERRORS_MAX = 10;
/** Covers `SCHED_IDLE_SETTLE_MS` (500 ms) + `HEARTBEAT_IDLE_MS` (5 s) + probe latency without leaking later sessions. */
const SCHED_AFTER_SLACK_MS = 10_000;
/** Padding around session traces when pulling `runtime_samples` and `runtime_gov` series. */
const SERIES_WINDOW_PAD_MS = 60_000;
/** 2× `runtime-sampler.ts`'s 60 s idle heartbeat interval: guards PID reuse when an earlier process crashed without an exit record. */
const CRASH_PROC_SLACK_MS = 120_000;
const RUNTIME_PROCS_MAX = 16;
const RUNTIME_FALLBACK_PROCS_MAX = 4;
const RUNTIME_LOADS_MAX = 64;
const RUNTIME_SCHED_MAX = 64;
const RUNTIME_SAMPLES_MAX = 4_000;
const RUNTIME_SCHED_ROWS_MAX = 512;
const RUNTIME_GOV_ROWS_MAX = 512;
const COMPOSER_READ_MAX = 4 * 1024 * 1024;

function rowNum(value: unknown): number | null {
  if (typeof value === 'bigint') return Number(value);
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function rowStr(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function rowBool(value: unknown): boolean | null {
  const n = rowNum(value);
  return n === null ? null : n === 1;
}

function parseOccHist(value: unknown): Array<[number, number]> | null {
  if (typeof value !== 'string') return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch {
    return null;
  }
  if (!Array.isArray(parsed)) return null;
  const out: Array<[number, number]> = [];
  for (const pair of parsed) {
    if (!Array.isArray(pair) || pair.length !== 2) return null;
    if (typeof pair[0] !== 'number' || !Number.isFinite(pair[0])) return null;
    if (typeof pair[1] !== 'number' || !Number.isFinite(pair[1])) return null;
    out.push([pair[0], pair[1]]);
  }
  return out;
}

const PROC_COLUMNS = `proc_key, pid, started_at, host, version, chip, wired_limit_bytes, total_mem_bytes,
  backend, gpu_name, gpu_core_count, apple_gpu_gen, metal_nax,
  cuda_sm_major, cuda_sm_minor, is_unified_memory, mlx_version, git_sha, env_flags_json,
  first_ts, last_ts, exit_ts, uptime_ms`;

const LOAD_COLUMNS = `id, proc_key, ts, model, model_type, capability, ms, ok,
  residency, expert_slots, expert_count,
  bank_budget_bytes, live_non_reclaimable_bytes,
  host_wired_bytes, host_compressor_bytes, host_anonymous_bytes, host_purgeable_bytes,
  anonymous_need_bytes, self_mlx_bytes,
  warmup_ms, warmup_steps, warmup_skipped, warmup_reset,
  warmup_pipelines, warmup_compile_ms, warmup_peak_bytes`;

const SCHED_COLUMNS = `id, proc_key, ts, model,
  block_capacity, allocated_blocks, free_blocks, reclaimable_blocks,
  watermark_blocks, reserved_blocks,
  memory_capacity_bytes, memory_watermark_bytes,
  reserved_block_bytes, reserved_state_bytes,
  global_steps, admitted, completed, max_batch_occupancy,
  fused_greedy_epilogue_steps, admission_deferred_blocks,
  admission_deferred_state, rows_alloc_evicted,
  preemptions, preemptions_recompute, preemptions_ssd,
  ssd_restore_waiting, ssd_restore_bytes, ssd_restore_wait_ms,
  prefill_tokens, prefill_micros, replans,
  turns, occ_hist`;

interface TimeSpan {
  minStartTs: number;
  maxTs: number;
}

interface ProcTraceSpan extends TimeSpan {
  proc: EngineRuntimeProc;
  models: Map<string, TimeSpan>;
}

interface SessionTrace {
  procKey: string | null;
  pid: number | null;
  modelKey: string | null;
  startTs: number;
  ts: number;
}

function mapRuntimeProc(row: Record<string, unknown>): EngineRuntimeProc {
  return {
    procKey: String(row.proc_key),
    pid: rowNum(row.pid) ?? 0,
    startedAt: rowNum(row.started_at) ?? 0,
    host: rowStr(row.host),
    version: rowStr(row.version),
    chip: rowStr(row.chip),
    wiredLimitBytes: rowNum(row.wired_limit_bytes),
    totalMemBytes: rowNum(row.total_mem_bytes),
    backend: rowStr(row.backend),
    gpuName: rowStr(row.gpu_name),
    gpuCoreCount: rowNum(row.gpu_core_count),
    appleGpuGen: rowNum(row.apple_gpu_gen),
    metalNax: rowBool(row.metal_nax),
    cudaSmMajor: rowNum(row.cuda_sm_major),
    cudaSmMinor: rowNum(row.cuda_sm_minor),
    isUnifiedMemory: rowBool(row.is_unified_memory),
    mlxVersion: rowStr(row.mlx_version),
    gitSha: gitShaOrNull(row.git_sha),
    envFlags: parseEnvFlags(row.env_flags_json),
    firstTs: rowNum(row.first_ts) ?? 0,
    lastTs: rowNum(row.last_ts) ?? 0,
    exitTs: rowNum(row.exit_ts),
    uptimeMs: rowNum(row.uptime_ms),
  };
}

function mapRuntimeLoad(row: Record<string, unknown>): EngineRuntimeLoad {
  return {
    procKey: String(row.proc_key),
    ts: rowNum(row.ts) ?? 0,
    model: String(row.model),
    modelType: rowStr(row.model_type),
    capability: rowStr(row.capability),
    ms: rowNum(row.ms),
    ok: rowBool(row.ok),
    residency: rowStr(row.residency),
    expertSlots: rowNum(row.expert_slots),
    expertCount: rowNum(row.expert_count),
    bankBudgetBytes: rowNum(row.bank_budget_bytes),
    liveNonReclaimableBytes: rowNum(row.live_non_reclaimable_bytes),
    hostWiredBytes: rowNum(row.host_wired_bytes),
    hostCompressorBytes: rowNum(row.host_compressor_bytes),
    hostAnonymousBytes: rowNum(row.host_anonymous_bytes),
    hostPurgeableBytes: rowNum(row.host_purgeable_bytes),
    anonymousNeedBytes: rowNum(row.anonymous_need_bytes),
    selfMlxBytes: rowNum(row.self_mlx_bytes),
    warmupMs: rowNum(row.warmup_ms),
    warmupSteps: rowNum(row.warmup_steps),
    warmupSkipped: rowNum(row.warmup_skipped),
    warmupReset: rowNum(row.warmup_reset),
    warmupPipelines: rowNum(row.warmup_pipelines),
    warmupCompileMs: rowNum(row.warmup_compile_ms),
    warmupPeakBytes: rowNum(row.warmup_peak_bytes),
  };
}

function mapRuntimeSched(row: Record<string, unknown>): EngineRuntimeSched {
  return {
    procKey: String(row.proc_key),
    ts: rowNum(row.ts) ?? 0,
    model: String(row.model),
    blockCapacity: rowNum(row.block_capacity),
    allocatedBlocks: rowNum(row.allocated_blocks),
    freeBlocks: rowNum(row.free_blocks),
    reclaimableBlocks: rowNum(row.reclaimable_blocks),
    watermarkBlocks: rowNum(row.watermark_blocks),
    reservedBlocks: rowNum(row.reserved_blocks),
    memoryCapacityBytes: rowNum(row.memory_capacity_bytes),
    memoryWatermarkBytes: rowNum(row.memory_watermark_bytes),
    reservedBlockBytes: rowNum(row.reserved_block_bytes),
    reservedStateBytes: rowNum(row.reserved_state_bytes),
    globalSteps: rowNum(row.global_steps),
    admitted: rowNum(row.admitted),
    completed: rowNum(row.completed),
    maxBatchOccupancy: rowNum(row.max_batch_occupancy),
    fusedGreedyEpilogueSteps: rowNum(row.fused_greedy_epilogue_steps),
    admissionDeferredBlocks: rowNum(row.admission_deferred_blocks),
    admissionDeferredState: rowNum(row.admission_deferred_state),
    rowsAllocEvicted: rowNum(row.rows_alloc_evicted),
    preemptions: rowNum(row.preemptions),
    preemptionsRecompute: rowNum(row.preemptions_recompute),
    preemptionsSsd: rowNum(row.preemptions_ssd),
    ssdRestoreWaiting: rowNum(row.ssd_restore_waiting),
    ssdRestoreBytes: rowNum(row.ssd_restore_bytes),
    ssdRestoreWaitMs: rowNum(row.ssd_restore_wait_ms),
    prefillTokens: rowNum(row.prefill_tokens),
    prefillMicros: rowNum(row.prefill_micros),
    replans: rowNum(row.replans),
    turns: rowNum(row.turns),
    occHist: parseOccHist(row.occ_hist),
  };
}

function diffCounter(endVal: number | null, baseVal: number | null): number | null {
  if (endVal === null) return null;
  if (baseVal === null) return endVal;
  return Math.max(0, endVal - baseVal);
}

function diffOccHist(
  endHist: Array<[number, number]> | null,
  baseHist: Array<[number, number]> | null,
): Array<[number, number]> | null {
  if (endHist === null) return null;
  const baseMap = new Map<number, number>();
  if (baseHist !== null) {
    for (const [occ, steps] of baseHist) baseMap.set(occ, (baseMap.get(occ) ?? 0) + steps);
  }
  const out: Array<[number, number]> = [];
  for (const [occ, steps] of endHist) {
    const delta = steps - (baseMap.get(occ) ?? 0);
    if (delta > 0) out.push([occ, delta]);
  }
  return out.sort((a, b) => a[0] - b[0]);
}

function computeSchedDelta(end: EngineRuntimeSched, baseline: EngineRuntimeSched | null): EngineRuntimeSchedDelta {
  return {
    baselineTs: baseline === null ? null : baseline.ts,
    globalSteps: diffCounter(end.globalSteps, baseline?.globalSteps ?? null),
    admitted: diffCounter(end.admitted, baseline?.admitted ?? null),
    completed: diffCounter(end.completed, baseline?.completed ?? null),
    preemptions: diffCounter(end.preemptions, baseline?.preemptions ?? null),
    preemptionsRecompute: diffCounter(end.preemptionsRecompute, baseline?.preemptionsRecompute ?? null),
    preemptionsSsd: diffCounter(end.preemptionsSsd, baseline?.preemptionsSsd ?? null),
    admissionDeferredBlocks: diffCounter(end.admissionDeferredBlocks, baseline?.admissionDeferredBlocks ?? null),
    admissionDeferredState: diffCounter(end.admissionDeferredState, baseline?.admissionDeferredState ?? null),
    rowsAllocEvicted: diffCounter(end.rowsAllocEvicted, baseline?.rowsAllocEvicted ?? null),
    ssdRestoreBytes: diffCounter(end.ssdRestoreBytes, baseline?.ssdRestoreBytes ?? null),
    ssdRestoreWaitMs: diffCounter(end.ssdRestoreWaitMs, baseline?.ssdRestoreWaitMs ?? null),
    prefillTokens: diffCounter(end.prefillTokens, baseline?.prefillTokens ?? null),
    prefillMicros: diffCounter(end.prefillMicros, baseline?.prefillMicros ?? null),
    replans: diffCounter(end.replans, baseline?.replans ?? null),
    turns: diffCounter(end.turns, baseline?.turns ?? null),
    occHistDelta: diffOccHist(end.occHist, baseline?.occHist ?? null),
  };
}

function stripDbRow(row: Record<string, unknown>, omit: readonly string[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(row)) {
    if (omit.includes(key)) continue;
    out[key] = typeof value === 'bigint' ? Number(value) : value;
  }
  return out;
}

function mapSchedJsonlRow(row: Record<string, unknown>): Record<string, unknown> {
  const out = stripDbRow(row, ['id', 'source_file', 'occ_hist']);
  out.occ_hist = parseOccHist(row.occ_hist);
  return out;
}

function mapGovJsonlRow(row: Record<string, unknown>): Record<string, unknown> {
  const out = stripDbRow(row, ['id', 'source_file', 'detail_json']);
  if (typeof row.detail_json === 'string') {
    const parsed = parseLine(row.detail_json);
    if (isObject(parsed)) Object.assign(out, parsed);
  }
  return out;
}

interface CollectedRuntimeBundle {
  runtime: EngineRuntimeFacts;
  samples: Array<Record<string, unknown>>;
  schedRows: Array<Record<string, unknown>>;
  governorRows: Array<Record<string, unknown>>;
}

function runtimeSamplesWindow(
  sqlite: DashboardDb['sqlite'],
  orderedProcs: readonly EngineRuntimeProc[],
  byProcKey: ReadonlyMap<string, ProcTraceSpan>,
): { samples: Array<Record<string, unknown>>; capped: boolean } {
  if (orderedProcs.length === 0) return { samples: [], capped: false };
  const baselineBeforeStmt = sqlite.prepare(
    `SELECT * FROM runtime_samples WHERE proc_key = ? AND ts <= ? ORDER BY ts DESC, id DESC LIMIT 1`,
  );
  const earliestInWindowStmt = sqlite.prepare(
    `SELECT * FROM runtime_samples WHERE proc_key = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC, id ASC LIMIT 1`,
  );
  const latestStmt = sqlite.prepare(
    `SELECT * FROM runtime_samples WHERE proc_key = ? AND ts <= ? ORDER BY ts DESC, id DESC LIMIT 1`,
  );
  const windowStmt = sqlite.prepare(
    `SELECT * FROM runtime_samples WHERE proc_key = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC, id ASC LIMIT ?`,
  );

  interface ProcWindow {
    proc: EngineRuntimeProc;
    fromTs: number;
    windowEnd: number;
    pinnedIds: Set<number>;
  }

  const pinnedById = new Map<number, Record<string, unknown>>();
  const procWindows: ProcWindow[] = [];

  for (const proc of orderedProcs) {
    const entry = byProcKey.get(proc.procKey)!;
    const firstTs = entry.minStartTs;
    const fromTs = firstTs - SERIES_WINDOW_PAD_MS;
    const windowEnd =
      proc.exitTs !== null
        ? Math.min(entry.maxTs + SERIES_WINDOW_PAD_MS, proc.exitTs)
        : entry.maxTs + SERIES_WINDOW_PAD_MS;
    const pinnedIds = new Set<number>();

    const baselineRow =
      (baselineBeforeStmt.get(proc.procKey, firstTs) as Record<string, unknown> | undefined) ??
      (earliestInWindowStmt.get(proc.procKey, fromTs, windowEnd) as Record<string, unknown> | undefined);
    if (baselineRow !== undefined) {
      const id = rowNum(baselineRow.id) ?? 0;
      pinnedIds.add(id);
      pinnedById.set(id, baselineRow);
    }

    const latestRow = latestStmt.get(proc.procKey, windowEnd) as Record<string, unknown> | undefined;
    if (latestRow !== undefined) {
      const id = rowNum(latestRow.id) ?? 0;
      pinnedIds.add(id);
      pinnedById.set(id, latestRow);
    }

    procWindows.push({ proc, fromTs, windowEnd, pinnedIds });
  }

  const remaining = Math.max(0, RUNTIME_SAMPLES_MAX - pinnedById.size);
  const baseShare = Math.floor(remaining / procWindows.length);
  const extra = remaining % procWindows.length;
  const interiorRows: Array<Record<string, unknown>> = [];
  let capped = false;

  for (let i = 0; i < procWindows.length; i++) {
    const pw = procWindows[i]!;
    const share = baseShare + (i < extra ? 1 : 0);
    const fetchLimit = share + pw.pinnedIds.size + 1;
    const rows = windowStmt.all(pw.proc.procKey, pw.fromTs, pw.windowEnd, fetchLimit) as Array<Record<string, unknown>>;
    const unpinned: Array<Record<string, unknown>> = [];
    for (const row of rows) {
      const id = rowNum(row.id) ?? 0;
      if (pinnedById.has(id)) continue;
      unpinned.push(row);
    }
    if (unpinned.length > share) {
      capped = true;
      for (let j = 0; j < share; j++) interiorRows.push(unpinned[j]!);
    } else {
      for (const row of unpinned) interiorRows.push(row);
    }
  }

  const combined = [...pinnedById.values(), ...interiorRows];
  combined.sort((a, b) => (rowNum(a.ts) ?? 0) - (rowNum(b.ts) ?? 0) || (rowNum(a.id) ?? 0) - (rowNum(b.id) ?? 0));
  return {
    samples: combined.map((row) => stripDbRow(row, ['id', 'source_file'])),
    capped,
  };
}

function collectEngineRuntime(
  dash: DashboardDb,
  sessionIds: readonly string[],
  rewindCuts?: ReadonlyMap<string, RewindCut>,
  omissions?: ScopedOmission[],
): CollectedRuntimeBundle {
  const { sqlite } = dash;
  const traces: SessionTrace[] = [];
  const directProcKeys = new Set<string>();
  const pids = new Set<number>();
  const pidTraces: SessionTrace[] = [];
  const nullPidTraces: SessionTrace[] = [];
  let nullMinStartTs = Number.POSITIVE_INFINITY;
  let nullMaxTs = Number.NEGATIVE_INFINITY;

  const traceStmt = sqlite.prepare(
    `SELECT proc_key, pid, model_key, start_ts, ts, duration_ms FROM traces WHERE client_session = ?`,
  );
  for (const id of sessionIds) {
    const cut = rewindCuts?.get(id) ?? null;
    for (const row of traceStmt.all(id) as Array<Record<string, unknown>>) {
      const ts = rowNum(row.ts);
      if (ts === null) continue;
      const durationMs = rowNum(row.duration_ms);
      if (isRewoundTrace(ts, durationMs, cut)) continue;
      const rawStartTs = rowNum(row.start_ts);
      const startTs =
        rawStartTs !== null && rawStartTs > 0 && rawStartTs <= ts
          ? rawStartTs
          : durationMs !== null && durationMs > 0
            ? ts - Math.trunc(durationMs)
            : ts;
      const procKeyRaw = rowStr(row.proc_key);
      const procKey = procKeyRaw !== null && procKeyRaw.length > 0 ? procKeyRaw : null;
      const pid = rowNum(row.pid);
      const modelKey = rowStr(row.model_key);
      const trace: SessionTrace = { procKey, pid, modelKey, startTs, ts };
      traces.push(trace);
      if (procKey !== null) {
        directProcKeys.add(procKey);
      } else if (pid !== null) {
        pids.add(pid);
        pidTraces.push(trace);
      } else {
        nullPidTraces.push(trace);
        if (startTs < nullMinStartTs) nullMinStartTs = startTs;
        if (ts > nullMaxTs) nullMaxTs = ts;
      }
    }
  }

  const hasTraces = traces.length > 0;
  const byProcKey = new Map<string, ProcTraceSpan>();
  const fallbackProcs = new Map<string, EngineRuntimeProc>();

  const recordModelSpan = (
    models: Map<string, TimeSpan>,
    modelKey: string | null,
    startTs: number,
    ts: number,
  ): void => {
    if (modelKey === null || modelKey.length === 0 || modelKey === 'unknown') return;
    const prev = models.get(modelKey);
    if (prev === undefined) {
      models.set(modelKey, { minStartTs: startTs, maxTs: ts });
    } else {
      if (startTs < prev.minStartTs) prev.minStartTs = startTs;
      if (ts > prev.maxTs) prev.maxTs = ts;
    }
  };

  const recordProcTrace = (proc: EngineRuntimeProc, trace: SessionTrace): void => {
    let entry = byProcKey.get(proc.procKey);
    if (entry === undefined) {
      entry = { proc, minStartTs: trace.startTs, maxTs: trace.ts, models: new Map() };
      byProcKey.set(proc.procKey, entry);
    } else {
      if (trace.startTs < entry.minStartTs) entry.minStartTs = trace.startTs;
      if (trace.ts > entry.maxTs) entry.maxTs = trace.ts;
    }
    recordModelSpan(entry.models, trace.modelKey, trace.startTs, trace.ts);
  };

  const procCoversStart = (c: EngineRuntimeProc, startTs: number): boolean =>
    c.exitTs !== null ? c.exitTs >= startTs : c.lastTs + CRASH_PROC_SLACK_MS >= startTs;

  if (!hasTraces) {
    const rows = sqlite
      .prepare(
        `SELECT ${PROC_COLUMNS} FROM runtime_procs ORDER BY last_ts DESC, started_at DESC LIMIT ${String(RUNTIME_FALLBACK_PROCS_MAX)}`,
      )
      .all() as Array<Record<string, unknown>>;
    for (const row of rows) {
      const proc = mapRuntimeProc(row);
      if (!fallbackProcs.has(proc.procKey)) fallbackProcs.set(proc.procKey, proc);
    }
  } else {
    if (directProcKeys.size > 0) {
      const procByKeyStmt = sqlite.prepare(`SELECT ${PROC_COLUMNS} FROM runtime_procs WHERE proc_key = ?`);
      const procsByKey = new Map<string, EngineRuntimeProc>();
      for (const pk of directProcKeys) {
        const row = procByKeyStmt.get(pk) as Record<string, unknown> | undefined;
        if (row !== undefined) procsByKey.set(pk, mapRuntimeProc(row));
      }
      for (const trace of traces) {
        if (trace.procKey === null) continue;
        const proc = procsByKey.get(trace.procKey);
        if (proc !== undefined) {
          recordProcTrace(proc, trace);
        } else if (trace.pid !== null) {
          pids.add(trace.pid);
          pidTraces.push(trace);
        }
      }
    }

    if (pids.size > 0) {
      const procByPidStmt = sqlite.prepare(
        `SELECT ${PROC_COLUMNS} FROM runtime_procs WHERE pid = ? ORDER BY started_at DESC, proc_key ASC`,
      );
      const procsByPid = new Map<number, EngineRuntimeProc[]>();
      for (const pid of pids) {
        const rows = procByPidStmt.all(pid) as Array<Record<string, unknown>>;
        if (rows.length > 0) procsByPid.set(pid, rows.map(mapRuntimeProc));
      }
      for (const trace of pidTraces) {
        if (trace.pid === null) continue;
        const candidates = procsByPid.get(trace.pid);
        if (candidates === undefined) continue;
        const proc =
          candidates.find((c) => c.startedAt <= trace.startTs && procCoversStart(c, trace.startTs)) ??
          candidates.find((c) => c.startedAt <= trace.ts && procCoversStart(c, trace.startTs));
        if (proc !== undefined) recordProcTrace(proc, trace);
      }
    }

    if (byProcKey.size === 0 && nullPidTraces.length > 0) {
      const rows = sqlite
        .prepare(
          `SELECT ${PROC_COLUMNS} FROM runtime_procs
           WHERE started_at <= ? AND (exit_ts >= ? OR (exit_ts IS NULL AND last_ts >= ?))
           ORDER BY last_ts DESC, started_at DESC
           LIMIT ${String(RUNTIME_PROCS_MAX)}`,
        )
        .all(nullMaxTs, nullMinStartTs, nullMinStartTs - CRASH_PROC_SLACK_MS) as Array<Record<string, unknown>>;
      for (const row of rows) {
        const proc = mapRuntimeProc(row);
        for (const trace of nullPidTraces) {
          if (proc.startedAt <= trace.ts && procCoversStart(proc, trace.startTs)) {
            recordProcTrace(proc, trace);
          }
        }
      }
    }
  }

  const procs = (hasTraces ? [...byProcKey.values()].map((e) => e.proc) : [...fallbackProcs.values()])
    .sort((a, b) => b.startedAt - a.startedAt || a.procKey.localeCompare(b.procKey))
    .slice(0, RUNTIME_PROCS_MAX);
  if (procs.length === 0) {
    return { runtime: { procs: [], loads: [], sched: [] }, samples: [], schedRows: [], governorRows: [] };
  }

  const loadPrevByModelStmt = hasTraces
    ? sqlite.prepare(
        `SELECT ${LOAD_COLUMNS}
         FROM runtime_loads
         WHERE proc_key = ? AND model = ? AND ts <= ?
         ORDER BY ts DESC, id DESC
         LIMIT 1`,
      )
    : null;
  const loadInWindowByModelStmt = hasTraces
    ? sqlite.prepare(
        `SELECT ${LOAD_COLUMNS}
         FROM runtime_loads
         WHERE proc_key = ? AND model = ? AND ts > ? AND ts <= ?
         ORDER BY ts DESC, id DESC
         LIMIT ${String(RUNTIME_LOADS_MAX)}`,
      )
    : null;
  const loadNextByModelStmt = hasTraces
    ? sqlite.prepare(
        `SELECT ts
         FROM runtime_loads
         WHERE proc_key = ? AND model = ? AND ok = 1 AND ts > ? AND ts <= ?
         ORDER BY ts ASC, id ASC
         LIMIT 1`,
      )
    : null;
  const loadBoundedStmt = hasTraces
    ? sqlite.prepare(
        `SELECT ${LOAD_COLUMNS}
         FROM runtime_loads
         WHERE proc_key = ? AND ts >= ? AND ts <= ?
         ORDER BY ts DESC, id DESC
         LIMIT ${String(RUNTIME_LOADS_MAX)}`,
      )
    : null;
  const loadUnboundedStmt = hasTraces
    ? null
    : sqlite.prepare(
        `SELECT ${LOAD_COLUMNS}
         FROM runtime_loads
         WHERE proc_key = ?
         ORDER BY ts DESC, id DESC
         LIMIT ${String(RUNTIME_LOADS_MAX)}`,
      );

  const schedByModelStmt = hasTraces
    ? sqlite.prepare(
        `SELECT ${SCHED_COLUMNS}
         FROM runtime_sched
         WHERE proc_key = ? AND model = ? AND ts >= ? AND ts <= ?
         ORDER BY ts DESC, id DESC
         LIMIT 1`,
      )
    : null;
  const schedWindowByModelStmt = hasTraces
    ? sqlite.prepare(
        `SELECT ${SCHED_COLUMNS}
         FROM runtime_sched
         WHERE proc_key = ? AND model = ? AND ts > ? AND ts <= ?
         ORDER BY ts ASC, id ASC
         LIMIT ?`,
      )
    : null;
  const schedBoundedStmt = hasTraces
    ? sqlite.prepare(
        `SELECT ${SCHED_COLUMNS}
         FROM (
           SELECT *, ROW_NUMBER() OVER (PARTITION BY model ORDER BY ts DESC, id DESC) AS rn
           FROM runtime_sched
           WHERE proc_key = ? AND ts >= ? AND ts <= ?
         )
         WHERE rn = 1
         ORDER BY ts DESC, model ASC
         LIMIT ${String(RUNTIME_SCHED_MAX)}`,
      )
    : null;
  const schedUnboundedStmt = hasTraces
    ? null
    : sqlite.prepare(
        `SELECT ${SCHED_COLUMNS}
         FROM (
           SELECT *, ROW_NUMBER() OVER (PARTITION BY model ORDER BY ts DESC, id DESC) AS rn
           FROM runtime_sched
           WHERE proc_key = ?
         )
         WHERE rn = 1
         ORDER BY ts DESC, model ASC
         LIMIT ${String(RUNTIME_SCHED_MAX)}`,
      );

  const schedCutoffOf = (maxTs: number, exitTs: number | null): number =>
    exitTs !== null ? Math.min(maxTs + SCHED_AFTER_SLACK_MS, exitTs) : maxTs + SCHED_AFTER_SLACK_MS;

  interface SeriesEntry {
    ts: number;
    id: number;
    pinned: boolean;
    row: Record<string, unknown>;
  }
  const upsertSeries = (
    map: Map<string, SeriesEntry>,
    key: string,
    row: Record<string, unknown>,
    pinned: boolean,
  ): void => {
    const id = rowNum(row.id) ?? 0;
    const ts = rowNum(row.ts) ?? 0;
    const existing = map.get(key);
    if (existing === undefined) {
      map.set(key, { ts, id, pinned, row });
    } else {
      if (id > existing.id) {
        existing.id = id;
        existing.row = row;
      }
      if (pinned) existing.pinned = true;
    }
  };
  const countNonPinned = (map: ReadonlyMap<string, SeriesEntry>): number => {
    let count = 0;
    for (const entry of map.values()) if (!entry.pinned) count++;
    return count;
  };
  const selectCappedSeries = (
    map: ReadonlyMap<string, SeriesEntry>,
    cap: number,
    sqlTruncated: boolean,
  ): { rows: SeriesEntry[]; truncated: boolean } => {
    const allEntries = [...map.values()].sort((a, b) => a.ts - b.ts || a.id - b.id);
    const truncated = sqlTruncated || allEntries.length > cap;
    if (!truncated) return { rows: allEntries, truncated: false };
    const pinnedEntries = allEntries.filter((e) => e.pinned).slice(0, cap);
    const nonPinnedBudget = Math.max(0, cap - pinnedEntries.length);
    const nonPinnedEntries = allEntries.filter((e) => !e.pinned).slice(0, nonPinnedBudget);
    const selected = [...pinnedEntries, ...nonPinnedEntries].sort((a, b) => a.ts - b.ts || a.id - b.id);
    return { rows: selected, truncated: true };
  };

  const allLoads: Array<{ id: number; load: EngineRuntimeLoad }> = [];
  const allSched: EngineRuntimeSched[] = [];
  const rawSchedSeries = new Map<string, SeriesEntry>();
  let schedSeriesSqlTruncated = false;
  const pushLoad = (row: Record<string, unknown>): void => {
    allLoads.push({ id: rowNum(row.id) ?? 0, load: mapRuntimeLoad(row) });
  };
  const pushSchedSeriesRow = (row: Record<string, unknown>, pinned: boolean): void => {
    const key = `${String(row.proc_key)}\u0000${String(row.model)}\u0000${String(rowNum(row.ts) ?? 0)}`;
    upsertSeries(rawSchedSeries, key, row, pinned);
  };

  for (const proc of procs) {
    if (hasTraces) {
      const entry = byProcKey.get(proc.procKey)!;
      if (entry.models.size > 0) {
        const models = [...entry.models.entries()].sort((a, b) => a[0].localeCompare(b[0]));
        for (const [model, span] of models) {
          const prevLoad = loadPrevByModelStmt!.get(proc.procKey, model, span.minStartTs) as
            | Record<string, unknown>
            | undefined;
          if (prevLoad !== undefined) pushLoad(prevLoad);
          const windowLoads = loadInWindowByModelStmt!.all(proc.procKey, model, span.minStartTs, span.maxTs) as Array<
            Record<string, unknown>
          >;
          for (const row of windowLoads) pushLoad(row);
          const latestLoadRow = windowLoads[0] ?? prevLoad;
          const schedMinTs = latestLoadRow !== undefined ? (rowNum(latestLoadRow.ts) ?? 0) : 0;
          const firstLoadTs = prevLoad !== undefined ? (rowNum(prevLoad.ts) ?? 0) : schedMinTs;
          const baseCutoff = schedCutoffOf(span.maxTs, proc.exitTs);
          const nextLoadRow = loadNextByModelStmt!.get(proc.procKey, model, span.maxTs, baseCutoff) as
            | Record<string, unknown>
            | undefined;
          const nextLoadTs = nextLoadRow !== undefined ? rowNum(nextLoadRow.ts) : null;
          const schedMaxTs = nextLoadTs !== null ? Math.min(baseCutoff, nextLoadTs - 1) : baseCutoff;

          // Pin baseline snapshot (last sched <= minStartTs after load) and latest endpoint for exact deltas.
          const baselineSeriesRow = schedByModelStmt!.get(proc.procKey, model, firstLoadTs, span.minStartTs) as
            | Record<string, unknown>
            | undefined;
          if (baselineSeriesRow !== undefined) pushSchedSeriesRow(baselineSeriesRow, true);

          const schedRow = schedByModelStmt!.get(proc.procKey, model, schedMinTs, schedMaxTs) as
            | Record<string, unknown>
            | undefined;
          if (schedRow !== undefined) {
            pushSchedSeriesRow(schedRow, true);
            const mappedEnd = mapRuntimeSched(schedRow);
            const reloadedDuringSession = windowLoads.length > 0 && schedMinTs > span.minStartTs;
            const deltaBaseline =
              reloadedDuringSession || baselineSeriesRow === undefined ? null : mapRuntimeSched(baselineSeriesRow);
            mappedEnd.delta = computeSchedDelta(mappedEnd, deltaBaseline);
            allSched.push(mappedEnd);
          }

          if (!schedSeriesSqlTruncated) {
            const remaining = Math.max(0, RUNTIME_SCHED_ROWS_MAX - countNonPinned(rawSchedSeries));
            const fetchLimit = remaining + 2;
            const windowRows = schedWindowByModelStmt!.all(
              proc.procKey,
              model,
              span.minStartTs,
              schedMaxTs,
              fetchLimit,
            ) as Array<Record<string, unknown>>;
            if (windowRows.length >= fetchLimit) schedSeriesSqlTruncated = true;
            for (const row of windowRows) pushSchedSeriesRow(row, false);
          }
        }
      } else {
        const loadRows = loadBoundedStmt!.all(proc.procKey, entry.minStartTs, entry.maxTs) as Array<
          Record<string, unknown>
        >;
        for (const row of loadRows) pushLoad(row);
        const schedRows = schedBoundedStmt!.all(
          proc.procKey,
          entry.minStartTs,
          schedCutoffOf(entry.maxTs, proc.exitTs),
        ) as Array<Record<string, unknown>>;
        for (const row of schedRows) {
          allSched.push(mapRuntimeSched(row));
          pushSchedSeriesRow(row, true);
        }
      }
    } else {
      const loadRows = loadUnboundedStmt!.all(proc.procKey) as Array<Record<string, unknown>>;
      for (const row of loadRows) pushLoad(row);
      const schedRows = schedUnboundedStmt!.all(proc.procKey) as Array<Record<string, unknown>>;
      for (const row of schedRows) allSched.push(mapRuntimeSched(row));
    }
  }

  // Session-windowed runtime_samples and runtime_gov (only when traces attributed processes).
  const samples: Array<Record<string, unknown>> = [];
  const governorRows: Array<Record<string, unknown>> = [];

  if (hasTraces) {
    const orderedProcs = [...procs].sort((a, b) => {
      const sa = byProcKey.get(a.procKey)!.minStartTs;
      const sb = byProcKey.get(b.procKey)!.minStartTs;
      return sa - sb || a.procKey.localeCompare(b.procKey);
    });
    const sampleWindow = runtimeSamplesWindow(sqlite, orderedProcs, byProcKey);
    samples.push(...sampleWindow.samples);
    if (sampleWindow.capped) {
      omissions?.push({
        path: 'metrics/runtime_samples.jsonl',
        reason: 'row_limit',
        limit: RUNTIME_SAMPLES_MAX,
        groups: ['metrics'],
      });
    }

    const govBaselineStmt = sqlite.prepare(
      `SELECT * FROM runtime_gov WHERE proc_key = ? AND ts <= ? ORDER BY ts DESC, id DESC LIMIT 1`,
    );
    const govLatestStmt = sqlite.prepare(
      `SELECT * FROM runtime_gov WHERE proc_key = ? AND ts >= ? AND ts <= ? ORDER BY ts DESC, id DESC LIMIT 1`,
    );
    const govWindowStmt = sqlite.prepare(
      `SELECT * FROM runtime_gov WHERE proc_key = ? AND ts >= ? AND ts <= ? ORDER BY ts ASC, id ASC LIMIT ?`,
    );
    const rawGov = new Map<string, SeriesEntry>();
    let govSqlTruncated = false;
    const pushGovRow = (row: Record<string, unknown>, pinned: boolean): void => {
      const key = `${String(row.proc_key)}\u0000${String(rowNum(row.ts) ?? 0)}`;
      upsertSeries(rawGov, key, row, pinned);
    };
    for (const proc of orderedProcs) {
      const entry = byProcKey.get(proc.procKey)!;
      const fromTs = entry.minStartTs - SERIES_WINDOW_PAD_MS;
      const toTs =
        proc.exitTs !== null
          ? Math.min(entry.maxTs + SERIES_WINDOW_PAD_MS, proc.exitTs)
          : entry.maxTs + SERIES_WINDOW_PAD_MS;
      const baseRow = govBaselineStmt.get(proc.procKey, entry.minStartTs) as Record<string, unknown> | undefined;
      if (baseRow !== undefined) pushGovRow(baseRow, true);
      const latestRow = govLatestStmt.get(proc.procKey, fromTs, toTs) as Record<string, unknown> | undefined;
      if (latestRow !== undefined) pushGovRow(latestRow, true);
      if (!govSqlTruncated) {
        const remaining = Math.max(0, RUNTIME_GOV_ROWS_MAX - countNonPinned(rawGov));
        const fetchLimit = remaining + 3;
        const windowRows = govWindowStmt.all(proc.procKey, fromTs, toTs, fetchLimit) as Array<Record<string, unknown>>;
        if (windowRows.length >= fetchLimit) govSqlTruncated = true;
        for (const row of windowRows) pushGovRow(row, false);
      }
    }
    const cappedGov = selectCappedSeries(rawGov, RUNTIME_GOV_ROWS_MAX, govSqlTruncated);
    if (cappedGov.truncated) {
      omissions?.push({
        path: 'metrics/runtime_governor.jsonl',
        reason: 'row_limit',
        limit: RUNTIME_GOV_ROWS_MAX,
        groups: ['metrics'],
      });
    }
    for (const item of cappedGov.rows) {
      governorRows.push(mapGovJsonlRow(item.row));
    }
  }

  const cappedSched = selectCappedSeries(rawSchedSeries, RUNTIME_SCHED_ROWS_MAX, schedSeriesSqlTruncated);
  if (cappedSched.truncated) {
    omissions?.push({
      path: 'metrics/runtime_sched.jsonl',
      reason: 'row_limit',
      limit: RUNTIME_SCHED_ROWS_MAX,
      groups: ['metrics'],
    });
  }
  const schedRows = cappedSched.rows.map((item) => mapSchedJsonlRow(item.row));

  const loads = allLoads
    .sort(
      (a, b) =>
        b.load.ts - a.load.ts ||
        b.id - a.id ||
        b.load.procKey.localeCompare(a.load.procKey) ||
        b.load.model.localeCompare(a.load.model),
    )
    .slice(0, RUNTIME_LOADS_MAX)
    .reverse()
    .map((item) => item.load);
  const sched = allSched
    .sort((a, b) => b.ts - a.ts || a.procKey.localeCompare(b.procKey) || a.model.localeCompare(b.model))
    .slice(0, RUNTIME_SCHED_MAX);

  return { runtime: { procs, loads, sched }, samples, schedRows, governorRows };
}

/**
 * Historical engine runtime records (`runtime_procs`, `runtime_loads`, and latest `runtime_sched` per `(proc_key, model)`),
 * scoped per process instance (`proc_key`) and per model to the time span of the session's + subagents' traces, with a
 * bounded recent fallback when the session has no traces. Omits `port` and `source_file`.
 */
export function engineRuntime(
  dash: DashboardDb,
  sessionIds: readonly string[],
  rewindCuts?: ReadonlyMap<string, RewindCut>,
): EngineRuntimeFacts {
  return collectEngineRuntime(dash, sessionIds, rewindCuts).runtime;
}

const ERROR_COLUMNS = `trace_id, client_session, ts, model_key, error_kind, error_code, fail_phase, endpoint, dispatch,
  duration_ms, finish_reason, prompt_tokens, prefill_done_tokens, mem_active_bytes, mem_peak_bytes,
  concurrency, ctx_window, queue_ms, load_wait_ms, wait_ms, slot_ms, prepare_ms`;

function roundMsOrNull(value: unknown): number | null {
  const n = rowNum(value);
  return n === null ? null : Math.round(n * 10) / 10;
}

function mapEngineError(row: Record<string, unknown>, inSession: boolean): Record<string, unknown> {
  const ts = rowNum(row.ts);
  const durationMs = rowNum(row.duration_ms);
  return {
    at: ts !== null ? new Date(ts).toISOString() : null,
    model: rowStr(row.model_key),
    kind: rowStr(row.error_kind),
    errorCode: rowStr(row.error_code),
    phase: rowStr(row.fail_phase),
    endpoint: rowStr(row.endpoint),
    dispatch: rowStr(row.dispatch),
    durationMs: durationMs !== null ? Math.round(durationMs) : null,
    finishReason: rowStr(row.finish_reason),
    promptTokens: rowNum(row.prompt_tokens),
    prefillDoneTokens: rowNum(row.prefill_done_tokens),
    memActiveBytes: rowNum(row.mem_active_bytes),
    memPeakBytes: rowNum(row.mem_peak_bytes),
    concurrency: rowNum(row.concurrency),
    ctxWindow: rowNum(row.ctx_window),
    queueMs: roundMsOrNull(row.queue_ms),
    loadWaitMs: roundMsOrNull(row.load_wait_ms),
    waitMs: roundMsOrNull(row.wait_ms),
    slotMs: roundMsOrNull(row.slot_ms),
    prepareMs: roundMsOrNull(row.prepare_ms),
    inSession,
  };
}

/** Failed engine requests: session-scoped first (up to 20), then global recent errors (up to 10 total/remaining). */
function engineErrors(
  db: DashboardDb,
  sessionIds: readonly string[],
  rewindCuts?: ReadonlyMap<string, RewindCut>,
  excludeSessionIds?: ReadonlySet<string>,
): Array<Record<string, unknown>> {
  const seen = new Set<string>();
  const sessionRaw: Array<{ ts: number; row: Record<string, unknown> }> = [];
  const sessStmt = db.sqlite.prepare(
    `SELECT ${ERROR_COLUMNS} FROM traces WHERE outcome = 'error' AND client_session = ? ORDER BY ts DESC, id DESC LIMIT ${String(ENGINE_SESSION_ERRORS_MAX)}`,
  );
  for (const id of sessionIds) {
    const cut = rewindCuts?.get(id) ?? null;
    for (const row of sessStmt.all(id) as Array<Record<string, unknown>>) {
      const ts = rowNum(row.ts);
      const durationMs = rowNum(row.duration_ms);
      if (ts !== null && isRewoundTrace(ts, durationMs, cut)) continue;
      const traceId = rowStr(row.trace_id);
      if (traceId !== null) seen.add(traceId);
      sessionRaw.push({ ts: ts ?? 0, row });
    }
  }
  sessionRaw.sort((a, b) => b.ts - a.ts);
  const sessionOut = sessionRaw.slice(0, ENGINE_SESSION_ERRORS_MAX).map((e) => mapEngineError(e.row, true));

  const remaining = Math.max(0, ENGINE_GLOBAL_ERRORS_MAX - sessionOut.length);
  if (remaining === 0) return sessionOut;

  const globalRows = db.sqlite
    .prepare(
      `SELECT ${ERROR_COLUMNS} FROM traces WHERE outcome = 'error' ORDER BY ts DESC, id DESC LIMIT ${String(ENGINE_GLOBAL_ERRORS_MAX + ENGINE_SESSION_ERRORS_MAX)}`,
    )
    .all() as Array<Record<string, unknown>>;
  const sessionSet = new Set(sessionIds);
  const globalOut: Array<Record<string, unknown>> = [];
  for (const row of globalRows) {
    if (globalOut.length >= remaining) break;
    const traceId = rowStr(row.trace_id);
    if (traceId !== null && seen.has(traceId)) continue;
    const cs = rowStr(row.client_session);
    if (cs !== null && excludeSessionIds?.has(cs)) continue;
    if (cs !== null && sessionSet.has(cs)) {
      const ts = rowNum(row.ts);
      const durationMs = rowNum(row.duration_ms);
      if (ts !== null && isRewoundTrace(ts, durationMs, rewindCuts?.get(cs) ?? null)) continue;
    }
    globalOut.push(mapEngineError(row, false));
  }
  return [...sessionOut, ...globalOut];
}

function readPerfMetricsEnabled(composerDir: string | undefined, sessionId: string): boolean {
  if (composerDir === undefined) return false;
  const path = join(composerDir, `${sessionId}.json`);
  try {
    const st = lstatSync(path);
    if (!st.isFile() || st.size > COMPOSER_READ_MAX) return false;
    const parsed = JSON.parse(readFileSync(path, 'utf8')) as unknown;
    return isObject(parsed) && parsed.perfMetrics === true;
  } catch {
    return false;
  }
}

function resolveHardware(host: ExportHostInput, runtime: EngineRuntimeFacts): SetupHardware {
  const s = host.setup;
  const liveProc =
    host.engine?.processes.find(
      (p) => p.backend !== undefined || p.gpuName !== undefined || p.mlxVersion !== undefined,
    ) ??
    host.engine?.processes[0] ??
    null;
  const rtProc =
    runtime.procs.find((p) => p.backend !== null || p.gpuName !== null || p.mlxVersion !== null) ??
    runtime.procs[0] ??
    null;
  const hostGpu = s.gpu ?? null;

  const backend = liveProc?.backend ?? rtProc?.backend ?? hostGpu?.backend ?? null;
  const name = liveProc?.gpuName ?? rtProc?.gpuName ?? null;
  const coreCount = liveProc?.gpuCoreCount ?? rtProc?.gpuCoreCount ?? null;
  const appleGpuGen = liveProc?.appleGpuGen ?? rtProc?.appleGpuGen ?? null;
  const metalNax = liveProc?.metalNax ?? rtProc?.metalNax ?? null;
  const smMajor = liveProc?.cudaSmMajor ?? rtProc?.cudaSmMajor ?? null;
  const smMinor = liveProc?.cudaSmMinor ?? rtProc?.cudaSmMinor ?? null;
  const cudaSm = smMajor !== null && smMinor !== null ? `${smMajor}.${smMinor}` : null;
  const isUnifiedMemory = liveProc?.isUnifiedMemory ?? rtProc?.isUnifiedMemory ?? hostGpu?.isUnifiedMemory ?? null;
  const memoryBytes = s.memoryBytes ?? rtProc?.totalMemBytes ?? null;
  const totalMemoryBytes = hostGpu?.totalMemoryBytes ?? (isUnifiedMemory === true ? memoryBytes : null);
  const freeMemoryBytes = liveProc?.mem.freeVramBytes ?? null;
  const mlxVersion = liveProc?.mlxVersion ?? rtProc?.mlxVersion ?? null;

  const hasGpu =
    backend !== null ||
    name !== null ||
    coreCount !== null ||
    appleGpuGen !== null ||
    metalNax !== null ||
    cudaSm !== null ||
    totalMemoryBytes !== null ||
    freeMemoryBytes !== null ||
    isUnifiedMemory !== null ||
    mlxVersion !== null;

  return {
    platform: s.platform,
    release: s.release,
    arch: s.arch,
    chip: s.chip ?? rtProc?.chip ?? null,
    memoryBytes,
    diskFreeBytes: s.diskFreeBytes ?? null,
    gpu: hasGpu
      ? {
          backend,
          name,
          coreCount,
          appleGpuGen,
          metalNax,
          cudaSm,
          totalMemoryBytes,
          freeMemoryBytes,
          isUnifiedMemory,
          mlxVersion,
        }
      : null,
  };
}

function setupFile(
  host: ExportHostInput,
  hardware: SetupHardware,
  origin: string,
  model: string | null,
  perfMetrics: { enabled: boolean; tracedPerfTurns: number },
  errors: Array<Record<string, unknown>>,
  runtime: EngineRuntimeFacts,
): SnapFile {
  const s = host.setup;
  const known = model === null ? undefined : s.models.find((m) => m.id === model);
  const hasRuntimeHistory = runtime.procs.length > 0 || runtime.loads.length > 0 || runtime.sched.length > 0;
  const engine =
    host.engine !== null
      ? { ...host.engine, recentErrors: errors, runtime }
      : errors.length > 0 || hasRuntimeHistory
        ? { status: 'offline', supervisor: null, processes: [], recentErrors: errors, runtime }
        : null;
  const setup = {
    portato: s.portato,
    os: { platform: s.platform, release: s.release, arch: s.arch },
    chip: s.chip,
    memoryBytes: s.memoryBytes,
    hardware,
    agent: s.agent,
    ...(s.browser === undefined ? {} : { browser: s.browser }),
    session: { mode: origin, model, perfMetrics },
    model:
      known === undefined
        ? null
        : {
            id: known.id,
            format: known.format,
            variant: known.variant,
            family: known.family,
            contextWindow: known.contextTokens,
          },
    engine,
  };
  return {
    path: 'setup.json',
    groups: ['setup'],
    format: 'json',
    raw: JSON.stringify(setup),
    label: 'setup.json',
    messages: false,
  };
}

export interface SnapshotSources {
  agentSessions: AgentSessionsReader;
  chatSessions: AgentSessionsReader;
  dash: DashboardDb;
  /** The Work conversations of the user's agent home. */
  workIds: ReadonlySet<string>;
  /** Per-session prompt size files (`~/.mlx-node/metrics/context`). */
  contextSizesDir?: string;
  /** Per-session composer records (`~/.mlx-node/chat/composer`). */
  composerDir?: string;
  now?: () => number;
}

function addModelName(set: Set<string>, value: unknown): void {
  if (typeof value === 'string' && value.length > 0 && value !== 'unknown') set.add(value);
}

function filterEngineForRootOnly(engine: EngineFacts | null, childOnlyModels: ReadonlySet<string>): EngineFacts | null {
  if (engine === null || childOnlyModels.size === 0) return engine;
  return {
    ...engine,
    processes: engine.processes.map((proc) => {
      const { lastLoad, loading, unhealthyModels, ...rest } = proc;
      const filteredModels = proc.models.filter((m) => !childOnlyModels.has(m.name));
      const filteredLoading = loading === undefined ? undefined : loading.filter((l) => !childOnlyModels.has(l.model));
      const filteredUnhealthy =
        unhealthyModels === undefined ? undefined : unhealthyModels.filter((u) => !childOnlyModels.has(u.name));
      const keptLastLoad = lastLoad !== undefined && !childOnlyModels.has(lastLoad.label) ? lastLoad : undefined;
      return {
        ...rest,
        models: filteredModels,
        ...(filteredLoading !== undefined ? { loading: filteredLoading } : {}),
        ...(filteredUnhealthy !== undefined && filteredUnhealthy.length > 0
          ? { unhealthyModels: filteredUnhealthy }
          : {}),
        ...(keptLastLoad !== undefined ? { lastLoad: keptLastLoad } : {}),
      };
    }),
  };
}

/** The session's snapshot, or null when neither agent home holds it. */
export function takeSnapshot(sources: SnapshotSources, sessionId: string, host: ExportHostInput): Snapshot | null {
  let pick: SessionPick | null = null;
  let origin = 'agent';
  for (const reader of [sources.agentSessions, sources.chatSessions]) {
    const index = reader.scan();
    const ref: SessionRef | undefined = index.sessions.get(sessionId);
    if (ref !== undefined) {
      pick = { reader, index, ref };
      origin =
        reader === sources.chatSessions
          ? 'chat'
          : sources.workIds.has(sessionId)
            ? 'work'
            : ref.isDelegate
              ? 'delegate'
              : 'agent';
      break;
    }
  }
  if (pick === null) return null;
  const collected = collectSession(pick, sources.dash, undefined, undefined, {
    contextSizesDir: sources.contextSizesDir,
  });
  const baseOmissions: ScopedOmission[] = [...collected.omissions];
  const omissions: ScopedOmission[] = [...baseOmissions];
  const rewoundChildIds = new Set(collected.rewoundChildIds);
  const runtimeBundle = collectEngineRuntime(sources.dash, collected.sessionIds, collected.rewindCuts, omissions);
  if (rewoundChildIds.size > 0) {
    for (let i = 0; i < runtimeBundle.governorRows.length; i++) {
      const row = runtimeBundle.governorRows[i]!;
      if ('decisions' in row) {
        const next = { ...row };
        delete next.decisions;
        runtimeBundle.governorRows[i] = next;
      }
    }
  }
  const errors = engineErrors(
    sources.dash,
    collected.sessionIds,
    collected.rewindCuts,
    rewoundChildIds.size > 0 ? rewoundChildIds : undefined,
  );
  const hardware = resolveHardware(host, runtimeBundle.runtime);
  const perfMetricsEnabled = readPerfMetricsEnabled(sources.composerDir, sessionId);
  const tracedPerfTurns = collected.traceRecords.filter((t) => t.row.perf_metrics === 1).length;
  const known = collected.model === null ? null : (host.setup.models.find((m) => m.id === collected.model) ?? null);
  const knownModel =
    known === null
      ? null
      : {
          id: known.id,
          format: known.format,
          variant: known.variant,
          family: known.family,
          contextWindow: known.contextTokens,
        };
  const perfSummary = buildPerfSummary({
    sessionId,
    mode: origin,
    model: collected.model,
    knownModel,
    hardware,
    engine: host.engine,
    runtime: runtimeBundle.runtime,
    samples: runtimeBundle.samples,
    governorRows: runtimeBundle.governorRows,
    traceRecords: collected.traceRecords,
    turnSummaries: collected.turnSummaries,
    subagentCount: collected.subagents,
    perfMetricsEnabled,
    ...(collected.contextUsed !== undefined ? { contextUsed: collected.contextUsed } : {}),
    ...(collected.endUsed !== undefined ? { endUsed: collected.endUsed } : {}),
    ...(collected.transcriptError !== undefined ? { transcriptError: collected.transcriptError } : {}),
  });

  let perfSummaryRootOnlyJson: string | null = null;
  let rootOnlyFiles: Map<string, string | null> | undefined;
  let rootOnlyOmissions: ScopedOmission[] | undefined;

  if (collected.subagents > 0) {
    const childSessionIds = new Set([...collected.sessionIds.filter((id) => id !== sessionId), ...rewoundChildIds]);
    const rootRuntimeOmissions: ScopedOmission[] = [];
    const rootRuntimeBundle = collectEngineRuntime(
      sources.dash,
      [sessionId],
      collected.rewindCuts,
      rootRuntimeOmissions,
    );
    const rootErrors = engineErrors(sources.dash, [sessionId], collected.rewindCuts, childSessionIds);
    const rootTraceRecords = collected.traceRecords.filter((t) => !t.isSubagent);
    const childTraceRecords = collected.traceRecords.filter((t) => t.isSubagent);
    const rootTurnSummaries = collected.turnSummaries.filter((t) => !t.isSubagent);
    const childTurnSummaries = collected.turnSummaries.filter((t) => t.isSubagent);

    const rootModels = new Set<string>();
    addModelName(rootModels, collected.model);
    for (const { row } of rootTraceRecords) {
      addModelName(rootModels, row.model_id);
      addModelName(rootModels, row.model);
      addModelName(rootModels, row.model_key);
    }
    for (const summary of rootTurnSummaries) {
      for (const t of summary.turns) addModelName(rootModels, t.model);
    }

    const childOnlyModels = new Set<string>();
    const addChildModel = (value: unknown): void => {
      if (typeof value === 'string' && value.length > 0 && value !== 'unknown' && !rootModels.has(value)) {
        childOnlyModels.add(value);
      }
    };
    for (const { row } of childTraceRecords) {
      addChildModel(row.model_id);
      addChildModel(row.model);
      addChildModel(row.model_key);
    }
    for (const summary of childTurnSummaries) {
      for (const t of summary.turns) addChildModel(t.model);
    }
    for (const file of collected.files) {
      if (!file.groups.includes('subagents')) continue;
      if (!file.path.endsWith('/summary.json') && !file.path.endsWith('/meta.json')) continue;
      const parsed = parseLine(file.raw);
      if (!isObject(parsed)) continue;
      addChildModel(parsed.current_model_id);
      addChildModel(parsed.model);
      addChildModel(parsed.model_id);
    }

    const rootEngine = filterEngineForRootOnly(host.engine, childOnlyModels);
    const rootHost: ExportHostInput = rootEngine === host.engine ? host : { ...host, engine: rootEngine };
    const rootRuntime: EngineRuntimeFacts =
      childOnlyModels.size === 0
        ? rootRuntimeBundle.runtime
        : {
            procs: rootRuntimeBundle.runtime.procs,
            loads: rootRuntimeBundle.runtime.loads.filter((l) => !childOnlyModels.has(l.model)),
            sched: rootRuntimeBundle.runtime.sched.filter((s) => !childOnlyModels.has(s.model)),
          };
    const rootSchedRows =
      childOnlyModels.size === 0
        ? rootRuntimeBundle.schedRows
        : rootRuntimeBundle.schedRows.filter((r) => {
            const m = rowStr(r.model);
            return m === null || !childOnlyModels.has(m);
          });

    // In root-only exports when excluded subagents exist, omit unattributed process-wide
    // `decisions` from all governor rows: a child turn may still be in flight (no settled trace
    // yet) while sharing the same engine, so ownership of free-form decision text cannot be
    // guaranteed.
    const rootGovernorRows = rootRuntimeBundle.governorRows.map((row) => {
      const dropDecisions = 'decisions' in row;
      const filterScheduler = Array.isArray(row.scheduler) && childOnlyModels.size > 0;
      if (!dropDecisions && !filterScheduler) return row;
      const next: Record<string, unknown> = { ...row };
      if (dropDecisions) delete next.decisions;
      if (filterScheduler) {
        const filtered = (row.scheduler as unknown[]).filter((item) => {
          if (!isObject(item)) return true;
          const m = rowStr(item.model);
          return m === null || !childOnlyModels.has(m);
        });
        if (filtered.length > 0) next.scheduler = filtered;
        else delete next.scheduler;
      }
      return next;
    });

    const rootHardware = resolveHardware(rootHost, rootRuntime);
    const rootTracedPerfTurns = rootTraceRecords.filter((t) => t.row.perf_metrics === 1).length;
    const rootPerfSummary = buildPerfSummary({
      sessionId,
      mode: origin,
      model: collected.model,
      knownModel,
      hardware: rootHardware,
      engine: rootEngine,
      runtime: rootRuntime,
      samples: rootRuntimeBundle.samples,
      governorRows: rootGovernorRows,
      traceRecords: rootTraceRecords,
      turnSummaries: rootTurnSummaries,
      subagentCount: 0,
      perfMetricsEnabled,
      ...(collected.contextUsed !== undefined ? { contextUsed: collected.contextUsed } : {}),
      ...(collected.endUsed !== undefined ? { endUsed: collected.endUsed } : {}),
      ...(collected.transcriptError !== undefined ? { transcriptError: collected.transcriptError } : {}),
    });
    perfSummaryRootOnlyJson = `${JSON.stringify(rootPerfSummary, null, 2)}\n`;
    rootOnlyFiles = new Map<string, string | null>([
      [
        'setup.json',
        setupFile(
          rootHost,
          rootHardware,
          origin,
          collected.model,
          { enabled: perfMetricsEnabled, tracedPerfTurns: rootTracedPerfTurns },
          rootErrors,
          rootRuntime,
        ).raw,
      ],
      [
        'metrics/runtime_samples.jsonl',
        rootRuntimeBundle.samples.length > 0
          ? `${rootRuntimeBundle.samples.map((r) => JSON.stringify(r)).join('\n')}\n`
          : null,
      ],
      [
        'metrics/runtime_sched.jsonl',
        rootSchedRows.length > 0 ? `${rootSchedRows.map((r) => JSON.stringify(r)).join('\n')}\n` : null,
      ],
      [
        'metrics/runtime_governor.jsonl',
        rootGovernorRows.length > 0 ? `${rootGovernorRows.map((r) => JSON.stringify(r)).join('\n')}\n` : null,
      ],
    ]);
    rootOnlyOmissions = [...baseOmissions, ...rootRuntimeOmissions];
  }

  const files: SnapFile[] = [
    ...collected.files,
    setupFile(
      host,
      hardware,
      origin,
      collected.model,
      { enabled: perfMetricsEnabled, tracedPerfTurns },
      errors,
      runtimeBundle.runtime,
    ),
    {
      path: 'metrics/perf_summary.json',
      groups: ['metrics'],
      format: 'json',
      raw: `${JSON.stringify(perfSummary, null, 2)}\n`,
      label: 'metrics/perf_summary.json',
      messages: false,
    },
  ];
  if (runtimeBundle.samples.length > 0) {
    files.push({
      path: 'metrics/runtime_samples.jsonl',
      groups: ['metrics'],
      format: 'jsonl',
      raw: `${runtimeBundle.samples.map((r) => JSON.stringify(r)).join('\n')}\n`,
      label: 'metrics/runtime_samples.jsonl',
      messages: false,
    });
  }
  if (runtimeBundle.schedRows.length > 0) {
    files.push({
      path: 'metrics/runtime_sched.jsonl',
      groups: ['metrics'],
      format: 'jsonl',
      raw: `${runtimeBundle.schedRows.map((r) => JSON.stringify(r)).join('\n')}\n`,
      label: 'metrics/runtime_sched.jsonl',
      messages: false,
    });
  }
  if (runtimeBundle.governorRows.length > 0) {
    files.push({
      path: 'metrics/runtime_governor.jsonl',
      groups: ['metrics'],
      format: 'jsonl',
      raw: `${runtimeBundle.governorRows.map((r) => JSON.stringify(r)).join('\n')}\n`,
      label: 'metrics/runtime_governor.jsonl',
      messages: false,
    });
  }
  if (host.nativeErrorLog !== undefined && host.nativeErrorLog !== null && host.nativeErrorLog.text.length > 0) {
    files.push({
      path: 'engine/native_errors.log',
      groups: ['setup'],
      format: 'text',
      raw: host.nativeErrorLog.text,
      label: 'engine/native_errors.log',
      messages: false,
    });
    if (host.nativeErrorLog.truncated) {
      const nativeOmission: ScopedOmission = {
        path: 'engine/native_errors.log',
        reason: 'truncated',
        bytes: host.nativeErrorLog.bytes,
        limit: host.nativeErrorLog.limit,
        groups: ['setup'],
      };
      omissions.push(nativeOmission);
      rootOnlyOmissions?.push(nativeOmission);
    }
  }
  const snapshot: Snapshot = {
    id: randomUUID(),
    sessionId,
    takenAt: (sources.now ?? Date.now)(),
    files,
    subagents: collected.subagents,
    host,
    table: new FindingTable(),
    personal: null,
    knownIds: knownIds(files, sessionId, ruleNames(host.names)),
    model: collected.model,
    omissions,
    perfSummary,
    perfSummaryRootOnlyJson,
    ...(rootOnlyFiles !== undefined ? { rootOnlyFiles } : {}),
    ...(rootOnlyOmissions !== undefined ? { rootOnlyOmissions } : {}),
  };
  return snapshot;
}

const KNOWN_IDS_MAX = 100_000;

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function addId(value: unknown, out: Set<string>): void {
  if (typeof value === 'string' && value.length > 0 && out.size < KNOWN_IDS_MAX) out.add(value);
}

function parseLine(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/** The tool call ids of one record, from the places the agent's own schema puts them; never from a tool's output. */
function recordIds(file: SnapFile, record: unknown, out: Set<string>): void {
  if (!isObject(record)) return;
  if (file.format === 'updates') {
    const params = isObject(record.params) ? record.params : record;
    if (isObject(params.update)) addId(params.update.toolCallId, out);
    return;
  }
  const name = file.path.split('/').at(-1);
  if (name === 'chat_history.jsonl') {
    addId(record.tool_call_id, out);
    if (Array.isArray(record.tool_calls)) for (const call of record.tool_calls) if (isObject(call)) addId(call.id, out);
  } else if (name === 'events.jsonl') {
    addId(record.tool_call_id, out);
  } else if (name === 'traces.jsonl') {
    addId(record.trace_id, out);
  }
}

/**
 * The ids the session itself names, from known places only: its id and its subagents' (their folders), the tool call
 * ids of its records (`toolCallId` of an update, `tool_calls[].id` and `tool_call_id` of the chat history,
 * `tool_call_id` of an event), its command logs' names (one per tool call), its trace ids, and the temp folder. A value
 * also seen where a credential sits (a secret field, an auth header, a login in a link, a known token prefix) is left
 * out: it is never exempt.
 */
export function knownIds(files: readonly SnapFile[], sessionId: string, names: RuleNames): Set<string> {
  const out = new Set<string>([sessionId]);
  // The per-user temp folder (`/var/folders/n9/<id>/T` on macOS): Work's commands name it often.
  for (const part of tmpdir().split(sep)) if (part.length > 0) out.add(part);
  for (const file of files) {
    const parts = file.path.split('/');
    for (let i = 0; i + 1 < parts.length; i++) if (parts[i] === 'subagents') out.add(parts[i + 1]!);
    const name = parts.at(-1) ?? '';
    if (parts.at(-2) === 'terminal' && name.endsWith('.log')) out.add(name.slice(0, -'.log'.length));
    if (file.format === 'text' || file.format === 'json') continue;
    for (const text of file.raw.split('\n')) {
      if (out.size >= KNOWN_IDS_MAX) break;
      if (text.trim() !== '') recordIds(file, parseLine(text), out);
    }
  }
  for (const file of files) {
    for (const span of ruleSpans(file.raw, names, { shapes: true })) {
      if (out.has(span.value) && isCredentialSpan(span)) out.delete(span.value);
    }
  }
  return out;
}

function context(
  snapshot: Snapshot,
  table: FindingTable,
  extras: readonly ExportExtra[],
  redacted: RedactContext['redacted'],
  needles: readonly string[] = snapshot.host.needles,
): RedactContext {
  return {
    needles,
    names: ruleNames(snapshot.host.names),
    extras: extras.map((e) => ({ text: e.text, kind: e.kind })),
    table,
    redacted,
    counts: new Map(),
    known: snapshot.knownIds,
  };
}

/** The privacy-filter layer's state: a checkpoint in the models folder cannot run here either. */
export function personalScan(modelsDir: string): PersonalScan {
  return existsSync(join(modelsDir, 'privacy-filter', 'config.json'))
    ? { status: 'not-available' }
    : { status: 'not-installed' };
}

function bytesOf(text: string): number {
  return Buffer.byteLength(text, 'utf8');
}

/** Lets the worker answer other requests between two files of a long scan or save. */
function turn(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

/**
 * Every file searched once; the findings, the group sizes and the pictures counted. A file counts in every content it
 * needs (a subagent's command log in Subagents and in Command output), as the save picks it only when all are on.
 */
export async function scanSnapshot(
  snapshot: Snapshot,
  personal: PersonalScan,
): Promise<Omit<ExportScanResponse, 'check'>> {
  snapshot.personal = personal;
  const ctx = context(snapshot, snapshot.table, [], null);
  const pictures = new PictureBox(false);
  const sizes = new Map<ExportGroup, ExportGroupInfo>(EXPORT_GROUPS.map((id) => [id, { id, bytes: 0, files: 0 }]));
  for (const file of snapshot.files) {
    const readBrowserShot =
      file.browserShots === undefined ? undefined : (callId: string) => file.browserShots!.get(callId) ?? null;
    processFile(file, { ctx, pictures, ...(readBrowserShot === undefined ? {} : { readBrowserShot }) });
    for (const group of file.groups) {
      const info = sizes.get(group as ExportGroup);
      if (info === undefined) continue;
      info.bytes += bytesOf(file.raw);
      info.files += 1;
    }
    await turn();
  }
  const box = sizes.get('pictures')!;
  box.files = pictures.count();
  box.bytes = pictures.bytes();
  const all = snapshot.table.list();
  const findings: ExportFinding[] = all.slice(0, FINDINGS_SHOWN_MAX).map((f) => ({
    id: f.id,
    kind: f.kind,
    where: f.where,
    preview: f.preview,
    count: f.count,
    groups: [...f.groups].map((g) => g.split('+') as ExportGroup[]),
    locked: f.kind === 'secret',
  }));
  return {
    snapshot: snapshot.id,
    sessionId: snapshot.sessionId,
    groups: [...sizes.values()],
    subagents: snapshot.subagents,
    pictures: pictures.count(),
    findings,
    moreFindings: Math.max(0, all.length - FINDINGS_SHOWN_MAX),
    personal,
    model: snapshot.model,
    keys: { complete: snapshot.host.keysComplete },
  };
}

const CHECK_TEXT_MAX = 4 * 1024 * 1024;

/**
 * The text "Ask the model to check" reads: the session's readable transcripts with every finding of the scan replaced
 * (the app's keys too), so no secret reaches the model; at most 4 MiB of it. `total`: the length of all of them, so the
 * share read is told against the whole. The raw records, the agent files and the command output are never sent.
 */
export async function checkText(snapshot: Snapshot): Promise<{ text: string; total: number }> {
  const ctx = context(snapshot, new FindingTable(), [], () => true);
  const pictures = new PictureBox(false);
  const parts: string[] = [];
  let size = 0;
  let total = 0;
  for (const file of snapshot.files) {
    if (!file.path.endsWith('transcript.md')) continue;
    const body = processFile(file, { ctx, pictures });
    const text = file.path === 'conversation/transcript.md' ? body : `# ${file.label}\n\n${body}`;
    total += text.length + (total > 0 ? 2 : 0);
    if (size < CHECK_TEXT_MAX) {
      parts.push(text);
      size += text.length;
    }
    await turn();
  }
  return { text: parts.join('\n\n').slice(0, CHECK_TEXT_MAX), total };
}

function picked(file: SnapFile, contents: ReadonlySet<ExportGroup>): boolean {
  return file.groups.every((group) => contents.has(group as ExportGroup));
}

/** `portato-debug-<YYYYMMDD-HHMM>-<8 of the id>.zip`, local time. */
export function exportName(sessionId: string, now: number, n = 1): string {
  const d = new Date(now);
  const two = (v: number): string => String(v).padStart(2, '0');
  const stamp = `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}-${two(d.getHours())}${two(d.getMinutes())}`;
  let short = '';
  for (const ch of sessionId) {
    const code = ch.charCodeAt(0);
    if ((code >= 48 && code <= 57) || (code >= 97 && code <= 122) || (code >= 65 && code <= 90)) short += ch;
    if (short.length === 8) break;
  }
  return `portato-debug-${stamp}-${short}${n > 1 ? `-${n}` : ''}.zip`;
}

const PERSONAL_WHY: Record<PersonalScan['status'], string> = {
  'not-installed': 'The privacy filter model is not in the models folder.',
  'not-available':
    'The privacy filter model is in the models folder, but it needs the native addon, which the Control Panel process does not load.',
};

const KIND_WORDS: Record<FindingKind, string> = {
  secret: 'keys and tokens the app holds',
  token: 'token-shaped values',
  secret_field: 'values of secret-named fields',
  email: 'emails',
  url_credentials: 'credentials in urls',
  home: 'home folder (written as ~)',
  user: 'user name (written as <user>)',
  host: 'computer name (written as <host>)',
  path: 'paths outside the home folder',
  name: 'names the model found',
  codename: 'code names the model found',
  hostname: 'host names the model found',
  code: 'code the model found',
  other: 'other text the model found',
};

function formatGb(bytes: number | null): string | null {
  if (bytes === null || bytes <= 0) return null;
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
}

function readme(
  snapshot: Snapshot,
  redactedPerf: PerfSummary | null,
  redactMeta: (text: string) => string,
  files: readonly string[],
  counts: ReadonlyMap<FindingKind, number>,
  kept: number,
  check: ExportCheckRun | null,
  keysComplete: boolean,
  omissions: readonly ExportOmission[],
): string {
  const perf = redactedPerf;
  const fileSet = new Set(files);
  const lines = [
    '# Portato debug export',
    '',
    'Read every file before you share this zip. It holds the conversation you picked, as the app stored it.',
    'The checks below cannot find everything. Only you can tell what is private.',
    '',
    `Session: ${snapshot.sessionId}`,
    `Taken: ${new Date(snapshot.takenAt).toISOString()}`,
    `Portato: ${redactMeta(snapshot.host.setup.portato)}`,
  ];
  if (perf !== null && fileSet.has('metrics/perf_summary.json')) {
    lines.push('', '## Perf snapshot', '');
    const hwParts = [`${perf.device.platform}/${perf.device.arch}`];
    if (perf.device.chip !== null) hwParts.push(perf.device.chip);
    if (perf.device.gpu !== null) {
      const gpuParts = [
        perf.device.gpu.name,
        perf.device.gpu.backend,
        perf.device.gpu.coreCount !== null ? `${perf.device.gpu.coreCount} cores` : null,
        perf.device.gpu.cudaSm !== null ? `sm_${perf.device.gpu.cudaSm}` : null,
      ].filter((p): p is string => p !== null);
      if (gpuParts.length > 0) hwParts.push(`GPU: ${gpuParts.join(' ')}`);
    }
    const ram = formatGb(perf.device.memoryBytes);
    if (ram !== null) hwParts.push(`${ram} RAM`);
    lines.push(`- Hardware: ${hwParts.join(', ')}`);
    lines.push(
      `- Model & session: ${perf.session.model ?? 'unknown'} (${perf.session.mode}), ${perf.session.totalTurns} turn(s), ${perf.session.subagentCount} subagent(s)`,
    );
    lines.push(
      `- /perf-metrics: ${perf.session.perfMetricsEnabled ? 'enabled' : 'off'} (${perf.session.tracedPerfTurns} traced perf turn(s))`,
    );
    const perfParts: string[] = [];
    if (perf.rollup.tokens.cacheHitPct !== null) perfParts.push(`cache hit ${perf.rollup.tokens.cacheHitPct}%`);
    if (perf.rollup.latency.ttftMs !== null) perfParts.push(`median TTFT ${perf.rollup.latency.ttftMs.median} ms`);
    if (perf.rollup.latency.prefillTps !== null) {
      perfParts.push(`median prefill ${perf.rollup.latency.prefillTps.median} tok/s`);
    }
    if (perf.rollup.latency.decodeTps !== null) {
      perfParts.push(`median decode ${perf.rollup.latency.decodeTps.median} tok/s`);
    }
    if (perfParts.length > 0) lines.push(`- Throughput & latency: ${perfParts.join(', ')}`);
    lines.push(
      perf.anomalies.length === 0
        ? '- Flagged anomalies: 0'
        : `- Flagged anomalies: ${perf.anomalies.length} (${perf.anomalies.map((a) => a.kind).join(', ')})`,
    );
  }
  lines.push('', '## Redacted', '');
  const kinds = [...counts.entries()].filter(([, n]) => n > 0);
  if (kinds.length === 0) lines.push('Nothing.');
  for (const [kind, n] of kinds) lines.push(`- ${KIND_WORDS[kind]}: ${n}`);
  lines.push('', `Kept as they are, by your choice: ${kept}.`, '', '## Checks', '');
  lines.push(
    keysComplete
      ? '- Keys and tokens the app holds: always redacted.'
      : '- Keys and tokens the app holds: the app could not read all of them, so some may still be here. Check the files for keys before you share them.',
  );
  lines.push(
    '- Rules (token shapes, secret fields, emails, credentials in urls, home, user and computer names, private paths): run.',
  );
  lines.push(
    `- Personal data scan (people, emails, phones, addresses; never keys or tokens): not run. ${PERSONAL_WHY[snapshot.personal?.status ?? 'not-installed']}`,
  );
  lines.push(
    check === null
      ? '- Model check: not run.'
      : `- Model check: ${redactMeta(check.model)} read ${Math.floor(check.share * 100)}% of the readable transcripts. It did not read the raw records, the agent files or the command output. What it named was redacted unless you kept it.`,
  );
  if (omissions.length > 0) {
    lines.push('', '## Omissions', '');
    for (const o of omissions) {
      const detail =
        o.bytes !== undefined && o.limit !== undefined
          ? `${o.reason} (${o.bytes} bytes, limit ${o.limit})`
          : o.limit !== undefined
            ? `${o.reason} (limit ${o.limit})`
            : o.reason;
      lines.push(`- ${o.path}: ${detail}`);
    }
  }
  const guide: string[] = [];
  if (fileSet.has('metrics/perf_summary.json')) {
    guide.push(
      '- `metrics/perf_summary.json`: pre-computed hardware, session rollup, per-turn waterfall, and anomalies.',
    );
  }
  if (fileSet.has('setup.json')) {
    guide.push(
      '- `setup.json`: machine/GPU hardware fingerprint, engine live snapshot, recent errors, and runtime history.',
    );
  }
  if (fileSet.has('metrics/runtime_samples.jsonl')) {
    guide.push(
      '- `metrics/runtime_samples.jsonl`: session-windowed engine memory, swap, VRAM, and throughput samples.',
    );
  }
  if (fileSet.has('metrics/runtime_sched.jsonl')) {
    guide.push('- `metrics/runtime_sched.jsonl`: baseline and in-window scheduler snapshots.');
  }
  if (fileSet.has('metrics/runtime_governor.jsonl')) {
    guide.push('- `metrics/runtime_governor.jsonl`: memory governor snapshots, decode-gap causes, and decisions.');
  }
  if (fileSet.has('engine/native_errors.log')) {
    guide.push('- `engine/native_errors.log`: redacted tail of the native engine error log.');
  }
  if (guide.length > 0) {
    lines.push('', '## Perf & engine files', '', ...guide);
  }
  lines.push('', '## Files', '');
  for (const file of files) lines.push(`- ${file}`);
  lines.push('');
  return lines.join('\n');
}

function isAgentKind(value: string): value is AgentKind {
  return (AGENT_KINDS as readonly string[]).includes(value);
}

/**
 * The zip of a snapshot with the user's choices, written into `dir` under a name that is not taken. The keys read again
 * for the save join the scan's: a key the scan could not read is still taken out.
 */
export async function saveExport(
  snapshot: Snapshot,
  choice: {
    contents: readonly ExportGroup[];
    keep: readonly string[];
    extra: readonly ExportExtra[];
    check: ExportCheckRun | null;
  },
  keys: ExportKeys,
  dir: string,
  now: number,
): Promise<Omit<ExportSaveResponse, 'canReveal'>> {
  const needles = [...new Set([...snapshot.host.needles, ...keys.needles])];
  const keysComplete = keys.complete || snapshot.host.keysComplete;
  const contents = new Set(choice.contents);
  const keepIds = new Set(choice.keep);
  const kept = new Set<string>();
  for (const f of snapshot.table.list()) if (keepIds.has(f.id) && f.kind !== 'secret') kept.add(keyOf(f));
  const extras = choice.extra.filter((e) => isAgentKind(e.kind));
  const table = new FindingTable();
  const ctx = context(snapshot, table, extras, (f) => f.kind === 'secret' || !kept.has(keyOf(f)), needles);
  const pictures = new PictureBox(contents.has('pictures'));
  const rootOnlyMode = !contents.has('subagents') && snapshot.subagents > 0;
  let redactedPerfSummary: PerfSummary | null = null;
  const entries: ZipEntry[] = [];
  for (const file of snapshot.files) {
    if (!picked(file, contents)) continue;
    let effectiveFile = file;
    if (rootOnlyMode) {
      if (file.path === 'metrics/perf_summary.json' && snapshot.perfSummaryRootOnlyJson != null) {
        effectiveFile = { ...file, raw: snapshot.perfSummaryRootOnlyJson };
      } else if (snapshot.rootOnlyFiles?.has(file.path)) {
        const replacement = snapshot.rootOnlyFiles.get(file.path) ?? null;
        if (replacement === null) continue;
        effectiveFile = { ...file, raw: replacement };
      }
    }
    const readBrowserShot =
      effectiveFile.browserShots === undefined
        ? undefined
        : (callId: string) => effectiveFile.browserShots!.get(callId) ?? null;
    const redactedText = processFile(effectiveFile, {
      ctx,
      pictures,
      ...(readBrowserShot === undefined ? {} : { readBrowserShot }),
    });
    if (effectiveFile.path === 'metrics/perf_summary.json') {
      try {
        redactedPerfSummary = JSON.parse(redactedText) as PerfSummary;
      } catch {
        redactedPerfSummary = null;
      }
    }
    entries.push({
      name: effectiveFile.path,
      data: Buffer.from(redactedText, 'utf8'),
    });
    await turn();
  }
  for (const picture of pictures.list()) entries.push({ name: picture.path, data: picture.bytes });
  const redactions: Partial<Record<FindingKind, number>> = {};
  for (const [kind, n] of ctx.counts) redactions[kind] = n;
  const metaCtx: RedactContext = { ...ctx, counts: new Map() };
  const redactMeta = (text: string): string =>
    redactPieces([text], metaCtx, { where: 'README.md', group: 'setup' }, true, false).join('');
  const sourceOmissions =
    rootOnlyMode && snapshot.rootOnlyOmissions !== undefined ? snapshot.rootOnlyOmissions : snapshot.omissions;
  const omissions: ExportOmission[] = sourceOmissions
    .filter((o) => o.groups === undefined || o.groups.every((g) => contents.has(g)))
    .map(({ path, reason, bytes, limit }) => ({
      path: redactMeta(path),
      reason,
      ...(bytes !== undefined ? { bytes } : {}),
      ...(limit !== undefined ? { limit } : {}),
    }));
  const manifest = {
    exportedAt: new Date(now).toISOString(),
    takenAt: new Date(snapshot.takenAt).toISOString(),
    portato: redactMeta(snapshot.host.setup.portato),
    sessionId: snapshot.sessionId,
    contents: EXPORT_GROUPS.filter((g) => contents.has(g)),
    files: entries.map((e) => ({
      path: e.name,
      bytes: e.data.length,
      sha256: createHash('sha256').update(e.data).digest('hex'),
    })),
    redactions,
    omissions,
  };
  const listed = entries.map((e) => e.name);
  const head: ZipEntry[] = [
    {
      name: 'README.md',
      data: Buffer.from(
        readme(
          snapshot,
          redactedPerfSummary,
          redactMeta,
          listed,
          ctx.counts,
          kept.size,
          choice.check,
          keysComplete,
          omissions,
        ),
        'utf8',
      ),
    },
    { name: 'manifest.json', data: Buffer.from(`${JSON.stringify(manifest, null, 2)}\n`, 'utf8') },
  ];
  const zip = writeZip([...head, ...entries], now);
  const saved = saveFile(dir, zip, (n) => exportName(snapshot.sessionId, now, n));
  return { ...saved, bytes: zip.length, redactions, keysComplete };
}

function errCode(err: unknown): string | undefined {
  return (err as NodeJS.ErrnoException).code;
}

function removeQuietly(path: string): void {
  try {
    unlinkSync(path);
  } catch {
    // Already gone.
  }
}

/**
 * Writes `data` whole under the first free name `nameOf(1)`, `nameOf(2)`, …: first into a hidden temp file in the same
 * folder (no `portato-debug-*.zip` name, so nothing lists or reveals it), then linked to the name, which never replaces
 * a file there. A failed write leaves neither file. Where the folder takes no hard links, the name is claimed with an
 * empty file first and the temp file renamed over it. `write` is for tests.
 */
export function saveFile(
  dir: string,
  data: Buffer,
  nameOf: (n: number) => string,
  write: (path: string, data: Buffer) => void = (path, bytes) => writeFileSync(path, bytes, { flag: 'wx' }),
): { path: string; name: string } {
  mkdirSync(dir, { recursive: true });
  const temp = join(dir, `.portato-export-${randomUUID()}.part`);
  try {
    write(temp, data);
    for (let n = 1; n < 1000; n++) {
      const name = nameOf(n);
      const path = join(dir, name);
      try {
        linkSync(temp, path);
        return { path, name };
      } catch (err) {
        if (errCode(err) === 'EEXIST') continue;
        if (errCode(err) !== 'EPERM' && errCode(err) !== 'ENOTSUP' && errCode(err) !== 'EXDEV') throw err;
      }
      try {
        closeSync(openSync(path, 'wx'));
      } catch (err) {
        if (errCode(err) === 'EEXIST') continue;
        throw err;
      }
      try {
        renameSync(temp, path);
      } catch (err) {
        removeQuietly(path);
        throw err;
      }
      return { path, name };
    }
    throw new Error('No free file name.');
  } finally {
    removeQuietly(temp);
  }
}

function keyOf(f: Finding): string {
  return `${f.kind}\u0000${f.value}`;
}
