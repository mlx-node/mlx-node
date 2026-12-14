/**
 * Export for debug on the database worker: the snapshot of a session, its scan, and the zip saved from it.
 */

import { createHash, randomUUID } from 'node:crypto';
import { closeSync, existsSync, linkSync, mkdirSync, openSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, sep } from 'node:path';

import type { AgentSessionsReader, SessionRef } from '../agent-sessions/reader.js';
import type { DashboardDb } from '../db/open.js';
import { collectSession, type SessionPick } from './collect.js';
import {
  AGENT_KINDS,
  isCredentialSpan,
  ruleSpans,
  type AgentKind,
  type FindingKind,
  type RuleNames,
} from './detect.js';
import { FindingTable, type Finding, type RedactContext } from './findings.js';
import { PictureBox, processFile, type SnapFile } from './process.js';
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

/** What only the transport thread knows: the app's secrets, this computer's names, and the setup facts. */
export interface ExportHostInput {
  needles: string[];
  /** False when a key store did not answer in time or failed: `needles` may miss a key. */
  keysComplete: boolean;
  names: ScrubSystem;
  setup: SetupFacts;
  /** The engine's supervisor as the app sees it, free text already scrubbed; null when it does not answer. */
  engine: EngineFacts | null;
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

export interface EngineProcessFacts {
  status: string;
  ageMs: number;
  pid: number;
  startedAt: number;
  host: string;
  version: string;
  formFactor: string | null;
  persistPagedCache: boolean | null;
  coldCapture: { blocks: number; ms: number } | null;
  health: string;
  mem: { active: number; peak: number; cache: number; wiredLimit: number; rss: number };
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
  firstTs: number;
  lastTs: number;
  exitTs: number | null;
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
  turns: number | null;
  occHist: Array<[number, number]> | null;
}

export interface EngineRuntimeFacts {
  procs: EngineRuntimeProc[];
  loads: EngineRuntimeLoad[];
  sched: EngineRuntimeSched[];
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

const ENGINE_ERRORS_SHOWN = 10;
/** Covers `SCHED_IDLE_SETTLE_MS` (500 ms) + `HEARTBEAT_IDLE_MS` (5 s) + probe latency without leaking later sessions. */
const SCHED_AFTER_SLACK_MS = 10_000;
/** 2× `runtime-sampler.ts`'s 60 s idle heartbeat interval: guards PID reuse when an earlier process crashed without an exit record. */
const CRASH_PROC_SLACK_MS = 120_000;
const RUNTIME_PROCS_MAX = 16;
const RUNTIME_FALLBACK_PROCS_MAX = 4;
const RUNTIME_LOADS_MAX = 64;
const RUNTIME_SCHED_MAX = 64;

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

const PROC_COLUMNS =
  'proc_key, pid, started_at, host, version, chip, wired_limit_bytes, total_mem_bytes, first_ts, last_ts, exit_ts';

const LOAD_COLUMNS = `id, proc_key, ts, model, model_type, capability, ms, ok,
  residency, expert_slots, expert_count,
  bank_budget_bytes, live_non_reclaimable_bytes,
  host_wired_bytes, host_compressor_bytes, host_anonymous_bytes, host_purgeable_bytes,
  anonymous_need_bytes, self_mlx_bytes,
  warmup_ms, warmup_steps, warmup_skipped, warmup_reset,
  warmup_pipelines, warmup_compile_ms, warmup_peak_bytes`;

const SCHED_COLUMNS = `proc_key, ts, model,
  block_capacity, allocated_blocks, free_blocks, reclaimable_blocks,
  watermark_blocks, reserved_blocks,
  memory_capacity_bytes, memory_watermark_bytes,
  reserved_block_bytes, reserved_state_bytes,
  global_steps, admitted, completed, max_batch_occupancy,
  fused_greedy_epilogue_steps, admission_deferred_blocks,
  admission_deferred_state, rows_alloc_evicted,
  preemptions, preemptions_recompute, preemptions_ssd,
  ssd_restore_waiting, ssd_restore_bytes, ssd_restore_wait_ms,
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
    firstTs: rowNum(row.first_ts) ?? 0,
    lastTs: rowNum(row.last_ts) ?? 0,
    exitTs: rowNum(row.exit_ts),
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
    turns: rowNum(row.turns),
    occHist: parseOccHist(row.occ_hist),
  };
}

/**
 * Historical engine runtime records (`runtime_procs`, `runtime_loads`, and latest `runtime_sched` per `(proc_key, model)`),
 * scoped per process instance (`proc_key`) and per model to the time span of the session's + subagents' traces, with a
 * bounded recent fallback when the session has no traces. Omits `port` and `source_file`.
 */
export function engineRuntime(dash: DashboardDb, sessionIds: readonly string[]): EngineRuntimeFacts {
  const { sqlite } = dash;
  const traces: SessionTrace[] = [];
  const pids = new Set<number>();
  const nullPidTraces: SessionTrace[] = [];
  let nullMinStartTs = Number.POSITIVE_INFINITY;
  let nullMaxTs = Number.NEGATIVE_INFINITY;

  const traceStmt = sqlite.prepare(`SELECT pid, model_key, ts, duration_ms FROM traces WHERE client_session = ?`);
  for (const id of sessionIds) {
    for (const row of traceStmt.all(id) as Array<Record<string, unknown>>) {
      const ts = rowNum(row.ts);
      if (ts === null) continue;
      const durationMs = rowNum(row.duration_ms);
      const startTs = durationMs !== null && durationMs > 0 ? ts - Math.trunc(durationMs) : ts;
      const pid = rowNum(row.pid);
      const modelKey = rowStr(row.model_key);
      const trace: SessionTrace = { pid, modelKey, startTs, ts };
      traces.push(trace);
      if (pid !== null) {
        pids.add(pid);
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
    if (pids.size > 0) {
      const procByPidStmt = sqlite.prepare(
        `SELECT ${PROC_COLUMNS} FROM runtime_procs WHERE pid = ? ORDER BY started_at DESC, proc_key ASC`,
      );
      const procsByPid = new Map<number, EngineRuntimeProc[]>();
      for (const pid of pids) {
        const rows = procByPidStmt.all(pid) as Array<Record<string, unknown>>;
        if (rows.length > 0) procsByPid.set(pid, rows.map(mapRuntimeProc));
      }
      for (const trace of traces) {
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
  if (procs.length === 0) return { procs: [], loads: [], sched: [] };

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

  const allLoads: Array<{ id: number; load: EngineRuntimeLoad }> = [];
  const allSched: EngineRuntimeSched[] = [];
  const pushLoad = (row: Record<string, unknown>): void => {
    allLoads.push({ id: rowNum(row.id) ?? 0, load: mapRuntimeLoad(row) });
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
          const baseCutoff = schedCutoffOf(span.maxTs, proc.exitTs);
          const nextLoadRow = loadNextByModelStmt!.get(proc.procKey, model, span.maxTs, baseCutoff) as
            | Record<string, unknown>
            | undefined;
          const nextLoadTs = nextLoadRow !== undefined ? rowNum(nextLoadRow.ts) : null;
          const schedMaxTs = nextLoadTs !== null ? Math.min(baseCutoff, nextLoadTs - 1) : baseCutoff;
          const schedRow = schedByModelStmt!.get(proc.procKey, model, schedMinTs, schedMaxTs) as
            | Record<string, unknown>
            | undefined;
          if (schedRow !== undefined) allSched.push(mapRuntimeSched(schedRow));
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
        for (const row of schedRows) allSched.push(mapRuntimeSched(row));
      }
    } else {
      const loadRows = loadUnboundedStmt!.all(proc.procKey) as Array<Record<string, unknown>>;
      for (const row of loadRows) pushLoad(row);
      const schedRows = schedUnboundedStmt!.all(proc.procKey) as Array<Record<string, unknown>>;
      for (const row of schedRows) allSched.push(mapRuntimeSched(row));
    }
  }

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

  return { procs, loads, sched };
}

/** The newest failed engine requests of any session: what failed and where, no text of a request. */
function engineErrors(db: DashboardDb): Array<Record<string, unknown>> {
  const rows = db.sqlite
    .prepare(
      `SELECT ts, model_key, error_kind, fail_phase, endpoint, dispatch, duration_ms FROM traces WHERE outcome = 'error' ORDER BY ts DESC LIMIT ${String(ENGINE_ERRORS_SHOWN)}`,
    )
    .all() as Array<Record<string, unknown>>;
  return rows.map((row) => ({
    at: typeof row.ts === 'number' ? new Date(row.ts).toISOString() : null,
    model: row.model_key ?? null,
    kind: row.error_kind ?? null,
    phase: row.fail_phase ?? null,
    endpoint: row.endpoint ?? null,
    dispatch: row.dispatch ?? null,
    durationMs: typeof row.duration_ms === 'number' ? Math.round(row.duration_ms) : null,
  }));
}

function setupFile(
  host: ExportHostInput,
  origin: string,
  model: string | null,
  errors: Array<Record<string, unknown>>,
  runtime: EngineRuntimeFacts,
): SnapFile {
  const s = host.setup;
  const known = model === null ? undefined : s.models.find((m) => m.id === model);
  const setup = {
    portato: s.portato,
    os: { platform: s.platform, release: s.release, arch: s.arch },
    chip: s.chip,
    memoryBytes: s.memoryBytes,
    agent: s.agent,
    ...(s.browser === undefined ? {} : { browser: s.browser }),
    session: { mode: origin, model },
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
    engine: host.engine === null ? null : { ...host.engine, recentErrors: errors, runtime },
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
  now?: () => number;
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
      origin = reader === sources.chatSessions ? 'chat' : sources.workIds.has(sessionId) ? 'work' : 'agent';
      break;
    }
  }
  if (pick === null) return null;
  const collected = collectSession(pick, sources.dash);
  const files = [
    ...collected.files,
    setupFile(
      host,
      origin,
      collected.model,
      engineErrors(sources.dash),
      engineRuntime(sources.dash, collected.sessionIds),
    ),
  ];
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

function readme(
  snapshot: Snapshot,
  files: readonly string[],
  counts: ReadonlyMap<FindingKind, number>,
  kept: number,
  check: ExportCheckRun | null,
  keysComplete: boolean,
): string {
  const lines = [
    '# Portato debug export',
    '',
    'Read every file before you share this zip. It holds the conversation you picked, as the app stored it.',
    'The checks below cannot find everything. Only you can tell what is private.',
    '',
    `Session: ${snapshot.sessionId}`,
    `Taken: ${new Date(snapshot.takenAt).toISOString()}`,
    `Portato: ${snapshot.host.setup.portato}`,
    '',
    '## Redacted',
    '',
  ];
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
      : `- Model check: ${check.model} read ${Math.floor(check.share * 100)}% of the readable transcripts. It did not read the raw records, the agent files or the command output. What it named was redacted unless you kept it.`,
  );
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
  const entries: ZipEntry[] = [];
  for (const file of snapshot.files) {
    if (!picked(file, contents)) continue;
    const readBrowserShot =
      file.browserShots === undefined ? undefined : (callId: string) => file.browserShots!.get(callId) ?? null;
    entries.push({
      name: file.path,
      data: Buffer.from(
        processFile(file, { ctx, pictures, ...(readBrowserShot === undefined ? {} : { readBrowserShot }) }),
        'utf8',
      ),
    });
    await turn();
  }
  for (const picture of pictures.list()) entries.push({ name: picture.path, data: picture.bytes });
  const redactions: Partial<Record<FindingKind, number>> = {};
  for (const [kind, n] of ctx.counts) redactions[kind] = n;
  const manifest = {
    exportedAt: new Date(now).toISOString(),
    takenAt: new Date(snapshot.takenAt).toISOString(),
    portato: snapshot.host.setup.portato,
    sessionId: snapshot.sessionId,
    contents: EXPORT_GROUPS.filter((g) => contents.has(g)),
    files: entries.map((e) => ({
      path: e.name,
      bytes: e.data.length,
      sha256: createHash('sha256').update(e.data).digest('hex'),
    })),
    redactions,
  };
  const listed = entries.map((e) => e.name);
  const head: ZipEntry[] = [
    {
      name: 'README.md',
      data: Buffer.from(readme(snapshot, listed, ctx.counts, kept.size, choice.check, keysComplete), 'utf8'),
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
