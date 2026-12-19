/**
 * Offline-agent performance digest (`metrics/perf_summary.json`): pre-computes device facts, session rollup,
 * chronological per-turn waterfall, and factual bottleneck anomalies from the collected session snapshot.
 */

import type { CollectedTraceRecord, CollectedTurnSummary } from './collect.js';
import type { EngineFacts, EngineRuntimeFacts, SetupHardware, SetupHardwareGpu } from './export.js';

export interface PercentileStats {
  count: number;
  median: number;
  p95: number;
  max: number;
}

export interface PerfSummaryItlRollup {
  samples: number;
  weightedMeanMs: number | null;
  weightedTurnP50Ms: number | null;
  worstTurnP95Ms: number | null;
  worstTurnP99Ms: number | null;
  maxMs: number | null;
  totalStallsOver500Ms: number;
}

export interface PerfSummaryTurn {
  sessionId: string;
  isSubagent: boolean;
  traceId: string;
  ts: number;
  startTs?: number;
  firstTokenTs?: number;
  call: string | null;
  turn: number | null;
  model: string | null;
  outcome: string;
  finishReason: string | null;
  errorCode?: string;
  promptTokens: number | null;
  cachedTokens: number | null;
  cacheHitPct: number | null;
  prefixMatchSource?: string;
  prefixPromptDiverged?: string;
  prefixDivergeMsgIndex?: number;
  outputTokens: number | null;
  reasoningTokens: number | null;
  toolCalls: number | null;
  wallMs?: number;
  queueMs?: number;
  loadWaitMs?: number;
  resolveMs?: number;
  waitMs?: number;
  slotMs?: number;
  slotReason?: string;
  prepareMs?: number;
  setupMs?: number;
  ttftMs?: number;
  prefillMs?: number;
  prefillTokens?: number;
  prefillTps?: number;
  decodeMs?: number;
  decodeTps?: number;
  itlMs?: Record<string, unknown>;
  ttftPartsMs?: Record<string, number>;
  decodeGapCauses?: Record<string, number>;
  topPhases?: Array<Record<string, number | string>>;
  memActiveBytes?: number;
  memPeakBytes?: number;
  memCacheBytes?: number;
  pipelinesCreated?: number;
  mtpMeanAccepted?: number;
  turnConfig?: Record<string, number | string | boolean>;
}

export type PerfAnomalyKind =
  | 'low_cache_hit'
  | 'high_wait'
  | 'decode_stalls'
  | 'slow_decode'
  | 'low_mtp_acceptance'
  | 'memory_pressure'
  | 'scheduler_contention'
  | 'expert_streaming_pressure'
  | 'pipeline_compile_while_serving'
  | 'tool_dominated_session'
  | 'turn_errors';

export interface PerfAnomaly {
  kind: PerfAnomalyKind;
  severity: 'info' | 'warning' | 'critical';
  summary: string;
  metrics: Record<string, number | string | boolean | null>;
  turns?: string[];
}

export interface PerfSummary {
  version: 1;
  device: {
    platform: string;
    release: string;
    arch: string;
    chip: string | null;
    memoryBytes: number | null;
    diskFreeBytes: number | null;
    gpu: SetupHardwareGpu | null;
    wiredLimitBytes: number | null;
    mlxVersion: string | null;
  };
  session: {
    id: string;
    mode: string;
    model: string | null;
    modelVariant: string | null;
    modelFormat: string | null;
    ctxWindow: number | null;
    kvFormat: string | null;
    paged: boolean | null;
    perfMetricsEnabled: boolean;
    tracedPerfTurns: number;
    totalTurns: number;
    subagentCount: number;
    durationMs: number | null;
    firstTs: number | null;
    lastTs: number | null;
    contextUsed?: number;
    endUsed?: number;
    transcriptError?: string;
  };
  rollup: {
    wallTime: {
      totalWallMs: number | null;
      modelMs: number;
      toolMs: number;
      nonModelMs: number | null;
      queueAndLoadWaitMs: number;
      prefillTotalMs: number;
      decodeTotalMs: number;
    };
    tokens: {
      promptTokens: number;
      cachedTokens: number;
      cacheHitPct: number | null;
      outputTokens: number;
      reasoningTokens: number;
      toolCalls: number;
    };
    latency: {
      ttftMs: PercentileStats | null;
      prefillTps: PercentileStats | null;
      decodeTps: PercentileStats | null;
      itlMs: PerfSummaryItlRollup | null;
    };
    memory: {
      peakActiveBytes: number | null;
      peakMlxBytes: number | null;
      peakRssBytes: number | null;
      peakPhysFootprintBytes: number | null;
      maxSwapUsedBytes: number | null;
      swapDeltaBytes: number | null;
      diskReadBytesDelta: number | null;
      minFreeVramBytes: number | null;
      wiredLimitPct: number | null;
    };
    schedulerAndGovernor: {
      preemptions: number;
      preemptionsRecompute: number;
      preemptionsSsd: number;
      admissionDeferredBlocks: number;
      admissionDeferredState: number;
      rowsAllocEvicted: number;
      ssdRestoreBytes: number;
      ssdRestoreWaitMs: number;
      replans: number;
      resourceSuspensions: number;
      resourceTimeouts: number;
      capacityExhausted: number;
      metalOutOfMemory: number;
      publicationsRefused: number;
      deniedReservations: number;
      pipelinesCreated: number;
      occHistDelta: Array<[number, number]>;
    };
    mtp: {
      totalCycles: number;
      meanAccepted: number | null;
      meanDepth: number | null;
      acceptByPosMean: number[] | null;
    } | null;
    expertResidency: {
      residency: string | null;
      slotHitRate: number | null;
      fillCalls: number;
      fillMs: number;
      fillReadBytes: number;
      routeMissTokens: number;
      routeReplays: number;
    } | null;
  };
  turns: PerfSummaryTurn[];
  anomalies: PerfAnomaly[];
}

export interface PerfSummaryInput {
  sessionId: string;
  mode: string;
  model: string | null;
  knownModel: {
    id: string;
    format: string;
    variant: string;
    family: string | null;
    contextWindow: number | null;
  } | null;
  hardware: SetupHardware;
  engine: EngineFacts | null;
  runtime: EngineRuntimeFacts;
  samples: ReadonlyArray<Record<string, unknown>>;
  governorRows: ReadonlyArray<Record<string, unknown>>;
  traceRecords: readonly CollectedTraceRecord[];
  turnSummaries: readonly CollectedTurnSummary[];
  subagentCount: number;
  perfMetricsEnabled: boolean;
  contextUsed?: number;
  endUsed?: number;
  transcriptError?: string;
}

const NORMAL_FINISH_REASONS = new Set(['stop', 'end_turn', 'tool_calls', 'tool_use', 'length', 'max_tokens']);
const SWAP_PRESSURE_BYTES = 64 * 1024 * 1024;
const TOP_PHASES_MAX = 8;
const CRASH_PROC_SLACK_MS = 120_000;
const GAP_CAUSE_KEYS = ['prefillUnit', 'claimWait', 'ssdRead', 'poolRelease', 'replan', 'other'] as const;

function govTotalDecodeGaps(row: Record<string, unknown>): number | null {
  if (!isRecord(row.decodeGapCauses)) return null;
  let total = 0;
  let found = false;
  for (const key of GAP_CAUSE_KEYS) {
    const entry = row.decodeGapCauses[key];
    if (isRecord(entry)) {
      const gaps = num(entry.gaps);
      if (gaps !== null) {
        total += gaps;
        found = true;
      }
    }
  }
  return found ? total : null;
}

function turnTotalDecodeGaps(decodeGapCauses: Record<string, unknown>): number | null {
  let total = 0;
  let found = false;
  for (const key of GAP_CAUSE_KEYS) {
    const gaps = num(decodeGapCauses[key]);
    if (gaps !== null) {
      total += gaps;
      found = true;
    }
  }
  return found ? total : null;
}

interface SeriesDeltaResult {
  delta: number;
  baseTs: number | null;
  endTs: number | null;
  coversTurnSpan: boolean;
}

function seriesCounterDelta(
  rows: ReadonlyArray<Record<string, unknown>>,
  read: (row: Record<string, unknown>) => number | null,
  procFirstTs: number | null,
  procLastTs: number | null,
): SeriesDeltaResult | null {
  const valid: Array<{ ts: number | null; val: number }> = [];
  for (const r of rows) {
    const val = read(r);
    if (val !== null) valid.push({ ts: num(r.ts), val });
  }
  if (valid.length < 2) return null;
  let baseIdx = 0;
  if (procFirstTs !== null) {
    for (let i = 0; i < valid.length; i++) {
      const ts = valid[i]!.ts;
      if (ts !== null && ts <= procFirstTs) baseIdx = i;
      else break;
    }
  }
  const lastIdx = valid.length - 1;
  if (baseIdx === lastIdx) return null;
  const baseTs = valid[baseIdx]!.ts;
  const endTs = valid[lastIdx]!.ts;
  const coversStart = procFirstTs === null || (baseTs !== null && baseTs <= procFirstTs);
  const coversEnd = procLastTs === null || (endTs !== null && endTs >= procLastTs);
  return {
    delta: Math.max(0, valid[lastIdx]!.val - valid[baseIdx]!.val),
    baseTs,
    endTs,
    coversTurnSpan: coversStart && coversEnd,
  };
}

function pickProcCounterDelta(
  series: SeriesDeltaResult | null,
  turnSamples: readonly TurnDeltaSample[] | undefined,
): number | null {
  const hasTurnEvidence = turnSamples !== undefined && turnSamples.length > 0;
  if (series !== null && (series.coversTurnSpan || !hasTurnEvidence)) {
    return series.delta;
  }
  if (hasTurnEvidence) {
    if (series === null) return aggregateTurnDeltas(turnSamples);
    if (series.baseTs === null || series.endTs === null) {
      return Math.max(series.delta, aggregateTurnDeltas(turnSamples));
    }
    const outside: TurnDeltaSample[] = [];
    const intersecting: TurnDeltaSample[] = [];
    for (const s of turnSamples) {
      if (s.startTs >= series.endTs || s.endTs <= series.baseTs) outside.push(s);
      else intersecting.push(s);
    }
    const coveredPart =
      intersecting.length > 0 ? Math.max(series.delta, aggregateTurnDeltas(intersecting)) : series.delta;
    const outsidePart = outside.length > 0 ? aggregateTurnDeltas(outside) : 0;
    return coveredPart + outsidePart;
  }
  return series !== null ? series.delta : null;
}

interface ProcTurnData {
  firstTs: number | null;
  lastTs: number | null;
  diskReadSamples: TurnDeltaSample[];
  hasDiskReadDelta: boolean;
  pipelinesSamples: TurnDeltaSample[];
  decodeGapSamples: TurnDeltaSample[];
  replansSamples: TurnDeltaSample[];
  suspensionsSamples: TurnDeltaSample[];
  timeoutsSamples: TurnDeltaSample[];
  deniedSamples: TurnDeltaSample[];
  oomSamples: TurnDeltaSample[];
  pubRefusedSamples: TurnDeltaSample[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function num(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function str(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function round(value: number, digits = 2): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0]!;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const weight = idx - lo;
  return sorted[lo]! * (1 - weight) + sorted[hi]! * weight;
}

function statsOf(values: readonly number[]): PercentileStats | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return {
    count: sorted.length,
    median: round(percentile(sorted, 0.5)),
    p95: round(percentile(sorted, 0.95)),
    max: round(sorted[sorted.length - 1]!),
  };
}

function maxOrNull(a: number | null, b: number | null): number | null {
  if (a === null) return b;
  if (b === null) return a;
  return Math.max(a, b);
}

function minOrNull(a: number | null, b: number | null): number | null {
  if (a === null) return b;
  if (b === null) return a;
  return Math.min(a, b);
}

/** Merge overlapping `[start, end]` intervals and sum total wall duration. */
function mergedIntervalMs(intervals: Array<[number, number]>): number {
  if (intervals.length === 0) return 0;
  intervals.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let total = 0;
  let [curStart, curEnd] = intervals[0]!;
  for (let i = 1; i < intervals.length; i++) {
    const [s, e] = intervals[i]!;
    if (s <= curEnd) {
      if (e > curEnd) curEnd = e;
    } else {
      total += curEnd - curStart;
      curStart = s;
      curEnd = e;
    }
  }
  total += curEnd - curStart;
  return total;
}

interface TurnDeltaSample {
  pidKey: string;
  startTs: number;
  endTs: number;
  value: number;
}

/**
 * Aggregates per-turn deltas of a process-wide monotonic counter when authoritative
 * process-wide runtime series are absent. Non-overlapping turns within a PID are summed;
 * overlapping turns within the same PID merge into clusters taking the cluster max so
 * one shared process-wide event observed by concurrent turns is not double-counted.
 */
function aggregateTurnDeltas(samples: readonly TurnDeltaSample[]): number {
  const byPid = new Map<string, Array<{ startTs: number; endTs: number; value: number }>>();
  for (const s of samples) {
    if (s.value <= 0) continue;
    let list = byPid.get(s.pidKey);
    if (list === undefined) {
      list = [];
      byPid.set(s.pidKey, list);
    }
    list.push({ startTs: s.startTs, endTs: s.endTs, value: s.value });
  }
  let total = 0;
  for (const list of byPid.values()) {
    list.sort((a, b) => a.startTs - b.startTs || a.endTs - b.endTs);
    let curEnd = list[0]!.endTs;
    let curMax = list[0]!.value;
    for (let i = 1; i < list.length; i++) {
      const item = list[i]!;
      if (item.startTs <= curEnd) {
        if (item.endTs > curEnd) curEnd = item.endTs;
        if (item.value > curMax) curMax = item.value;
      } else {
        total += curMax;
        curEnd = item.endTs;
        curMax = item.value;
      }
    }
    total += curMax;
  }
  return total;
}

function parseNumberArray(value: unknown): number[] | null {
  if (Array.isArray(value)) {
    const out: number[] = [];
    for (const item of value) {
      if (typeof item !== 'number' || !Number.isFinite(item)) return null;
      out.push(item);
    }
    return out;
  }
  if (typeof value === 'string') {
    try {
      return parseNumberArray(JSON.parse(value));
    } catch {
      return null;
    }
  }
  return null;
}

export function buildPerfSummary(input: PerfSummaryInput): PerfSummary {
  const {
    sessionId,
    mode,
    knownModel,
    hardware,
    engine,
    runtime,
    samples,
    governorRows,
    traceRecords,
    turnSummaries,
    subagentCount,
    perfMetricsEnabled,
  } = input;

  // Sort traces chronologically so waterfall and per-session ordinals are deterministic.
  const sortedTraces = [...traceRecords].sort((a, b) => {
    const ta = num(a.row.ts) ?? 0;
    const tb = num(b.row.ts) ?? 0;
    if (ta !== tb) return ta - tb;
    return (str(a.row.trace_id) ?? '').localeCompare(str(b.row.trace_id) ?? '');
  });

  const liveProc = engine?.processes[0] ?? null;
  const rtProc = runtime.procs[0] ?? null;
  const wiredLimitBytes = liveProc?.mem.wiredLimit ?? rtProc?.wiredLimitBytes ?? null;
  const mlxVersion = hardware.gpu?.mlxVersion ?? liveProc?.mlxVersion ?? rtProc?.mlxVersion ?? null;

  // Session config fields inferred from traces -> live model -> known model.
  let model = input.model;
  let modelVariant: string | null = knownModel?.variant ?? null;
  let modelFormat: string | null = knownModel?.format ?? null;
  let ctxWindow: number | null = knownModel?.contextWindow ?? null;
  let kvFormat: string | null = null;
  let paged: boolean | null = null;
  let tracedPerfTurns = 0;

  for (const { row } of sortedTraces) {
    if (model === null) {
      const m = str(row.model_id) ?? str(row.model) ?? str(row.model_key);
      if (m !== null && m !== 'unknown') model = m;
    }
    if (row.perf_metrics === 1) tracedPerfTurns++;
    const cw = num(row.ctx_window);
    if (cw !== null && cw > 0) ctxWindow = cw;
    if (isRecord(row.turnConfig)) {
      const tc = row.turnConfig;
      if (typeof tc.modelVariant === 'string') modelVariant = tc.modelVariant;
      if (typeof tc.modelFormat === 'string') modelFormat = tc.modelFormat;
      if (typeof tc.kvFormat === 'string') kvFormat = tc.kvFormat;
      if (typeof tc.paged === 'boolean') paged = tc.paged;
    }
  }
  if (liveProc !== null && model !== null) {
    const liveModel = liveProc.models.find((m) => m.name === model);
    if (liveModel !== undefined) {
      if (ctxWindow === null && liveModel.ctxWindow > 0) ctxWindow = liveModel.ctxWindow;
      if (paged === null) paged = liveModel.paged;
    }
  }

  // Time bounds and root turn/tool wall times.
  let firstTs: number | null = null;
  let lastTs: number | null = null;
  const recordTs = (ts: number | null): void => {
    if (ts === null || ts <= 0) return;
    if (firstTs === null || ts < firstTs) firstTs = ts;
    if (lastTs === null || ts > lastTs) lastTs = ts;
  };

  let rootTurnWallSum = 0;
  let hasRootTurnWall = false;
  let rootTurnsCount = 0;
  const toolIntervals: Array<[number, number]> = [];
  let transcriptToolCalls = 0;

  for (const summary of turnSummaries) {
    if (!summary.isSubagent) rootTurnsCount = summary.turns.length;
    for (const t of summary.turns) {
      if (t.ts > 0) {
        recordTs(t.ts);
        if (t.elapsedMs !== null && t.elapsedMs > 0) {
          recordTs(Math.floor(t.ts - t.elapsedMs));
          if (!summary.isSubagent && t.copied !== true) {
            rootTurnWallSum += t.elapsedMs;
            hasRootTurnWall = true;
          }
        }
      }
    }
    for (const entry of summary.transcript) {
      if (entry.ts > 0) recordTs(entry.ts);
      if ('endTs' in entry && typeof entry.endTs === 'number' && entry.endTs > 0) recordTs(entry.endTs);
      if (entry.kind === 'tool') {
        transcriptToolCalls++;
        if (!summary.isSubagent && entry.ts > 0 && entry.endTs !== undefined && entry.endTs >= entry.ts) {
          toolIntervals.push([entry.ts, entry.endTs]);
        }
      }
    }
  }

  // Accumulators across traces.
  let rootModelMs = 0;
  let allModelMs = 0;
  let queueAndLoadWaitMs = 0;
  let prefillTotalMs = 0;
  let decodeTotalMs = 0;
  let promptTokens = 0;
  let cachedTokens = 0;
  let outputTokens = 0;
  let reasoningTokens = 0;
  let traceToolCalls = 0;
  let traceHasToolCalls = false;

  const ttftValues: number[] = [];
  const prefillTpsValues: number[] = [];
  const decodeTpsValues: number[] = [];

  let itlSamples = 0;
  let itlMeanSamples = 0;
  let itlWeightedMean = 0;
  let itlP50Samples = 0;
  let itlWeightedP50 = 0;
  let itlWorstP95: number | null = null;
  let itlWorstP99: number | null = null;
  let itlMax: number | null = null;
  let itlTotalStalls = 0;

  let peakActiveBytes: number | null = null;
  let peakMlxBytes: number | null = null;
  let peakRssBytes: number | null = null;
  let peakPhysFootprintBytes: number | null = null;
  let maxSwapUsedBytes: number | null = null;
  let minFreeVramBytes: number | null = null;

  // Build process attribution map so each turn is matched to its exact process lifetime.
  const knownSeriesProcKeys = new Set<string>();
  for (const p of runtime.procs) if (p.procKey.length > 0) knownSeriesProcKeys.add(p.procKey);
  for (const s of samples) {
    const pk = str(s.proc_key);
    if (pk !== null && pk.length > 0) knownSeriesProcKeys.add(pk);
  }
  for (const g of governorRows) {
    const pk = str(g.proc_key);
    if (pk !== null && pk.length > 0) knownSeriesProcKeys.add(pk);
  }
  for (const sc of runtime.sched) if (sc.procKey.length > 0) knownSeriesProcKeys.add(sc.procKey);

  const procsByPid = new Map<number, EngineRuntimeFacts['procs'][number][]>();
  for (const p of [...runtime.procs].sort((a, b) => b.startedAt - a.startedAt || a.procKey.localeCompare(b.procKey))) {
    let list = procsByPid.get(p.pid);
    if (list === undefined) {
      list = [];
      procsByPid.set(p.pid, list);
    }
    list.push(p);
  }
  const procCoversStart = (c: EngineRuntimeFacts['procs'][number], startTs: number): boolean =>
    c.exitTs !== null ? c.exitTs >= startTs : c.lastTs + CRASH_PROC_SLACK_MS >= startTs;

  const distinctTracePids = new Set<number>();
  for (const { row } of sortedTraces) {
    const p = num(row.pid);
    if (p !== null) distinctTracePids.add(p);
  }

  const resolveTraceProcKey = (row: Record<string, unknown>, turnStartTs: number, ts: number): string => {
    const direct = str(row.proc_key);
    const explicitKey = direct !== null && direct.length > 0 ? direct : null;
    if (explicitKey !== null && knownSeriesProcKeys.has(explicitKey)) return explicitKey;
    const pidNum = num(row.pid);
    if (pidNum !== null) {
      const candidates = procsByPid.get(pidNum);
      if (candidates !== undefined) {
        const match =
          candidates.find((c) => c.startedAt <= turnStartTs && procCoversStart(c, turnStartTs)) ??
          candidates.find((c) => c.startedAt <= ts && procCoversStart(c, turnStartTs));
        if (match !== undefined) return match.procKey;
      }
      if (runtime.procs.length === 0) {
        const suffix = `-${pidNum}`;
        const prefixed = `p${pidNum}`;
        const matchedKeys = [...knownSeriesProcKeys].filter((pk) => pk.endsWith(suffix) || pk === prefixed);
        if (matchedKeys.length === 1) return matchedKeys[0]!;
        if (knownSeriesProcKeys.size === 1 && distinctTracePids.size === 1) {
          const onlyPk = [...knownSeriesProcKeys][0]!;
          const m = /(?:^p|-)(\d+)$/.exec(onlyPk);
          if (m === null || Number(m[1]) === pidNum) return onlyPk;
        }
      }
      return explicitKey ?? `pid:${pidNum}`;
    }
    if (runtime.procs.length > 0) {
      const match =
        runtime.procs.find((c) => c.startedAt <= turnStartTs && procCoversStart(c, turnStartTs)) ??
        runtime.procs.find((c) => c.startedAt <= ts && procCoversStart(c, turnStartTs));
      if (match !== undefined) return match.procKey;
    } else if (knownSeriesProcKeys.size === 1) {
      return [...knownSeriesProcKeys][0]!;
    }
    return explicitKey ?? 'unknown';
  };

  const turnByProc = new Map<string, ProcTurnData>();
  const getProcTurnData = (pk: string): ProcTurnData => {
    let entry = turnByProc.get(pk);
    if (entry === undefined) {
      entry = {
        firstTs: null,
        lastTs: null,
        diskReadSamples: [],
        hasDiskReadDelta: false,
        pipelinesSamples: [],
        decodeGapSamples: [],
        replansSamples: [],
        suspensionsSamples: [],
        timeoutsSamples: [],
        deniedSamples: [],
        oomSamples: [],
        pubRefusedSamples: [],
      };
      turnByProc.set(pk, entry);
    }
    return entry;
  };

  // MTP rollup accumulators.
  let mtpTotalCycles = 0;
  let mtpWeightedAccepted = 0;
  let mtpAcceptedCycles = 0;
  let mtpWeightedDepth = 0;
  let mtpDepthCycles = 0;
  const mtpPosSum: number[] = [];
  const mtpPosWeight: number[] = [];

  // Expert residency accumulators.
  let hasResidency = false;
  let residencyMode: string | null = null;
  let slotHitsTotal = 0;
  let slotMissesTotal = 0;
  let fillCallsTotal = 0;
  let fillMicrosTotal = 0;
  let fillReadBytesTotal = 0;
  let routeMissTokensTotal = 0;
  let routeReplaysTotal = 0;

  // Anomaly tracking per turn.
  const lowCacheHitTurns: string[] = [];
  let minLowCacheHitPct: number | null = null;
  const highWaitTurns: string[] = [];
  let maxWaitMs = 0;
  const decodeStallTurns: string[] = [];
  let maxStallMs = 0;
  const slowDecodeTurns: string[] = [];
  let minSlowDecodeTps: number | null = null;
  const lowMtpTurns: string[] = [];
  let minMtpAccepted: number | null = null;
  const errorTurns: string[] = [];

  const sessionTurnOrdinal = new Map<string, number>();
  const turns: PerfSummaryTurn[] = [];

  for (const { sessionId: sid, isSubagent, row } of sortedTraces) {
    const traceId = str(row.trace_id) ?? '';
    const ts = num(row.ts) ?? 0;
    const durationMs = num(row.duration_ms);
    const rawStartTs = num(row.start_ts);
    const startTsCol = rawStartTs !== null && rawStartTs > 0 && (ts === 0 || rawStartTs <= ts) ? rawStartTs : null;
    const rawFirstTokenTs = num(row.first_token_ts);
    const firstTokenTsCol = rawFirstTokenTs !== null && rawFirstTokenTs > 0 ? rawFirstTokenTs : null;
    const turnStartTs =
      startTsCol !== null ? startTsCol : durationMs !== null && durationMs > 0 ? Math.floor(ts - durationMs) : ts;
    if (ts > 0) {
      recordTs(ts);
      if (turnStartTs > 0 && turnStartTs < ts) recordTs(turnStartTs);
    }
    const call = str(row.client_call);
    const turn = num(row.client_turn);
    const traceModel = str(row.model_id) ?? str(row.model) ?? str(row.model_key);
    const outcome = str(row.outcome) ?? 'ok';
    const finishReason = str(row.finish_reason);
    const errorCode = str(row.error_code);

    const pTok = num(row.prompt_tokens);
    const cTok = num(row.cached_tokens);
    const prefixMatchSource = str(row.prefix_match_source);
    const prefixPromptDiverged = str(row.prefix_prompt_diverged);
    const rawDivergeIdx = num(row.prefix_diverge_msg_index);
    const prefixDivergeMsgIndex =
      prefixPromptDiverged === 'message' &&
      rawDivergeIdx !== null &&
      Number.isSafeInteger(rawDivergeIdx) &&
      rawDivergeIdx >= 0
        ? rawDivergeIdx
        : null;
    const oTok = num(row.output_tokens);
    const rTok = num(row.reasoning_tokens);
    const tcCount = num(row.tool_call_count);

    if (pTok !== null) promptTokens += pTok;
    if (cTok !== null) cachedTokens += cTok;
    if (oTok !== null) outputTokens += oTok;
    if (rTok !== null) reasoningTokens += rTok;
    if (tcCount !== null) {
      traceToolCalls += tcCount;
      traceHasToolCalls = true;
    }

    const cacheHitPct = pTok !== null && pTok > 0 && cTok !== null ? round((cTok / pTok) * 100, 1) : null;

    const queueMs = num(row.queue_ms);
    const loadWaitMs = num(row.load_wait_ms);
    const resolveMs = num(row.resolve_ms);
    const waitMs = num(row.wait_ms);
    const slotMs = num(row.slot_ms);
    const slotReason = str(row.slot_reason);
    const prepareMs = num(row.prepare_ms);
    const setupMs = num(row.setup_ms);
    const ttftMs = num(row.ttft_ms);
    const prefillMs = num(row.prefill_ms);
    const ownPrefillCol = num(row.own_prefill_ms);
    const ownPrefillMs = ownPrefillCol !== null && ownPrefillCol > 0 ? ownPrefillCol : null;
    const prefillRateMs = ownPrefillMs ?? prefillMs;
    const prefillTokens = num(row.prefill_tokens);
    const decodeElapsedMs = num(row.decode_elapsed_ms);
    const decodeTps = num(row.decode_tps);

    if (durationMs !== null && durationMs > 0) {
      allModelMs += durationMs;
      if (!isSubagent) rootModelMs += durationMs;
    }
    const totalWait = (queueMs ?? 0) + (loadWaitMs ?? 0) + (waitMs ?? 0) + (slotMs ?? 0);
    queueAndLoadWaitMs += totalWait;
    if (prefillMs !== null && prefillMs > 0) prefillTotalMs += prefillMs;

    const decodeMs =
      decodeElapsedMs !== null && decodeElapsedMs >= 0
        ? decodeElapsedMs
        : durationMs !== null && ttftMs !== null && durationMs >= ttftMs
          ? durationMs - ttftMs
          : oTok !== null && oTok > 0 && decodeTps !== null && decodeTps > 0
            ? (oTok / decodeTps) * 1000
            : null;
    if (decodeMs !== null && decodeMs > 0) decodeTotalMs += decodeMs;

    if (ttftMs !== null && ttftMs >= 0) ttftValues.push(ttftMs);
    const prefillTps =
      prefillRateMs !== null && prefillRateMs > 0 && prefillTokens !== null && prefillTokens > 0
        ? round((prefillTokens / prefillRateMs) * 1000, 1)
        : null;
    if (prefillTps !== null) prefillTpsValues.push(prefillTps);
    if (decodeTps !== null && decodeTps > 0) decodeTpsValues.push(decodeTps);

    const memActive = num(row.mem_active_bytes);
    const memPeak = num(row.mem_peak_bytes);
    const memCache = num(row.mem_cache_bytes);
    peakActiveBytes = maxOrNull(peakActiveBytes, memActive);
    peakMlxBytes = maxOrNull(peakMlxBytes, memPeak);

    const procKey = resolveTraceProcKey(row, turnStartTs, ts);
    const procTurnData = getProcTurnData(procKey);
    if (turnStartTs > 0 && (procTurnData.firstTs === null || turnStartTs < procTurnData.firstTs)) {
      procTurnData.firstTs = turnStartTs;
    }
    if (ts > 0 && (procTurnData.lastTs === null || ts > procTurnData.lastTs)) {
      procTurnData.lastTs = ts;
    }
    const pushTurnDelta = (target: TurnDeltaSample[], value: number | null): void => {
      if (value !== null && value > 0) target.push({ pidKey: procKey, startTs: turnStartTs, endTs: ts, value });
    };

    const pipelines = num(row.pipelines_created);
    pushTurnDelta(procTurnData.pipelinesSamples, pipelines);

    // MTP
    const mtpCycles = num(row.mtp_cycles);
    const mtpMeanAccepted = num(row.mtp_mean_accepted);
    const mtpMeanDepth = num(row.mtp_mean_depth);
    if (mtpCycles !== null && mtpCycles > 0) {
      mtpTotalCycles += mtpCycles;
      if (mtpMeanAccepted !== null) {
        mtpWeightedAccepted += mtpMeanAccepted * mtpCycles;
        mtpAcceptedCycles += mtpCycles;
      }
      if (mtpMeanDepth !== null) {
        mtpWeightedDepth += mtpMeanDepth * mtpCycles;
        mtpDepthCycles += mtpCycles;
      }
      const pos = parseNumberArray(row.mtp_accept_by_pos);
      if (pos !== null) {
        for (let i = 0; i < pos.length; i++) {
          mtpPosSum[i] = (mtpPosSum[i] ?? 0) + pos[i]! * mtpCycles;
          mtpPosWeight[i] = (mtpPosWeight[i] ?? 0) + mtpCycles;
        }
      }
      if (mtpCycles >= 5 && mtpMeanAccepted !== null && mtpMeanAccepted < 1.5) {
        lowMtpTurns.push(traceId);
        minMtpAccepted = minOrNull(minMtpAccepted, mtpMeanAccepted);
      }
    }

    // Expert residency
    const expRes = str(row.expert_residency);
    if (expRes !== null) {
      hasResidency = true;
      residencyMode = expRes;
    }
    const sh = num(row.slotHits);
    const sm = num(row.slotMisses);
    const fc = num(row.fillCalls);
    const pfc = num(row.prefillFillCalls);
    const fm = num(row.fillMicros);
    const pfm = num(row.prefillFillMicros);
    const frb = num(row.fillReadBytes);
    const pfrb = num(row.prefillFillReadBytes);
    const rmt = num(row.routeMissTokens);
    const rr = num(row.routeReplays);
    const prr = num(row.prefillRouteReplays);
    if (
      sh !== null ||
      sm !== null ||
      fc !== null ||
      pfc !== null ||
      fm !== null ||
      pfm !== null ||
      frb !== null ||
      pfrb !== null ||
      rmt !== null ||
      rr !== null ||
      prr !== null
    ) {
      hasResidency = true;
      slotHitsTotal += sh ?? 0;
      slotMissesTotal += sm ?? 0;
      fillCallsTotal += (fc ?? 0) + (pfc ?? 0);
      fillMicrosTotal += (fm ?? 0) + (pfm ?? 0);
      fillReadBytesTotal += (frb ?? 0) + (pfrb ?? 0);
      routeMissTokensTotal += rmt ?? 0;
      routeReplaysTotal += (rr ?? 0) + (prr ?? 0);
    }

    // Perf detail (always-on cheap diagnostics; `profilePhases` opt-in via `/perf-metrics`)
    const perfDetail = isRecord(row.perfDetail) ? row.perfDetail : null;
    let itlMsObj: Record<string, unknown> | undefined;
    let ttftPartsObj: Record<string, number> | undefined;
    let decodeGapCausesObj: Record<string, number> | undefined;
    let topPhasesArr: Array<Record<string, number | string>> | undefined;

    if (perfDetail !== null) {
      if (isRecord(perfDetail.itlMs)) {
        itlMsObj = perfDetail.itlMs;
        const s = num(itlMsObj.samples);
        const mean = num(itlMsObj.mean);
        const p50 = num(itlMsObj.p50);
        const p95 = num(itlMsObj.p95);
        const p99 = num(itlMsObj.p99);
        const mx = num(itlMsObj.max);
        const stalls = num(itlMsObj.stallsOver500Ms);
        if (s !== null && s > 0) {
          itlSamples += s;
          if (mean !== null) {
            itlWeightedMean += mean * s;
            itlMeanSamples += s;
          }
          if (p50 !== null) {
            itlWeightedP50 += p50 * s;
            itlP50Samples += s;
          }
          itlWorstP95 = maxOrNull(itlWorstP95, p95);
          itlWorstP99 = maxOrNull(itlWorstP99, p99);
          itlMax = maxOrNull(itlMax, mx);
          itlTotalStalls += stalls ?? 0;
        }
        if (stalls !== null && stalls > 0) {
          decodeStallTurns.push(traceId);
          if (mx !== null && mx > maxStallMs) maxStallMs = mx;
        }
      }
      if (isRecord(perfDetail.ttftPartsMs)) {
        ttftPartsObj = perfDetail.ttftPartsMs as Record<string, number>;
      }
      if (isRecord(perfDetail.decodeGapCauses)) {
        decodeGapCausesObj = perfDetail.decodeGapCauses as Record<string, number>;
        pushTurnDelta(procTurnData.decodeGapSamples, turnTotalDecodeGaps(perfDetail.decodeGapCauses));
      }
      if (Array.isArray(perfDetail.profilePhases)) {
        const phases = (perfDetail.profilePhases as Array<Record<string, number | string>>)
          .filter((p) => isRecord(p) && typeof p.totalMs === 'number')
          .sort((a, b) => (b.totalMs as number) - (a.totalMs as number))
          .slice(0, TOP_PHASES_MAX);
        if (phases.length > 0) topPhasesArr = phases;
      }
      if (isRecord(perfDetail.turnMem)) {
        const tm = perfDetail.turnMem;
        peakPhysFootprintBytes = maxOrNull(peakPhysFootprintBytes, num(tm.peakPhysFootprint));
        peakPhysFootprintBytes = maxOrNull(peakPhysFootprintBytes, num(tm.physFootprint));
        maxSwapUsedBytes = maxOrNull(maxSwapUsedBytes, num(tm.swapUsed));
        const drd = num(tm.diskReadBytesDelta);
        if (drd !== null) {
          procTurnData.hasDiskReadDelta = true;
          pushTurnDelta(procTurnData.diskReadSamples, drd);
        }
      }
      if (isRecord(perfDetail.turnGovDelta)) {
        const tg = perfDetail.turnGovDelta;
        pushTurnDelta(procTurnData.replansSamples, num(tg.replans));
        pushTurnDelta(procTurnData.suspensionsSamples, num(tg.resourceSuspensions));
        pushTurnDelta(procTurnData.timeoutsSamples, num(tg.resourceTimeouts));
        pushTurnDelta(procTurnData.deniedSamples, num(tg.deniedReservations));
        pushTurnDelta(procTurnData.oomSamples, num(tg.metalOutOfMemory));
        pushTurnDelta(procTurnData.pubRefusedSamples, num(tg.publicationsRefused));
      }
    }

    // Per-turn anomaly checks
    const ordinal = (sessionTurnOrdinal.get(sid) ?? 0) + 1;
    sessionTurnOrdinal.set(sid, ordinal);
    if (ordinal > 1 && pTok !== null && pTok >= 512 && cacheHitPct !== null && cacheHitPct < 50) {
      lowCacheHitTurns.push(traceId);
      minLowCacheHitPct = minOrNull(minLowCacheHitPct, cacheHitPct);
    }
    if (totalWait >= 500) {
      highWaitTurns.push(traceId);
      if (totalWait > maxWaitMs) maxWaitMs = totalWait;
    }
    if (oTok !== null && oTok >= 32 && decodeTps !== null && decodeTps > 0 && decodeTps < 10) {
      slowDecodeTurns.push(traceId);
      minSlowDecodeTps = minOrNull(minSlowDecodeTps, decodeTps);
    }
    if (outcome !== 'ok' || (finishReason !== null && !NORMAL_FINISH_REASONS.has(finishReason))) {
      errorTurns.push(traceId);
    }

    const turnConfig = isRecord(row.turnConfig)
      ? (row.turnConfig as Record<string, number | string | boolean>)
      : undefined;

    turns.push({
      sessionId: sid,
      isSubagent,
      traceId,
      ts,
      ...(startTsCol !== null ? { startTs: startTsCol } : {}),
      ...(firstTokenTsCol !== null ? { firstTokenTs: firstTokenTsCol } : {}),
      call,
      turn,
      model: traceModel,
      outcome,
      finishReason,
      ...(errorCode !== null ? { errorCode } : {}),
      promptTokens: pTok,
      cachedTokens: cTok,
      cacheHitPct,
      ...(prefixMatchSource !== null ? { prefixMatchSource } : {}),
      ...(prefixPromptDiverged !== null ? { prefixPromptDiverged } : {}),
      ...(prefixDivergeMsgIndex !== null ? { prefixDivergeMsgIndex } : {}),
      outputTokens: oTok,
      reasoningTokens: rTok,
      toolCalls: tcCount,
      ...(durationMs !== null ? { wallMs: round(durationMs) } : {}),
      ...(queueMs !== null ? { queueMs: round(queueMs) } : {}),
      ...(loadWaitMs !== null ? { loadWaitMs: round(loadWaitMs) } : {}),
      ...(resolveMs !== null ? { resolveMs: round(resolveMs) } : {}),
      ...(waitMs !== null ? { waitMs: round(waitMs) } : {}),
      ...(slotMs !== null ? { slotMs: round(slotMs) } : {}),
      ...(slotReason !== null ? { slotReason } : {}),
      ...(prepareMs !== null ? { prepareMs: round(prepareMs) } : {}),
      ...(setupMs !== null ? { setupMs: round(setupMs) } : {}),
      ...(ttftMs !== null ? { ttftMs: round(ttftMs) } : {}),
      ...(prefillMs !== null ? { prefillMs: round(prefillMs) } : {}),
      ...(prefillTokens !== null ? { prefillTokens } : {}),
      ...(prefillTps !== null ? { prefillTps } : {}),
      ...(decodeMs !== null ? { decodeMs: round(decodeMs) } : {}),
      ...(decodeTps !== null ? { decodeTps: round(decodeTps) } : {}),
      ...(itlMsObj !== undefined ? { itlMs: itlMsObj } : {}),
      ...(ttftPartsObj !== undefined ? { ttftPartsMs: ttftPartsObj } : {}),
      ...(decodeGapCausesObj !== undefined ? { decodeGapCauses: decodeGapCausesObj } : {}),
      ...(topPhasesArr !== undefined ? { topPhases: topPhasesArr } : {}),
      ...(memActive !== null ? { memActiveBytes: memActive } : {}),
      ...(memPeak !== null ? { memPeakBytes: memPeak } : {}),
      ...(memCache !== null ? { memCacheBytes: memCache } : {}),
      ...(pipelines !== null && pipelines > 0 ? { pipelinesCreated: pipelines } : {}),
      ...(mtpMeanAccepted !== null ? { mtpMeanAccepted: round(mtpMeanAccepted, 3) } : {}),
      ...(turnConfig !== undefined ? { turnConfig } : {}),
    });
  }

  // Fallback to TurnMetric[] per uncovered session (or uncovered turn index when all traces for
  // that session carry `client_turn`), so mixed local/cloud sessions and partially retained trace
  // histories never drop transcript metrics or double-count traced turns.
  const tracedSessions = new Set<string>();
  const tracedTurnIndicesBySession = new Map<string, Set<number>>();
  const hasUnindexedTrace = new Set<string>();
  for (const { sessionId: sid, row } of sortedTraces) {
    tracedSessions.add(sid);
    const call = str(row.client_call);
    const turnIdx = num(row.client_turn);
    if (turnIdx !== null && Number.isInteger(turnIdx) && turnIdx >= 0 && (call === null || call === 'turn')) {
      let set = tracedTurnIndicesBySession.get(sid);
      if (set === undefined) {
        set = new Set<number>();
        tracedTurnIndicesBySession.set(sid, set);
      }
      set.add(turnIdx);
    } else if (call === null || call === 'turn') {
      hasUnindexedTrace.add(sid);
    }
  }

  let addedFallbackTurns = false;
  for (const summary of turnSummaries) {
    const hasTraces = tracedSessions.has(summary.sessionId);
    if (hasTraces && hasUnindexedTrace.has(summary.sessionId)) continue;
    const tracedIndices = hasTraces ? tracedTurnIndicesBySession.get(summary.sessionId) : undefined;
    if (hasTraces && (tracedIndices === undefined || tracedIndices.size === 0)) continue;
    summary.turns.forEach((t, idx) => {
      if (t.copied === true) return;
      if (tracedIndices !== undefined && tracedIndices.has(idx)) return;
      addedFallbackTurns = true;
      if (t.ts > 0) {
        recordTs(t.ts);
        if (t.elapsedMs !== null && t.elapsedMs > 0) recordTs(Math.floor(t.ts - t.elapsedMs));
      }
      promptTokens += t.inputTokens;
      cachedTokens += t.cachedTokens;
      outputTokens += t.outputTokens;
      reasoningTokens += t.reasoningTokens;
      if (t.ttftMs !== null && t.ttftMs >= 0) ttftValues.push(t.ttftMs);
      if (t.prefillMs !== null && t.prefillMs > 0) {
        prefillTotalMs += t.prefillMs;
        if (t.prefillTokens !== null && t.prefillTokens > 0) {
          prefillTpsValues.push(round((t.prefillTokens / t.prefillMs) * 1000, 1));
        }
      }
      if (t.decodeTps !== null && t.decodeTps > 0) decodeTpsValues.push(t.decodeTps);
      const hitPct = t.inputTokens > 0 ? round((t.cachedTokens / t.inputTokens) * 100, 1) : null;
      if (idx > 0 && t.inputTokens >= 512 && hitPct !== null && hitPct < 50) {
        lowCacheHitTurns.push(t.promptId || `turn-${idx + 1}`);
        minLowCacheHitPct = minOrNull(minLowCacheHitPct, hitPct);
      }
      if (t.outputTokens >= 32 && t.decodeTps !== null && t.decodeTps > 0 && t.decodeTps < 10) {
        slowDecodeTurns.push(t.promptId || `turn-${idx + 1}`);
        minSlowDecodeTps = minOrNull(minSlowDecodeTps, t.decodeTps);
      }
      const pTps =
        t.prefillMs !== null && t.prefillMs > 0 && t.prefillTokens !== null && t.prefillTokens > 0
          ? round((t.prefillTokens / t.prefillMs) * 1000, 1)
          : null;
      turns.push({
        sessionId: summary.sessionId,
        isSubagent: summary.isSubagent,
        traceId: t.promptId || `turn-${idx + 1}`,
        ts: t.ts,
        call: 'turn',
        turn: idx,
        model: t.model,
        outcome: 'ok',
        finishReason: null,
        promptTokens: t.inputTokens,
        cachedTokens: t.cachedTokens,
        cacheHitPct: hitPct,
        outputTokens: t.outputTokens,
        reasoningTokens: t.reasoningTokens,
        toolCalls: null,
        ...(t.elapsedMs !== null ? { wallMs: round(t.elapsedMs) } : {}),
        ...(t.ttftMs !== null ? { ttftMs: round(t.ttftMs) } : {}),
        ...(t.prefillMs !== null ? { prefillMs: round(t.prefillMs) } : {}),
        ...(t.prefillTokens !== null ? { prefillTokens: t.prefillTokens } : {}),
        ...(pTps !== null ? { prefillTps: pTps } : {}),
        ...(t.decodeTps !== null ? { decodeTps: round(t.decodeTps) } : {}),
      });
    });
  }
  if (addedFallbackTurns) {
    turns.sort((a, b) => a.ts - b.ts);
  }

  // Runtime samples memory & pipeline rollup (grouped by proc_key for per-process lifetime deltas).
  const samplesByProc = new Map<string, Array<Record<string, unknown>>>();

  for (const s of samples) {
    const pk = str(s.proc_key) ?? '';
    let list = samplesByProc.get(pk);
    if (list === undefined) {
      list = [];
      samplesByProc.set(pk, list);
    }
    list.push(s);
    peakActiveBytes = maxOrNull(peakActiveBytes, num(s.mem_active));
    peakMlxBytes = maxOrNull(peakMlxBytes, num(s.mem_peak));
    peakRssBytes = maxOrNull(peakRssBytes, num(s.rss));
    peakPhysFootprintBytes = maxOrNull(peakPhysFootprintBytes, num(s.peak_phys_footprint));
    peakPhysFootprintBytes = maxOrNull(peakPhysFootprintBytes, num(s.phys_footprint));
    maxSwapUsedBytes = maxOrNull(maxSwapUsedBytes, num(s.swap_used));
    minFreeVramBytes = minOrNull(minFreeVramBytes, num(s.free_vram_bytes));
  }
  for (const list of samplesByProc.values()) {
    list.sort((a, b) => (num(a.ts) ?? 0) - (num(b.ts) ?? 0));
  }
  if (minFreeVramBytes === null && liveProc?.mem.freeVramBytes !== undefined) {
    minFreeVramBytes = liveProc.mem.freeVramBytes;
  }

  let swapDeltaBytes: number | null = null;
  for (const [pk, list] of samplesByProc) {
    const procFirstTs = turnByProc.get(pk)?.firstTs ?? null;
    const swaps: Array<{ ts: number | null; val: number }> = [];
    for (const r of list) {
      const val = num(r.swap_used);
      if (val !== null) swaps.push({ ts: num(r.ts), val });
    }
    if (swaps.length >= 2) {
      let baseIdx = 0;
      if (procFirstTs !== null) {
        for (let i = 0; i < swaps.length; i++) {
          const ts = swaps[i]!.ts;
          if (ts !== null && ts <= procFirstTs) baseIdx = i;
          else break;
        }
      }
      const lastIdx = swaps.length - 1;
      if (baseIdx !== lastIdx) {
        swapDeltaBytes = (swapDeltaBytes ?? 0) + (swaps[lastIdx]!.val - swaps[baseIdx]!.val);
      }
    }
  }

  const wiredLimitPct =
    peakMlxBytes !== null && wiredLimitBytes !== null && wiredLimitBytes > 0
      ? round((peakMlxBytes / wiredLimitBytes) * 100, 1)
      : null;

  // Scheduler deltas rollup across runtime.sched entries (plus per-proc replans fallback).
  let schedPreemptions = 0;
  let schedPreemptionsRecompute = 0;
  let schedPreemptionsSsd = 0;
  let schedDeferredBlocks = 0;
  let schedDeferredState = 0;
  let schedRowsEvicted = 0;
  let schedSsdRestoreBytes = 0;
  let schedSsdRestoreWaitMs = 0;
  const schedReplansByProc = new Map<string, number>();
  const occHistMap = new Map<number, number>();

  for (const sc of runtime.sched) {
    const d = sc.delta;
    if (d === undefined || d === null) continue;
    schedPreemptions += d.preemptions ?? 0;
    schedPreemptionsRecompute += d.preemptionsRecompute ?? 0;
    schedPreemptionsSsd += d.preemptionsSsd ?? 0;
    schedDeferredBlocks += d.admissionDeferredBlocks ?? 0;
    schedDeferredState += d.admissionDeferredState ?? 0;
    schedRowsEvicted += d.rowsAllocEvicted ?? 0;
    schedSsdRestoreBytes += d.ssdRestoreBytes ?? 0;
    schedSsdRestoreWaitMs += d.ssdRestoreWaitMs ?? 0;
    if (d.replans !== null) {
      schedReplansByProc.set(sc.procKey, (schedReplansByProc.get(sc.procKey) ?? 0) + d.replans);
    }
    if (d.occHistDelta !== null) {
      for (const [occ, steps] of d.occHistDelta) {
        occHistMap.set(occ, (occHistMap.get(occ) ?? 0) + steps);
      }
    }
  }
  const occHistDelta: Array<[number, number]> = [...occHistMap.entries()].sort((a, b) => a[0] - b[0]);

  // Governor series grouped by proc_key & pressure checks.
  const govByProc = new Map<string, Array<Record<string, unknown>>>();
  let govElevatedPressure = false;
  let govHighestPressure: string = 'normal';

  const pressureRank = (p: string | null): number => (p === 'critical' ? 2 : p === 'warning' ? 1 : 0);
  const trackPressure = (p: string | null): void => {
    if (p === null || p === 'normal') return;
    govElevatedPressure = true;
    if (pressureRank(p) > pressureRank(govHighestPressure)) govHighestPressure = p;
  };

  for (const proc of engine?.processes ?? []) {
    if (proc.governor !== null) {
      trackPressure(proc.governor.pressure);
      trackPressure(proc.governor.hostPressure);
    }
  }

  for (const g of governorRows) {
    const pk = str(g.proc_key) ?? '';
    let list = govByProc.get(pk);
    if (list === undefined) {
      list = [];
      govByProc.set(pk, list);
    }
    list.push(g);
    trackPressure(str(g.pressure));
    trackPressure(str(g.host_pressure));
  }
  for (const list of govByProc.values()) {
    list.sort((a, b) => (num(a.ts) ?? 0) - (num(b.ts) ?? 0));
  }

  // Per-process source selection: prefer authoritative runtime series delta for each process
  // lifetime independently, falling back to that process's overlap-safe turn deltas when its
  // runtime series has < 2 snapshots (so an old process's flat samples never suppress a
  // restarted or crashed process's turn deltas).
  const allProcKeys = new Set<string>();
  for (const p of runtime.procs) allProcKeys.add(p.procKey);
  for (const pk of samplesByProc.keys()) allProcKeys.add(pk);
  for (const pk of govByProc.keys()) allProcKeys.add(pk);
  for (const pk of schedReplansByProc.keys()) allProcKeys.add(pk);
  for (const pk of turnByProc.keys()) allProcKeys.add(pk);

  let diskReadBytesDelta: number | null = null;
  let pipelinesCreated = 0;
  let replans = 0;
  let resourceSuspensions = 0;
  let resourceTimeouts = 0;
  let capacityExhausted = 0;
  let metalOutOfMemory = 0;
  let publicationsRefused = 0;
  let deniedReservations = 0;
  let govDecodeGapTotal = 0;

  for (const pk of allProcKeys) {
    const procSamples = samplesByProc.get(pk) ?? [];
    const procGov = govByProc.get(pk) ?? [];
    const procTurns = turnByProc.get(pk);
    const procFirstTs = procTurns?.firstTs ?? null;
    const procLastTs = procTurns?.lastTs ?? null;

    const sampleDiskDelta = seriesCounterDelta(procSamples, (r) => num(r.disk_read_bytes), procFirstTs, procLastTs);
    const procDiskDelta = pickProcCounterDelta(sampleDiskDelta, procTurns?.diskReadSamples);
    if (procDiskDelta !== null) {
      diskReadBytesDelta = (diskReadBytesDelta ?? 0) + procDiskDelta;
    } else if (procTurns !== undefined && procTurns.hasDiskReadDelta) {
      diskReadBytesDelta = (diskReadBytesDelta ?? 0) + 0;
    }

    const samplePipelinesDelta = seriesCounterDelta(
      procSamples,
      (r) => num(r.pipelines_created_while_serving),
      procFirstTs,
      procLastTs,
    );
    pipelinesCreated += pickProcCounterDelta(samplePipelinesDelta, procTurns?.pipelinesSamples) ?? 0;

    const procGovReplans = seriesCounterDelta(procGov, (r) => num(r.replans), procFirstTs, procLastTs);
    if (
      procGovReplans !== null &&
      (procGovReplans.coversTurnSpan || !(procTurns && procTurns.replansSamples.length > 0))
    ) {
      replans += procGovReplans.delta;
    } else if (schedReplansByProc.has(pk) && !(procTurns && procTurns.replansSamples.length > 0)) {
      replans += schedReplansByProc.get(pk)!;
    } else {
      replans += pickProcCounterDelta(procGovReplans, procTurns?.replansSamples) ?? schedReplansByProc.get(pk) ?? 0;
    }

    const procGovSuspensions = seriesCounterDelta(procGov, (r) => num(r.resource_suspensions), procFirstTs, procLastTs);
    resourceSuspensions += pickProcCounterDelta(procGovSuspensions, procTurns?.suspensionsSamples) ?? 0;

    const procGovTimeouts = seriesCounterDelta(procGov, (r) => num(r.resource_timeouts), procFirstTs, procLastTs);
    resourceTimeouts += pickProcCounterDelta(procGovTimeouts, procTurns?.timeoutsSamples) ?? 0;

    const procGovCapExhausted = seriesCounterDelta(procGov, (r) => num(r.capacity_exhausted), procFirstTs, procLastTs);
    if (procGovCapExhausted !== null) capacityExhausted += procGovCapExhausted.delta;

    const procGovOom = seriesCounterDelta(procGov, (r) => num(r.metal_out_of_memory), procFirstTs, procLastTs);
    metalOutOfMemory += pickProcCounterDelta(procGovOom, procTurns?.oomSamples) ?? 0;

    const procGovPubRefused = seriesCounterDelta(procGov, (r) => num(r.publications_refused), procFirstTs, procLastTs);
    publicationsRefused += pickProcCounterDelta(procGovPubRefused, procTurns?.pubRefusedSamples) ?? 0;

    const procGovDenied = seriesCounterDelta(procGov, (r) => num(r.denied_reservations), procFirstTs, procLastTs);
    deniedReservations += pickProcCounterDelta(procGovDenied, procTurns?.deniedSamples) ?? 0;

    const procGovDecodeGaps = seriesCounterDelta(procGov, govTotalDecodeGaps, procFirstTs, procLastTs);
    govDecodeGapTotal += pickProcCounterDelta(procGovDecodeGaps, procTurns?.decodeGapSamples) ?? 0;
  }

  const durationMs = firstTs !== null && lastTs !== null ? Math.max(0, lastTs - firstTs) : null;
  const totalWallMs = hasRootTurnWall ? round(rootTurnWallSum) : durationMs;
  const modelMs = round(allModelMs);
  const toolMs = round(mergedIntervalMs(toolIntervals));
  const nonModelMs = totalWallMs !== null ? round(Math.max(0, totalWallMs - rootModelMs)) : null;
  const cacheHitPct = promptTokens > 0 ? round((cachedTokens / promptTokens) * 100, 1) : null;
  const toolCalls = traceHasToolCalls ? traceToolCalls : transcriptToolCalls;

  const itlRollup: PerfSummaryItlRollup | null =
    itlSamples > 0
      ? {
          samples: itlSamples,
          weightedMeanMs: itlMeanSamples > 0 ? round(itlWeightedMean / itlMeanSamples) : null,
          weightedTurnP50Ms: itlP50Samples > 0 ? round(itlWeightedP50 / itlP50Samples) : null,
          worstTurnP95Ms: itlWorstP95 !== null ? round(itlWorstP95) : null,
          worstTurnP99Ms: itlWorstP99 !== null ? round(itlWorstP99) : null,
          maxMs: itlMax !== null ? round(itlMax) : null,
          totalStallsOver500Ms: itlTotalStalls,
        }
      : null;

  const mtpRollup =
    mtpTotalCycles > 0
      ? {
          totalCycles: mtpTotalCycles,
          meanAccepted: mtpAcceptedCycles > 0 ? round(mtpWeightedAccepted / mtpAcceptedCycles, 3) : null,
          meanDepth: mtpDepthCycles > 0 ? round(mtpWeightedDepth / mtpDepthCycles, 3) : null,
          acceptByPosMean:
            mtpPosSum.length > 0 ? mtpPosSum.map((sum, i) => round(sum / (mtpPosWeight[i] ?? 1), 4)) : null,
        }
      : null;

  const totalSlotLookups = slotHitsTotal + slotMissesTotal;
  const expertResidencyRollup = hasResidency
    ? {
        residency: residencyMode,
        slotHitRate: totalSlotLookups > 0 ? round(slotHitsTotal / totalSlotLookups, 4) : null,
        fillCalls: fillCallsTotal,
        fillMs: round(fillMicrosTotal / 1000, 2),
        fillReadBytes: fillReadBytesTotal,
        routeMissTokens: routeMissTokensTotal,
        routeReplays: routeReplaysTotal,
      }
    : null;

  // Deterministic, factual anomaly flags.
  const anomalies: PerfAnomaly[] = [];

  if (lowCacheHitTurns.length > 0) {
    anomalies.push({
      kind: 'low_cache_hit',
      severity: 'warning',
      summary: `${lowCacheHitTurns.length} turn(s) after turn 1 had prompt cache hit rate below 50% (min ${minLowCacheHitPct ?? 0}%).`,
      metrics: {
        affectedTurns: lowCacheHitTurns.length,
        minCacheHitPct: minLowCacheHitPct,
        overallCacheHitPct: cacheHitPct,
      },
      turns: lowCacheHitTurns,
    });
  }

  if (highWaitTurns.length > 0) {
    anomalies.push({
      kind: 'high_wait',
      severity: maxWaitMs >= 2_000 ? 'critical' : 'warning',
      summary: `${highWaitTurns.length} turn(s) waited >= 500 ms before prefill (max ${round(maxWaitMs)} ms).`,
      metrics: {
        affectedTurns: highWaitTurns.length,
        maxWaitMs: round(maxWaitMs),
        totalWaitMs: round(queueAndLoadWaitMs),
      },
      turns: highWaitTurns,
    });
  }

  if (decodeStallTurns.length > 0 || govDecodeGapTotal > 0) {
    anomalies.push({
      kind: 'decode_stalls',
      severity: itlTotalStalls >= 3 || maxStallMs >= 2_000 ? 'critical' : 'warning',
      summary:
        decodeStallTurns.length > 0
          ? `${itlTotalStalls} decode stall(s) > 500 ms across ${decodeStallTurns.length} turn(s) (max ITL ${round(maxStallMs)} ms).`
          : `Governor recorded ${govDecodeGapTotal} decode gap event(s) during the session window.`,
      metrics: {
        stallsOver500ms: itlTotalStalls,
        maxItlMs: maxStallMs > 0 ? round(maxStallMs) : null,
        governorDecodeGaps: govDecodeGapTotal,
      },
      ...(decodeStallTurns.length > 0 ? { turns: decodeStallTurns } : {}),
    });
  }

  if (slowDecodeTurns.length > 0) {
    anomalies.push({
      kind: 'slow_decode',
      severity: 'info',
      summary: `${slowDecodeTurns.length} turn(s) with >= 32 output tokens decoded below 10 tok/s (min ${round(minSlowDecodeTps ?? 0)} tok/s).`,
      metrics: {
        affectedTurns: slowDecodeTurns.length,
        minDecodeTps: minSlowDecodeTps !== null ? round(minSlowDecodeTps) : null,
      },
      turns: slowDecodeTurns,
    });
  }

  if (lowMtpTurns.length > 0) {
    anomalies.push({
      kind: 'low_mtp_acceptance',
      severity: 'info',
      summary: `${lowMtpTurns.length} turn(s) had MTP mean acceptance < 1.5 tokens/cycle (min ${round(minMtpAccepted ?? 0, 2)}).`,
      metrics: {
        affectedTurns: lowMtpTurns.length,
        minMeanAccepted: minMtpAccepted !== null ? round(minMtpAccepted, 3) : null,
        overallMeanAccepted: mtpRollup?.meanAccepted ?? null,
      },
      turns: lowMtpTurns,
    });
  }

  const swapPressure = swapDeltaBytes !== null && swapDeltaBytes > SWAP_PRESSURE_BYTES;
  const wiredPressure = wiredLimitPct !== null && wiredLimitPct > 90;
  if (
    swapPressure ||
    wiredPressure ||
    metalOutOfMemory > 0 ||
    publicationsRefused > 0 ||
    resourceSuspensions > 0 ||
    govElevatedPressure
  ) {
    const reasons: string[] = [];
    if (metalOutOfMemory > 0) reasons.push(`metal OOM x${metalOutOfMemory}`);
    if (resourceSuspensions > 0) reasons.push(`resource suspensions x${resourceSuspensions}`);
    if (publicationsRefused > 0) reasons.push(`publications refused x${publicationsRefused}`);
    if (wiredPressure) reasons.push(`wired limit ${wiredLimitPct}%`);
    if (swapPressure) reasons.push(`swap grew ${Math.round(swapDeltaBytes! / (1024 * 1024))} MiB`);
    if (govElevatedPressure) reasons.push(`governor pressure ${govHighestPressure}`);
    anomalies.push({
      kind: 'memory_pressure',
      severity:
        metalOutOfMemory > 0 || govHighestPressure === 'critical' || resourceSuspensions > 0 ? 'critical' : 'warning',
      summary: `Memory pressure detected: ${reasons.join(', ')}.`,
      metrics: {
        wiredLimitPct,
        swapDeltaBytes,
        metalOutOfMemory,
        publicationsRefused,
        resourceSuspensions,
        governorPressure: govHighestPressure,
      },
    });
  }

  if (
    schedPreemptions > 0 ||
    schedDeferredBlocks > 0 ||
    schedDeferredState > 0 ||
    schedRowsEvicted > 0 ||
    schedSsdRestoreWaitMs > 100
  ) {
    anomalies.push({
      kind: 'scheduler_contention',
      severity: schedPreemptions > 0 || schedSsdRestoreWaitMs > 1_000 ? 'warning' : 'info',
      summary: `Scheduler contention: preemptions=${schedPreemptions}, deferredBlocks=${schedDeferredBlocks}, deferredState=${schedDeferredState}, rowsEvicted=${schedRowsEvicted}, ssdRestoreWaitMs=${round(schedSsdRestoreWaitMs)}.`,
      metrics: {
        preemptions: schedPreemptions,
        admissionDeferredBlocks: schedDeferredBlocks,
        admissionDeferredState: schedDeferredState,
        rowsAllocEvicted: schedRowsEvicted,
        ssdRestoreWaitMs: round(schedSsdRestoreWaitMs),
      },
    });
  }

  if (routeReplaysTotal > 0 || fillMicrosTotal > 50_000) {
    anomalies.push({
      kind: 'expert_streaming_pressure',
      severity: routeReplaysTotal > 0 ? 'warning' : 'info',
      summary: `Expert streaming overhead: ${routeReplaysTotal} route replay(s), ${round(fillMicrosTotal / 1000, 1)} ms total fill time across ${fillCallsTotal} call(s).`,
      metrics: {
        routeReplays: routeReplaysTotal,
        fillMs: round(fillMicrosTotal / 1000, 2),
        fillCalls: fillCallsTotal,
        fillReadBytes: fillReadBytesTotal,
        slotHitRate: expertResidencyRollup?.slotHitRate ?? null,
      },
    });
  }

  if (pipelinesCreated > 0) {
    anomalies.push({
      kind: 'pipeline_compile_while_serving',
      severity: 'warning',
      summary: `${pipelinesCreated} GPU pipeline(s) compiled while serving requests.`,
      metrics: { pipelinesCreated },
    });
  }

  if (toolMs > rootModelMs && toolMs > 5_000) {
    anomalies.push({
      kind: 'tool_dominated_session',
      severity: 'info',
      summary: `Tool execution time (${round(toolMs)} ms) exceeded root model time (${round(rootModelMs)} ms).`,
      metrics: { toolMs, modelMs: round(rootModelMs), totalWallMs },
    });
  }

  if (errorTurns.length > 0) {
    anomalies.push({
      kind: 'turn_errors',
      severity: 'critical',
      summary: `${errorTurns.length} turn(s) ended with an error or abnormal finish reason.`,
      metrics: { errorTurns: errorTurns.length },
      turns: errorTurns,
    });
  }

  return {
    version: 1,
    device: {
      platform: hardware.platform,
      release: hardware.release,
      arch: hardware.arch,
      chip: hardware.chip,
      memoryBytes: hardware.memoryBytes,
      diskFreeBytes: hardware.diskFreeBytes,
      gpu: hardware.gpu,
      wiredLimitBytes,
      mlxVersion,
    },
    session: {
      id: sessionId,
      mode,
      model,
      modelVariant,
      modelFormat,
      ctxWindow,
      kvFormat,
      paged,
      perfMetricsEnabled,
      tracedPerfTurns,
      totalTurns: rootTurnsCount > 0 ? rootTurnsCount : turns.filter((t) => !t.isSubagent).length,
      subagentCount,
      durationMs,
      firstTs,
      lastTs,
      ...(input.contextUsed !== undefined ? { contextUsed: input.contextUsed } : {}),
      ...(input.endUsed !== undefined ? { endUsed: input.endUsed } : {}),
      ...(input.transcriptError !== undefined ? { transcriptError: input.transcriptError } : {}),
    },
    rollup: {
      wallTime: {
        totalWallMs,
        modelMs,
        toolMs,
        nonModelMs,
        queueAndLoadWaitMs: round(queueAndLoadWaitMs),
        prefillTotalMs: round(prefillTotalMs),
        decodeTotalMs: round(decodeTotalMs),
      },
      tokens: {
        promptTokens,
        cachedTokens,
        cacheHitPct,
        outputTokens,
        reasoningTokens,
        toolCalls,
      },
      latency: {
        ttftMs: statsOf(ttftValues),
        prefillTps: statsOf(prefillTpsValues),
        decodeTps: statsOf(decodeTpsValues),
        itlMs: itlRollup,
      },
      memory: {
        peakActiveBytes,
        peakMlxBytes,
        peakRssBytes,
        peakPhysFootprintBytes,
        maxSwapUsedBytes,
        swapDeltaBytes,
        diskReadBytesDelta,
        minFreeVramBytes,
        wiredLimitPct,
      },
      schedulerAndGovernor: {
        preemptions: schedPreemptions,
        preemptionsRecompute: schedPreemptionsRecompute,
        preemptionsSsd: schedPreemptionsSsd,
        admissionDeferredBlocks: schedDeferredBlocks,
        admissionDeferredState: schedDeferredState,
        rowsAllocEvicted: schedRowsEvicted,
        ssdRestoreBytes: schedSsdRestoreBytes,
        ssdRestoreWaitMs: round(schedSsdRestoreWaitMs),
        replans,
        resourceSuspensions,
        resourceTimeouts,
        capacityExhausted,
        metalOutOfMemory,
        publicationsRefused,
        deniedReservations,
        pipelinesCreated,
        occHistDelta,
      },
      mtp: mtpRollup,
      expertResidency: expertResidencyRollup,
    },
    turns,
    anomalies,
  };
}
