/**
 * Per-turn metrics routes: models, summary, timeseries, distributions,
 * speculative, turns.
 *
 * Rules every handler keeps: a missing value is null, never 0 (token and count
 * sums are 0 when empty); throughput and latency read `outcome = 'ok'` rows
 * only, token sums and turn counts read every outcome; empty buckets are never
 * filled; percentiles are nearest rank over value bins (within 1 %, see
 * `trace-totals/bins.ts`). Prefill speed reads measured rows only; a row
 * without a prefill window has none.
 * A speed over many turns is token-weighted (Σ tokens ÷ Σ phase ms, the
 * `*Rated*` sums); the per-turn quantiles are its distribution, never its value.
 *
 * Only single turns come from `traces` here. Everything over a range comes from
 * `trace-totals/read.ts`: a scan of the rows takes seconds on a large history
 * and holds the one database worker.
 */

import type { DatabaseSync, StatementSync } from 'node:sqlite';

import {
  Bins,
  DECODE_TPS_BINS,
  HISTOGRAM_EDGES,
  type DistributionMetric,
  type Histogram,
  type Quantiles,
} from '../../trace-totals/bins.js';
import { labelTotals, type TurnCell, type TurnField } from '../../trace-totals/cells.js';
import { metricsBuckets, readFailedIds, readTurns, type Group } from '../../trace-totals/read.js';
import { transaction } from '../../trace-totals/store.js';
import type { ApiRequest, WorkerApiContext } from '../context.js';
import { toInt, toNum } from '../context.js';
import { ApiError } from '../errors.js';
import {
  assertBucketCount,
  BUCKET_MS,
  parseBucket,
  parseGroupBy,
  parseModel,
  parseNumberParam,
  parseOutcome,
  parseRange,
  traceFilter,
  type MetricsBucket,
  type MetricsGroupBy,
  type MetricsRange,
  type TurnOutcome,
} from '../sql.js';
import { ctxFillPct, phaseTimes, prefillTps, ratedDecode, setupMs, type StoredTurn } from '../turn-math.js';

export type { Histogram, Quantiles } from '../../trace-totals/bins.js';
export type { MetricsBucket, MetricsRange, TurnOutcome } from '../sql.js';

export interface MetricsModels {
  models: Array<{ model: string; modelType: string | null; firstTs: number; lastTs: number; turns: number }>;
}

export interface MetricsTotals {
  turns: number;
  ok: number;
  error: number;
  cancelled: number;
  /** Ok turns that carry a measured prefill window. */
  prefillMeasured: number;
  inputTokens: number;
  cachedTokens: number;
  outputTokens: number;
  reasoningTokens: number;
  queueWallMs: number;
  loadWaitWallMs: number;
  resolveWallMs: number;
  /** Native wait for the model thread (busy with other requests), before the time to first token. */
  waitWallMs: number;
  /** Native wait for a lane or memory, inside the time to first token. */
  slotWallMs: number;
  /** Native prompt preparation (render, prefix match, cache restore), inside the time to first token. */
  prepareWallMs: number;
  /** Time to first token of turns without a prefill window: setup and prefill together. */
  firstTokenWallMs: number;
  /** Time to first token outside the prefill window, measured turns only. */
  setupWallMs: number;
  /** Sum of measured prefill windows, each capped at its time to first token. */
  prefillWallMs: number;
  decodeWallMs: number;
  /** total − every phase above, clamped at 0. */
  otherWallMs: number;
  totalWallMs: number;
  /** Ok turns with a decode rate: output tokens after the first, and their decode ms. */
  decodeRatedTokens: number;
  decodeRatedMs: number;
  /** Ok turns with a measured prefill of at least `PREFILL_MIN_TOKENS`: prefill tokens and prefill ms. */
  prefillRatedTokens: number;
  prefillRatedMs: number;
}

/** Σ tokens and Σ ms of one rated phase: their quotient is the token-weighted speed. */
export interface RatedSum {
  tokens: number;
  ms: number;
}

export interface MetricsLatency {
  ttftMs: Quantiles;
  setupMs: Quantiles;
  decodeTps: Quantiles;
  prefillTps: Quantiles;
  totalMs: Quantiles;
  queueMs: Quantiles;
  ctxFillPct: Quantiles;
}

export interface MetricsSummary {
  range: MetricsRange;
  model: string | null;
  totals: MetricsTotals;
  latency: MetricsLatency;
  previous: { totals: MetricsTotals; latency: MetricsLatency } | null;
  byModel: Array<{
    model: string;
    modelType: string | null;
    ctxWindow: number | null;
    totals: MetricsTotals;
    latency: MetricsLatency;
    mtpTurns: number;
    lastTs: number;
  }>;
  finishReasons: Array<{ reason: string; turns: number }>;
  failures: Array<{
    outcome: 'error' | 'cancelled';
    errorKind: 'finish_error' | 'exception' | null;
    failPhase: 'queued' | 'slot' | 'prepare' | 'prefill' | 'decode' | null;
    turns: number;
  }>;
  endpoints: Array<{ endpoint: string; stream: boolean; turns: number }>;
  dispatches: Array<{ dispatch: string; turns: number; promptTokens: number; cachedTokens: number }>;
}

export interface MetricsTimeseries {
  range: MetricsRange;
  bucket: MetricsBucket;
  groupBy: MetricsGroupBy;
  points: Array<{
    t: number;
    model: string;
    totals: MetricsTotals;
    ttftMs: Quantiles;
    decodeTps: Quantiles;
    prefillTps: Quantiles;
    totalMs: Quantiles;
    mtpMeanAccepted: number | null;
    mtpTurns: number;
    coldHits: number;
    coldMisses: number;
    concurrencyPeak: number | null;
  }>;
}

export interface MetricsDistributions {
  range: MetricsRange;
  groupBy: MetricsGroupBy;
  edges: Record<DistributionMetric, number[]>;
  series: Array<{ model: string } & Record<DistributionMetric, Histogram>>;
}

export interface MetricsSpeculative {
  range: MetricsRange;
  models: Array<{
    model: string;
    turns: number;
    mtpTurns: number;
    cycles: number;
    meanAccepted: number | null;
    meanDrafts: number | null;
    meanDepth: number | null;
    acceptByPos: Array<{ pos: number; rate: number; cycles: number }>;
    decodeTpsWithMtp: Quantiles;
    decodeTpsWithoutMtp: Quantiles;
    /** Decode sums of ok turns that ran speculation, and of those that did not. */
    decodeWith: RatedSum;
    decodeWithout: RatedSum;
  }>;
  trend: Array<{ t: number; model: string; meanAccepted: number | null; mtpTurns: number }>;
}

export interface TurnRow {
  traceId: string;
  ts: number;
  model: string;
  alias: string | null;
  modelType: string | null;
  outcome: TurnOutcome;
  errorKind: string | null;
  failPhase: string | null;
  finishReason: string | null;
  endpoint: string | null;
  stream: boolean | null;
  dispatch: string | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  outputTokens: number | null;
  reasoningTokens: number | null;
  ctxWindow: number | null;
  ctxFillPct: number | null;
  preDispatchMs: number | null;
  queueMs: number | null;
  loadWaitMs: number | null;
  resolveMs: number | null;
  /** Native creation → pickup; null from a record that predates it. */
  waitMs: number | null;
  slotMs: number | null;
  prepareMs: number | null;
  ttftMs: number | null;
  /** Measured prefill window (wall-clock); null when the turn has none. */
  prefillMs: number | null;
  /** Active GPU prefill duration (native `TurnProgress.prefillOwnMs`, excluding interleaved decode and host I/O wait); null when unavailable. */
  ownPrefillMs: number | null;
  prefillTokens: number | null;
  setupMs: number | null;
  decodeMs: number | null;
  durationMs: number | null;
  /** Rated turns only (measured, at least `PREFILL_MIN_TOKENS`). */
  prefillTps: number | null;
  /** Null when native measured no rate (0) or the turn wrote one token or none. */
  decodeTps: number | null;
  mtpCycles: number | null;
  mtpMeanAccepted: number | null;
  coldHits: number | null;
  coldMisses: number | null;
  toolCount: number | null;
  toolCallCount: number | null;
  imageCount: number | null;
  concurrency: number | null;
  concurrencyPeak: number | null;
  memActiveBytes: number | null;
  /** GPU pipelines created while the turn ran; null while the counter is off. */
  pipelinesCreated: number | null;
  pipelineCreateMs: number | null;
  pid: number | null;
}

export interface MetricsTurns {
  range: MetricsRange;
  rows: TurnRow[];
  next: { beforeTs: number; beforeTraceId: string } | null;
  total: number;
}

const FAIL_PHASES = ['queued', 'slot', 'prepare', 'prefill', 'decode'] as const;

const TURNS_LIMIT_DEFAULT = 200;
const TURNS_LIMIT_MAX = 2000;
const ALL_MODELS = '*';

type Row = Record<string, unknown>;
type Args = Array<number | string>;

function run(statement: StatementSync, args: Args): Row[] {
  return statement.all(...args) as Row[];
}

function strOrNull(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

/** The sums of {@link MetricsTotals} that a cell holds under the same name. */
const COUNT_SUMS = [
  'turns',
  'ok',
  'error',
  'cancelled',
  'prefillMeasured',
  'inputTokens',
  'cachedTokens',
  'outputTokens',
  'reasoningTokens',
  'prefillRatedTokens',
] as const satisfies readonly TurnField[];
const PHASE_SUMS = [
  'queueWallMs',
  'loadWaitWallMs',
  'resolveWallMs',
  'waitWallMs',
  'slotWallMs',
  'prepareWallMs',
  'firstTokenWallMs',
  'setupWallMs',
  'prefillWallMs',
  'decodeWallMs',
] as const satisfies readonly TurnField[];

const sumOf = (cells: readonly TurnCell[], field: TurnField): number =>
  cells.reduce((total, cell) => total + cell.sum(field), 0);

/** Every outcome counts, except in the measured and rated sums. */
function totalsOf(cells: readonly TurnCell[]): MetricsTotals {
  const sum = (field: TurnField): number => sumOf(cells, field);
  const counts = Object.fromEntries(COUNT_SUMS.map((field) => [field, Math.trunc(sum(field))]));
  const phases = PHASE_SUMS.map((field) => [field, sum(field)] as const);
  const totalWallMs = sum('totalWallMs');
  const parts = phases.reduce((total, [, ms]) => total + ms, 0);
  return {
    ...(counts as Record<(typeof COUNT_SUMS)[number], number>),
    ...(Object.fromEntries(phases) as Record<(typeof PHASE_SUMS)[number], number>),
    otherWallMs: Math.max(totalWallMs - parts, 0),
    totalWallMs,
    decodeRatedTokens: Math.trunc(sum('decodeMtpTokens') + sum('decodePlainTokens')),
    decodeRatedMs: sum('decodeMtpMs') + sum('decodePlainMs'),
    prefillRatedMs: sum('prefillRatedMs'),
  };
}

/** One set is enough: a handler fills it for a group, reads it and clears it before the next. */
const groupBins = new Bins();
const unionBins = new Bins();

function withBins<T>(cells: readonly TurnCell[], read: (bins: Bins) => T): T {
  for (const cell of cells) cell.bins.addTo(groupBins);
  try {
    return read(groupBins);
  } finally {
    groupBins.clear();
  }
}

function latencyOf(bins: Bins): MetricsLatency {
  return {
    ttftMs: bins.quantiles('ttftMs'),
    setupMs: bins.quantiles('setupMs'),
    decodeTps: bins.quantiles(...DECODE_TPS_BINS),
    prefillTps: bins.quantiles('prefillTps'),
    totalMs: bins.quantiles('totalMs'),
    queueMs: bins.quantiles('queueMs'),
    ctxFillPct: bins.quantiles('ctxFillPct'),
  };
}

const byText = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);
interface WindowStats {
  totals: MetricsTotals;
  /** The union of all models' values, never derived from the per-model percentiles. */
  latency: MetricsLatency;
  models: Array<{ model: string; cell: TurnCell; latency: MetricsLatency }>;
}

function windowStats(ctx: WorkerApiContext, range: MetricsRange, model: string | null): WindowStats {
  const groups = readTurns(ctx.dash.sqlite, { range, model, buckets: null, parts: { labels: true, bins: true } });
  try {
    const models = groups.map(({ subject, cell }) => ({
      model: subject,
      cell,
      latency: withBins([cell], (bins) => {
        unionBins.merge(bins);
        return latencyOf(bins);
      }),
    }));
    return { totals: totalsOf(groups.map(({ cell }) => cell)), latency: latencyOf(unionBins), models };
  } finally {
    unionBins.clear();
  }
}

export function handleMetricsModels(ctx: WorkerApiContext): MetricsModels {
  const groups = readTurns(ctx.dash.sqlite, { range: { from: null, to: null }, model: null, buckets: null });
  return {
    models: groups
      .map(({ subject, cell }) => ({
        model: subject,
        modelType: cell.modelType,
        firstTs: toInt(cell.limit('firstTs')),
        lastTs: toInt(cell.limit('lastTs')),
        turns: cell.sum('turns'),
      }))
      .sort((a, b) => a.firstTs - b.firstTs || byText(a.model, b.model)),
  };
}

export function handleMetricsSummary(ctx: WorkerApiContext, req: ApiRequest): MetricsSummary {
  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const current = windowStats(ctx, range, model);

  let previous: MetricsSummary['previous'] = null;
  if (range.from !== null && range.to !== null) {
    const prevTo = range.from - 1;
    const prev = windowStats(ctx, { from: prevTo - (range.to - range.from), to: prevTo }, model);
    previous = { totals: prev.totals, latency: prev.latency };
  }

  const cells = current.models.map(({ cell }) => cell);
  return {
    range,
    model,
    totals: current.totals,
    latency: current.latency,
    previous,
    byModel: current.models
      .map(({ model: key, cell, latency }) => ({
        model: key,
        modelType: cell.modelType,
        ctxWindow: cell.limit('ctxWindow'),
        totals: totalsOf([cell]),
        latency,
        mtpTurns: cell.sum('mtpTurns'),
        lastTs: toInt(cell.limit('lastTs')),
      }))
      .sort((a, b) => b.totals.turns - a.totals.turns || byText(a.model, b.model)),
    finishReasons: labelTotals(cells, 'finish').map(({ label, turns }) => ({ reason: label, turns })),
    failures: labelTotals(cells, 'failure').map(({ label, turns }) => {
      const [outcome, errorKind, failPhase] = label.split('|');
      return {
        outcome: outcome === 'cancelled' ? 'cancelled' : 'error',
        errorKind: errorKind === 'finish_error' || errorKind === 'exception' ? errorKind : null,
        failPhase: FAIL_PHASES.find((phase) => phase === failPhase) ?? null,
        turns,
      };
    }),
    endpoints: labelTotals(cells, 'endpoint').map(({ label, turns }) => {
      const [endpoint, stream] = label.split('|');
      return { endpoint, stream: stream === '1', turns };
    }),
    dispatches: labelTotals(cells, 'dispatch').map(({ label, turns, promptTokens, cachedTokens }) => ({
      dispatch: label,
      turns,
      promptTokens: Math.trunc(promptTokens),
      cachedTokens: Math.trunc(cachedTokens),
    })),
  };
}

function weighted(sum: number, weight: number): number | null {
  return weight > 0 ? sum / weight : null;
}

interface Point {
  t: number;
  model: string;
  cells: TurnCell[];
}

/** One point per bucket and model, or per bucket over all models; oldest first, then by model. */
function pointsOf(groups: ReadonlyArray<Group<TurnCell>>, groupBy: MetricsGroupBy): Point[] {
  const points = new Map<string, Point>();
  for (const { t: key, subject, cell } of groups) {
    const t = typeof key === 'number' ? key : 0;
    const model = groupBy === 'model' ? subject : ALL_MODELS;
    const held = points.get(`${t} ${model}`);
    if (held === undefined) points.set(`${t} ${model}`, { t, model, cells: [cell] });
    else held.cells.push(cell);
  }
  return [...points.values()].sort((a, b) => a.t - b.t || byText(a.model, b.model));
}

function peakOf(cells: readonly TurnCell[]): number | null {
  let peak: number | null = null;
  for (const cell of cells) {
    const value = cell.limit('concurrencyPeak');
    if (value !== null && (peak === null || value > peak)) peak = value;
  }
  return peak;
}

export function handleMetricsTimeseries(ctx: WorkerApiContext, req: ApiRequest): MetricsTimeseries {
  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const bucket = parseBucket(req.query.get('bucket'));
  const groupBy = parseGroupBy(req.query.get('groupBy'));
  assertBucketCount(range, BUCKET_MS[bucket], bucket === '5m');
  const groups = readTurns(ctx.dash.sqlite, { range, model, buckets: metricsBuckets(bucket), parts: { bins: true } });
  return {
    range,
    bucket,
    groupBy,
    points: pointsOf(groups, groupBy).map(({ t, model: key, cells }) => ({
      t,
      model: key,
      totals: totalsOf(cells),
      ...withBins(cells, (bins) => ({
        ttftMs: bins.quantiles('ttftMs'),
        decodeTps: bins.quantiles(...DECODE_TPS_BINS),
        prefillTps: bins.quantiles('prefillTps'),
        totalMs: bins.quantiles('totalMs'),
      })),
      mtpMeanAccepted: weighted(sumOf(cells, 'mtpAccepted'), sumOf(cells, 'mtpAcceptedCycles')),
      mtpTurns: sumOf(cells, 'mtpTurns'),
      coldHits: Math.trunc(sumOf(cells, 'coldHits')),
      coldMisses: Math.trunc(sumOf(cells, 'coldMisses')),
      concurrencyPeak: peakOf(cells),
    })),
  };
}

export function handleMetricsDistributions(ctx: WorkerApiContext, req: ApiRequest): MetricsDistributions {
  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const groupBy = parseGroupBy(req.query.get('groupBy'));
  const groups = readTurns(ctx.dash.sqlite, { range, model, buckets: null, parts: { bins: true } });
  const metrics = Object.keys(HISTOGRAM_EDGES) as DistributionMetric[];
  const series: MetricsDistributions['series'] = [];
  for (const { model: key, cells } of pointsOf(groups, groupBy)) {
    withBins(cells, (bins) => {
      // No series for a model whose turns carry no value at all.
      if (bins.isEmpty()) return;
      const histograms = metrics.map((metric) => [metric, bins.histogram(metric)] as const);
      series.push({ model: key, ...(Object.fromEntries(histograms) as Record<DistributionMetric, Histogram>) });
    });
  }
  return { range, groupBy, edges: HISTOGRAM_EDGES, series };
}

export function handleMetricsSpeculative(ctx: WorkerApiContext, req: ApiRequest): MetricsSpeculative {
  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const bucket = parseBucket(req.query.get('bucket'));
  assertBucketCount(range, BUCKET_MS[bucket], bucket === '5m');
  const { sqlite } = ctx.dash;
  const groups = readTurns(sqlite, { range, model, buckets: null, parts: { positions: true, bins: true } });
  const trend = readTurns(sqlite, { range, model, buckets: metricsBuckets(bucket) });
  return {
    range,
    models: pointsOf(groups, 'model').map(({ model: key, cells: [cell] }) => ({
      model: key,
      turns: cell.sum('turns'),
      mtpTurns: cell.sum('okMtpTurns'),
      cycles: Math.trunc(cell.sum('okMtpCycles')),
      meanAccepted: weighted(cell.sum('okMtpAccepted'), cell.sum('okMtpAcceptedCycles')),
      meanDrafts: weighted(cell.sum('okMtpDrafts'), cell.sum('okMtpDraftsCycles')),
      meanDepth: weighted(cell.sum('okMtpDepth'), cell.sum('okMtpDepthCycles')),
      acceptByPos: cell.acceptByPos(),
      ...withBins([cell], (bins) => ({
        decodeTpsWithMtp: bins.quantiles('decodeTpsMtp'),
        decodeTpsWithoutMtp: bins.quantiles('decodeTpsPlain'),
      })),
      decodeWith: { tokens: Math.trunc(cell.sum('decodeMtpTokens')), ms: cell.sum('decodeMtpMs') },
      decodeWithout: { tokens: Math.trunc(cell.sum('decodePlainTokens')), ms: cell.sum('decodePlainMs') },
    })),
    // Ok turns only, as in the models above: a bucket without one has no point.
    trend: pointsOf(trend, 'model')
      .filter(({ cells: [cell] }) => cell.sum('ok') > 0)
      .map(({ t, model: key, cells: [cell] }) => ({
        t,
        model: key,
        meanAccepted: weighted(cell.sum('okMtpAccepted'), cell.sum('okMtpAcceptedCycles')),
        mtpTurns: cell.sum('okMtpTurns'),
      })),
  };
}

const TURN_COLUMNS = `trace_id AS traceId, ts, model_key AS modelKey, model, model_type AS modelType, outcome,
  error_kind AS errorKind, fail_phase AS failPhase, finish_reason AS finishReason, endpoint, stream, dispatch,
  prompt_tokens AS promptTokens, cached_tokens AS cachedTokens, output_tokens AS outputTokens,
  reasoning_tokens AS reasoningTokens, ctx_window AS ctxWindow, pre_dispatch_ms AS preDispatchMs, queue_ms AS queueMs,
  load_wait_ms AS loadWaitMs, resolve_ms AS resolveMs, wait_ms AS waitMs, slot_ms AS slotMs, prepare_ms AS prepareMs,
  ttft_ms AS ttftMs, prefill_ms AS prefillMs, own_prefill_ms AS ownPrefillMs, prefill_tokens AS prefillTokens,
  duration_ms AS durationMs, decode_tps AS decodeTps, mtp_cycles AS mtpCycles, mtp_mean_accepted AS mtpMeanAccepted,
  cold_hits AS coldHits, cold_misses AS coldMisses, tool_count AS toolCount, tool_call_count AS toolCallCount,
  image_count AS imageCount, concurrency, concurrency_peak AS concurrencyPeak, mem_active_bytes AS memActiveBytes,
  pipelines_created AS pipelinesCreated, pipeline_create_ms AS pipelineCreateMs, pid`;

function storedTurn(row: Row): StoredTurn {
  return {
    ttftMs: toNum(row.ttftMs),
    prefillMs: toNum(row.prefillMs),
    ownPrefillMs: toNum(row.ownPrefillMs),
    prefillTokens: toNum(row.prefillTokens),
    decodeTps: toNum(row.decodeTps),
    durationMs: toNum(row.durationMs),
    queueMs: toNum(row.queueMs),
    loadWaitMs: toNum(row.loadWaitMs),
    resolveMs: toNum(row.resolveMs),
    preDispatchMs: toNum(row.preDispatchMs),
    waitMs: toNum(row.waitMs),
    slotMs: toNum(row.slotMs),
    prepareMs: toNum(row.prepareMs),
    promptTokens: toNum(row.promptTokens),
    cachedTokens: toNum(row.cachedTokens),
    outputTokens: toNum(row.outputTokens),
    ctxWindow: toNum(row.ctxWindow),
  };
}

function turnRow(row: Row): TurnRow {
  const key = String(row.modelKey);
  const model = strOrNull(row.model);
  const stream = toNum(row.stream);
  const turn = storedTurn(row);
  const phases = phaseTimes(turn);
  const decode = ratedDecode(turn);
  const ownPrefillMs = phases.measured && (turn.ownPrefillMs ?? 0) > 0 ? turn.ownPrefillMs : null;
  return {
    ...turn,
    traceId: String(row.traceId),
    ts: toInt(row.ts),
    model: key,
    alias: model !== null && model !== key ? model : null,
    modelType: strOrNull(row.modelType),
    outcome: row.outcome === 'error' || row.outcome === 'cancelled' ? row.outcome : 'ok',
    errorKind: strOrNull(row.errorKind),
    failPhase: strOrNull(row.failPhase),
    finishReason: strOrNull(row.finishReason),
    endpoint: strOrNull(row.endpoint),
    stream: stream === null ? null : stream === 1,
    dispatch: strOrNull(row.dispatch),
    reasoningTokens: toNum(row.reasoningTokens),
    ctxFillPct: ctxFillPct(turn),
    prefillMs: phases.measured ? turn.prefillMs : null,
    ownPrefillMs,
    prefillTokens: phases.measured ? turn.prefillTokens : null,
    setupMs: setupMs(turn, phases),
    decodeMs: decode?.ms ?? null,
    prefillTps: prefillTps(turn),
    decodeTps: decode === null ? null : turn.decodeTps,
    mtpCycles: toNum(row.mtpCycles),
    mtpMeanAccepted: toNum(row.mtpMeanAccepted),
    coldHits: toNum(row.coldHits),
    coldMisses: toNum(row.coldMisses),
    toolCount: toNum(row.toolCount),
    toolCallCount: toNum(row.toolCallCount),
    imageCount: toNum(row.imageCount),
    concurrency: toNum(row.concurrency),
    concurrencyPeak: toNum(row.concurrencyPeak),
    memActiveBytes: toNum(row.memActiveBytes),
    pipelinesCreated: toNum(row.pipelinesCreated),
    pipelineCreateMs: toNum(row.pipelineCreateMs),
    pid: toNum(row.pid),
  };
}

const NEWEST_FIRST = 'ORDER BY ts DESC, trace_id DESC';

function failedTurns(sqlite: DatabaseSync, ids: readonly number[]): TurnRow[] {
  return run(
    sqlite.prepare(`SELECT ${TURN_COLUMNS} FROM traces WHERE id IN (${ids.join(', ')}) ${NEWEST_FIRST}`),
    [],
  ).map(turnRow);
}

/** Most turns are ok, so a page of them, or of all turns, is near the end of the range. */
function scannedTurns(
  sqlite: DatabaseSync,
  query: {
    range: MetricsRange;
    model: string | null;
    outcome: 'ok' | null;
    before: { ts: number; traceId: string } | null;
    limit: number;
  },
): TurnRow[] {
  const { range, model, outcome, before, limit } = query;
  const filter = traceFilter(range, model, outcome !== null ? ['outcome = ?'] : []);
  let where = filter.where;
  const args: Args = outcome !== null ? [outcome, ...filter.args] : [...filter.args];
  if (before !== null) {
    where = `${where === '' ? 'WHERE' : `${where} AND`} (ts < ? OR (ts = ? AND trace_id < ?))`;
    args.push(before.ts, before.ts, before.traceId);
  }
  return run(
    sqlite.prepare(`SELECT ${TURN_COLUMNS} FROM traces ${where} ${NEWEST_FIRST} LIMIT ${String(limit)}`),
    args,
  ).map(turnRow);
}

export function handleMetricsTurns(ctx: WorkerApiContext, req: ApiRequest): MetricsTurns {
  const { sqlite } = ctx.dash;
  const traceId = req.query.get('traceId');
  if (traceId !== null && traceId !== '') {
    const rows = run(sqlite.prepare(`SELECT ${TURN_COLUMNS} FROM traces WHERE trace_id = ?`), [traceId]).map(turnRow);
    return { range: { from: null, to: null }, rows, next: null, total: rows.length };
  }

  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const outcome = parseOutcome(req.query.get('outcome'));
  const rawLimit = parseNumberParam(req.query, 'limit');
  if (rawLimit !== null && (!Number.isInteger(rawLimit) || rawLimit < 1)) {
    throw ApiError.badRequest('limit must be a positive integer');
  }
  const limit = Math.min(rawLimit ?? TURNS_LIMIT_DEFAULT, TURNS_LIMIT_MAX);
  const beforeTs = parseNumberParam(req.query, 'beforeTs');
  const beforeTraceId = req.query.get('beforeTraceId');
  if ((beforeTs === null) !== (beforeTraceId === null || beforeTraceId === '')) {
    throw ApiError.badRequest('beforeTs and beforeTraceId go together');
  }

  const before = beforeTs !== null && beforeTraceId !== null ? { ts: beforeTs, traceId: beforeTraceId } : null;

  // One transaction: the ids of failures must still name the same rows when those are read.
  const { total, rows } = transaction(sqlite, 'BEGIN', () => {
    const counted = readTurns(sqlite, { range, model, buckets: null }).map(({ cell }) => cell);
    return {
      total: sumOf(counted, outcome ?? 'turns'),
      rows:
        outcome === 'error' || outcome === 'cancelled'
          ? failedTurns(sqlite, readFailedIds(sqlite, { outcome, range, model, before, limit: limit + 1 }))
          : scannedTurns(sqlite, { range, model, outcome, before, limit: limit + 1 }),
    };
  });
  const page = rows.slice(0, limit);
  const last = page[page.length - 1];
  return {
    range,
    rows: page,
    next: rows.length > limit && last !== undefined ? { beforeTs: last.ts, beforeTraceId: last.traceId } : null,
    total,
  };
}
