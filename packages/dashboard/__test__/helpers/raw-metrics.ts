/**
 * The metrics answers straight from the `traces` rows: one SQL scan per question, exact percentiles. The reference the
 * trace totals are checked against.
 */

import type { DatabaseSync, StatementSync } from 'node:sqlite';

import { toInt, toNum, type ApiRequest } from '../../src/api/context.js';
import type {
  MetricsDistributions,
  MetricsLatency,
  MetricsModels,
  MetricsSpeculative,
  MetricsSummary,
  MetricsTimeseries,
  MetricsTotals,
} from '../../src/api/handlers/metrics.js';
import {
  bucketSql,
  parseBucket,
  parseGroupBy,
  parseModel,
  parseRange,
  traceFilter,
  type MetricsRange,
} from '../../src/api/sql.js';
import type { TokenDay } from '../../src/api/token-activity-rules.js';
import { PREFILL_MIN_TOKENS } from '../../src/prefill-rule.js';
import {
  HISTOGRAM_EDGES,
  type DistributionMetric,
  type Histogram,
  type Quantiles,
} from '../../src/trace-totals/bins.js';

/** Decode wall ms, derived exactly the way native computes `decodeTps`. */
const DECODE_WALL_SQL =
  'CASE WHEN decode_tps > 0 AND output_tokens > 1 THEN (output_tokens - 1) * 1000.0 / decode_tps END';
/** Handler start to the end of the dispatch. */
const TOTAL_WALL_SQL = 'COALESCE(pre_dispatch_ms, 0) + duration_ms';
/** Percent of the context window in use at turn end. */
const CTX_FILL_SQL =
  'CASE WHEN ctx_window > 0 THEN 100.0 * (COALESCE(prompt_tokens, 0) + COALESCE(output_tokens, 0)) / ctx_window END';
/** Prompt tokens net of the cached prefix. */
const NET_INPUT_SQL = 'MAX(COALESCE(prompt_tokens, 0) - COALESCE(cached_tokens, 0), 0)';
/** Native reports 0.0 for a rate it could not measure; v1 rows still hold those zeros. */
const DECODE_TPS_SQL = 'CASE WHEN decode_tps > 0 AND output_tokens > 1 THEN decode_tps END';

/** The row carries a measured prefill window. */
const PREFILL_MEASURED_SQL = 'prefill_ms > 0 AND prefill_tokens > 0';
/** Prefill duration used for rate calculation: active GPU `own_prefill_ms` when available, else wall `prefill_ms`. */
const PREFILL_RATE_MS_SQL = 'CASE WHEN own_prefill_ms > 0 THEN own_prefill_ms ELSE prefill_ms END';
/** Prefill tokens ÷ active prefill time, rated rows only. */
const PREFILL_TPS_SQL = `CASE WHEN (${PREFILL_RATE_MS_SQL}) > 0 AND prefill_tokens >= ${String(PREFILL_MIN_TOKENS)} THEN prefill_tokens * 1000.0 / (${PREFILL_RATE_MS_SQL}) END`;

const nonNegative = (sql: string): string => `MAX(COALESCE(${sql}, 0), 0)`;
const PRE = nonNegative('pre_dispatch_ms');
const DUR = nonNegative('duration_ms');
const QUEUE = `MIN(${nonNegative('queue_ms')}, ${PRE})`;
const LOAD_WAIT = `MIN(${nonNegative('load_wait_ms')}, ${PRE} - ${QUEUE})`;
const RESOLVE = `MIN(${nonNegative('resolve_ms')}, ${PRE} - ${QUEUE} - ${LOAD_WAIT})`;
const TTFT = nonNegative('ttft_ms');
const LEAD = `MIN(CASE WHEN ${TTFT} > 0 THEN ${TTFT} WHEN ${PREFILL_MEASURED_SQL} THEN ${nonNegative('prefill_ms')} ELSE 0 END, ${DUR})`;
const PREFILL = `CASE WHEN ${PREFILL_MEASURED_SQL} THEN MIN(${nonNegative('prefill_ms')}, ${LEAD}) ELSE 0 END`;
const WAIT = `MIN(${nonNegative('wait_ms')}, ${DUR} - ${LEAD})`;
const DECODE = `MIN(${nonNegative(DECODE_WALL_SQL)}, ${DUR} - ${LEAD} - ${WAIT})`;
/** Slot and prepare sit in the time to first token; a turn that never had one keeps them in the rest of its duration. */
const ROOM = `CASE WHEN ${LEAD} > 0 THEN ${LEAD} - ${PREFILL} ELSE ${DUR} - ${WAIT} - ${DECODE} END`;
const SLOT = `MIN(${nonNegative('slot_ms')}, ${ROOM})`;
const PREPARE = `MIN(${nonNegative('prepare_ms')}, ${ROOM} - ${SLOT})`;
const BEFORE_PREFILL = `CASE WHEN ${LEAD} > 0 THEN ${SLOT} + ${PREPARE} ELSE 0 END`;

/** Time to first token outside the window, slot and prepare: the `setup` phase of a row that has a first token. */
const SETUP_MS_SQL = `CASE WHEN ${PREFILL_MEASURED_SQL} AND ttft_ms IS NOT NULL THEN ${LEAD} - ${PREFILL} - ${BEFORE_PREFILL} END`;

/**
 * One row's phases bounded as `turnPhases` bounds them: admission phases within the pre-dispatch time, the rest
 * within the duration. Their sum never passes {@link PHASE_TOTAL_SQL}, so a summed bar never passes 100 %.
 */
const PHASE_SQL = {
  queue: QUEUE,
  loadWait: LOAD_WAIT,
  resolve: RESOLVE,
  wait: WAIT,
  slot: SLOT,
  prepare: PREPARE,
  firstToken: `CASE WHEN ${PREFILL_MEASURED_SQL} THEN 0 ELSE ${LEAD} - ${BEFORE_PREFILL} END`,
  setup: `CASE WHEN ${PREFILL_MEASURED_SQL} THEN ${LEAD} - ${PREFILL} - ${BEFORE_PREFILL} ELSE 0 END`,
  prefill: PREFILL,
  decode: DECODE,
} as const;
/** Pre-dispatch time plus duration, each read as 0 when missing or negative. */
const PHASE_TOTAL_SQL = `${PRE} + ${DUR}`;

/** Nearest rank on an ascending array: `sorted[ceil(n * p / 100) - 1]`; null when empty. */
function nearestRank(sorted: Float64Array, p: number): number | null {
  const n = sorted.length;
  if (n === 0) return null;
  const rank = Math.max(1, Math.ceil((n * p) / 100));
  return sorted[Math.min(rank, n) - 1];
}

/** Sorts a copy and returns `{ n, p05, p50, p95 }`. */
function quantilesOf(values: readonly number[]): Quantiles {
  const sorted = Float64Array.from(values).sort();
  return {
    n: sorted.length,
    p05: nearestRank(sorted, 5),
    p50: nearestRank(sorted, 50),
    p95: nearestRank(sorted, 95),
  };
}

/** Counts per bin; `edges` are ascending lower bounds and the last bin is open-ended. A value below the first edge lands in bin 0. */
function histogramOf(values: readonly number[], edges: readonly number[]): Histogram {
  const counts = Array.from({ length: edges.length }, () => 0);
  if (edges.length === 0) return { n: 0, counts };
  for (const value of values) {
    let lo = 0;
    let hi = edges.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (edges[mid] <= value) lo = mid;
      else hi = mid - 1;
    }
    counts[lo] += 1;
  }
  return { n: values.length, counts };
}

/** Collects named value columns per group key while a statement is iterated. NULL is skipped per column. */
class ValueScan {
  private readonly byGroup = new Map<string, Map<string, number[]>>();
  private readonly union = new Map<string, number[]>();

  add(group: string, column: string, value: number | null): void {
    if (value === null || !Number.isFinite(value)) return;
    let columns = this.byGroup.get(group);
    if (columns === undefined) {
      columns = new Map();
      this.byGroup.set(group, columns);
    }
    push(columns, column, value);
    push(this.union, column, value);
  }

  groups(): string[] {
    return [...this.byGroup.keys()];
  }

  values(group: string, column: string): number[] {
    return this.byGroup.get(group)?.get(column) ?? [];
  }

  /** Union over all groups: the "all models" series. Never derived from per-group results. */
  all(column: string): number[] {
    return this.union.get(column) ?? [];
  }
}

function push(map: Map<string, number[]>, key: string, value: number): void {
  const list = map.get(key);
  if (list === undefined) map.set(key, [value]);
  else list.push(value);
}

const FAIL_PHASES = ['queued', 'slot', 'prepare', 'prefill', 'decode'] as const;
const ALL_MODELS = '*';

type Row = Record<string, unknown>;
type Args = Array<number | string>;

function run(statement: StatementSync, args: Args): Row[] {
  return statement.all(...args) as Row[];
}

function strOrNull(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

/** Output tokens after the first of a row with a decode rate: the tokens behind {@link DECODE_WALL_SQL}. */
const DECODE_TOKENS_SQL = 'CASE WHEN decode_tps > 0 AND output_tokens > 1 THEN output_tokens - 1 END';
/** The rows {@link PREFILL_TPS_SQL} rates. */
const PREFILL_RATED_SQL = `(${PREFILL_RATE_MS_SQL}) > 0 AND prefill_tokens >= ${String(PREFILL_MIN_TOKENS)}`;

/** Σ decode tokens and Σ decode ms of ok rows, for a `filter` on top. */
function decodeSumSql(filter: string, prefix: string): string {
  const ok = `outcome = 'ok'${filter === '' ? '' : ` AND ${filter}`}`;
  return `SUM(CASE WHEN ${ok} THEN COALESCE(${DECODE_TOKENS_SQL}, 0) ELSE 0 END) AS ${prefix}Tokens,
  SUM(CASE WHEN ${ok} THEN COALESCE(${DECODE_WALL_SQL}, 0) ELSE 0 END) AS ${prefix}Ms`;
}

/** Aggregate columns of {@link MetricsTotals}; every outcome counts. */
const TOTALS_SELECT = `
  ${decodeSumSql('', 'decodeRated')},
  SUM(CASE WHEN outcome = 'ok' AND ${PREFILL_RATED_SQL} THEN prefill_tokens ELSE 0 END) AS prefillRatedTokens,
  SUM(CASE WHEN outcome = 'ok' AND ${PREFILL_RATED_SQL} THEN ${PREFILL_RATE_MS_SQL} ELSE 0 END) AS prefillRatedMs,
  COUNT(*) AS turns,
  SUM(outcome = 'ok') AS ok, SUM(outcome = 'error') AS error, SUM(outcome = 'cancelled') AS cancelled,
  SUM(CASE WHEN outcome = 'ok' AND ${PREFILL_MEASURED_SQL} THEN 1 ELSE 0 END) AS prefillMeasured,
  SUM(${NET_INPUT_SQL}) AS inputTokens, SUM(COALESCE(cached_tokens, 0)) AS cachedTokens,
  SUM(COALESCE(output_tokens, 0)) AS outputTokens, SUM(COALESCE(reasoning_tokens, 0)) AS reasoningTokens,
  SUM(${PHASE_SQL.queue}) AS queueWallMs, SUM(${PHASE_SQL.loadWait}) AS loadWaitWallMs,
  SUM(${PHASE_SQL.resolve}) AS resolveWallMs,
  SUM(${PHASE_SQL.wait}) AS waitWallMs, SUM(${PHASE_SQL.slot}) AS slotWallMs, SUM(${PHASE_SQL.prepare}) AS prepareWallMs,
  SUM(${PHASE_SQL.firstToken}) AS firstTokenWallMs, SUM(${PHASE_SQL.setup}) AS setupWallMs,
  SUM(${PHASE_SQL.prefill}) AS prefillWallMs, SUM(${PHASE_SQL.decode}) AS decodeWallMs,
  SUM(${PHASE_TOTAL_SQL}) AS totalWallMs`;

function emptyTotals(): MetricsTotals {
  return {
    turns: 0,
    ok: 0,
    error: 0,
    cancelled: 0,
    prefillMeasured: 0,
    inputTokens: 0,
    cachedTokens: 0,
    outputTokens: 0,
    reasoningTokens: 0,
    queueWallMs: 0,
    loadWaitWallMs: 0,
    resolveWallMs: 0,
    waitWallMs: 0,
    slotWallMs: 0,
    prepareWallMs: 0,
    firstTokenWallMs: 0,
    setupWallMs: 0,
    prefillWallMs: 0,
    decodeWallMs: 0,
    otherWallMs: 0,
    totalWallMs: 0,
    decodeRatedTokens: 0,
    decodeRatedMs: 0,
    prefillRatedTokens: 0,
    prefillRatedMs: 0,
  };
}

function withOther(t: MetricsTotals): MetricsTotals {
  const parts =
    t.queueWallMs +
    t.loadWaitWallMs +
    t.resolveWallMs +
    t.waitWallMs +
    t.slotWallMs +
    t.prepareWallMs +
    t.firstTokenWallMs +
    t.setupWallMs +
    t.prefillWallMs +
    t.decodeWallMs;
  return { ...t, otherWallMs: Math.max(t.totalWallMs - parts, 0) };
}

function totalsOf(row: Row): MetricsTotals {
  const ms = (value: unknown): number => toNum(value) ?? 0;
  return withOther({
    turns: toInt(row.turns),
    ok: toInt(row.ok),
    error: toInt(row.error),
    cancelled: toInt(row.cancelled),
    prefillMeasured: toInt(row.prefillMeasured),
    inputTokens: toInt(row.inputTokens),
    cachedTokens: toInt(row.cachedTokens),
    outputTokens: toInt(row.outputTokens),
    reasoningTokens: toInt(row.reasoningTokens),
    queueWallMs: ms(row.queueWallMs),
    loadWaitWallMs: ms(row.loadWaitWallMs),
    resolveWallMs: ms(row.resolveWallMs),
    waitWallMs: ms(row.waitWallMs),
    slotWallMs: ms(row.slotWallMs),
    prepareWallMs: ms(row.prepareWallMs),
    firstTokenWallMs: ms(row.firstTokenWallMs),
    setupWallMs: ms(row.setupWallMs),
    prefillWallMs: ms(row.prefillWallMs),
    decodeWallMs: ms(row.decodeWallMs),
    otherWallMs: 0,
    totalWallMs: ms(row.totalWallMs),
    decodeRatedTokens: toInt(row.decodeRatedTokens),
    decodeRatedMs: ms(row.decodeRatedMs),
    prefillRatedTokens: toInt(row.prefillRatedTokens),
    prefillRatedMs: ms(row.prefillRatedMs),
  });
}

function addTotals(a: MetricsTotals, b: MetricsTotals): MetricsTotals {
  const sum = emptyTotals();
  for (const key of Object.keys(sum) as Array<keyof MetricsTotals>) sum[key] = a[key] + b[key];
  return withOther(sum);
}

/** The value columns of one `outcome = 'ok'` scan. */
const SCAN_COLUMNS = `ttft_ms AS ttftMs, ${SETUP_MS_SQL} AS setupMs, ${DECODE_TPS_SQL} AS decodeTps,
  ${PREFILL_TPS_SQL} AS prefillTps,
  ${TOTAL_WALL_SQL} AS totalMs, queue_ms AS queueMs, ${CTX_FILL_SQL} AS ctxFillPct,
  prompt_tokens AS promptTokens, output_tokens AS outputTokens`;

const SCAN_KEYS = [
  'ttftMs',
  'setupMs',
  'decodeTps',
  'prefillTps',
  'totalMs',
  'queueMs',
  'ctxFillPct',
  'promptTokens',
  'outputTokens',
] as const;

function scanInto(scan: ValueScan, group: string, row: Row): void {
  for (const key of SCAN_KEYS) scan.add(group, key, toNum(row[key]));
}

function latencyOf(values: (column: string) => number[]): MetricsLatency {
  return {
    ttftMs: quantilesOf(values('ttftMs')),
    setupMs: quantilesOf(values('setupMs')),
    decodeTps: quantilesOf(values('decodeTps')),
    prefillTps: quantilesOf(values('prefillTps')),
    totalMs: quantilesOf(values('totalMs')),
    queueMs: quantilesOf(values('queueMs')),
    ctxFillPct: quantilesOf(values('ctxFillPct')),
  };
}

interface WindowStats {
  totals: MetricsTotals;
  latency: MetricsLatency;
  models: Array<{ row: Row; totals: MetricsTotals }>;
  scan: ValueScan;
}

function windowStats(sqlite: DatabaseSync, range: MetricsRange, model: string | null): WindowStats {
  const all = traceFilter(range, model);
  const models = run(
    sqlite.prepare(
      `SELECT model_key AS model, MAX(model_type) AS modelType, MAX(ctx_window) AS ctxWindow,
              COUNT(mtp_cycles) AS mtpTurns, MAX(ts) AS lastTs, ${TOTALS_SELECT}
       FROM traces ${all.where} GROUP BY model_key ORDER BY turns DESC, model_key`,
    ),
    all.args,
  ).map((row) => ({ row, totals: totalsOf(row) }));
  let totals = emptyTotals();
  for (const m of models) totals = addTotals(totals, m.totals);

  const ok = traceFilter(range, model, ["outcome = 'ok'"]);
  const scan = new ValueScan();
  const statement = sqlite.prepare(`SELECT model_key AS model, ${SCAN_COLUMNS} FROM traces ${ok.where}`);
  for (const row of statement.iterate(...ok.args) as Iterable<Row>) scanInto(scan, String(row.model), row);
  return { totals, latency: latencyOf((c) => scan.all(c)), models, scan };
}

export function rawMetricsModels(sqlite: DatabaseSync): MetricsModels {
  const rows = sqlite
    .prepare(
      `SELECT model_key AS model, MAX(model_type) AS modelType, MIN(ts) AS firstTs, MAX(ts) AS lastTs,
              COUNT(*) AS turns
       FROM traces GROUP BY model_key ORDER BY firstTs, model_key`,
    )
    .all() as Row[];
  return {
    models: rows.map((row) => ({
      model: String(row.model),
      modelType: strOrNull(row.modelType),
      firstTs: toInt(row.firstTs),
      lastTs: toInt(row.lastTs),
      turns: toInt(row.turns),
    })),
  };
}

export function rawMetricsSummary(sqlite: DatabaseSync, req: ApiRequest): MetricsSummary {
  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const current = windowStats(sqlite, range, model);

  let previous: MetricsSummary['previous'] = null;
  if (range.from !== null && range.to !== null) {
    const prevTo = range.from - 1;
    const prev = windowStats(sqlite, { from: prevTo - (range.to - range.from), to: prevTo }, model);
    previous = { totals: prev.totals, latency: prev.latency };
  }

  const all = traceFilter(range, model);
  const failed = traceFilter(range, model, ["outcome <> 'ok'"]);
  return {
    range,
    model,
    totals: current.totals,
    latency: current.latency,
    previous,
    byModel: current.models.map(({ row, totals }) => {
      const key = String(row.model);
      return {
        model: key,
        modelType: strOrNull(row.modelType),
        ctxWindow: toNum(row.ctxWindow),
        totals,
        latency: latencyOf((c) => current.scan.values(key, c)),
        mtpTurns: toInt(row.mtpTurns),
        lastTs: toInt(row.lastTs),
      };
    }),
    finishReasons: run(
      sqlite.prepare(
        `SELECT COALESCE(finish_reason, 'unknown') AS reason, COUNT(*) AS turns
         FROM traces ${all.where} GROUP BY reason ORDER BY turns DESC, reason`,
      ),
      all.args,
    ).map((row) => ({ reason: String(row.reason), turns: toInt(row.turns) })),
    failures: run(
      sqlite.prepare(
        `SELECT outcome, error_kind AS errorKind, fail_phase AS failPhase, COUNT(*) AS turns
         FROM traces ${failed.where} GROUP BY outcome, error_kind, fail_phase ORDER BY turns DESC`,
      ),
      failed.args,
    ).map((row) => ({
      outcome: row.outcome === 'cancelled' ? 'cancelled' : 'error',
      errorKind: row.errorKind === 'finish_error' || row.errorKind === 'exception' ? row.errorKind : null,
      failPhase: FAIL_PHASES.find((phase) => phase === row.failPhase) ?? null,
      turns: toInt(row.turns),
    })),
    endpoints: run(
      sqlite.prepare(
        `SELECT COALESCE(endpoint, 'unknown') AS endpoint, COALESCE(stream, 0) AS stream, COUNT(*) AS turns
         FROM traces ${all.where} GROUP BY 1, 2 ORDER BY turns DESC`,
      ),
      all.args,
    ).map((row) => ({ endpoint: String(row.endpoint), stream: toInt(row.stream) === 1, turns: toInt(row.turns) })),
    dispatches: run(
      sqlite.prepare(
        `SELECT COALESCE(dispatch, 'unknown') AS dispatch, COUNT(*) AS turns,
                SUM(COALESCE(prompt_tokens, 0)) AS promptTokens, SUM(COALESCE(cached_tokens, 0)) AS cachedTokens
         FROM traces ${all.where} GROUP BY 1 ORDER BY turns DESC`,
      ),
      all.args,
    ).map((row) => ({
      dispatch: String(row.dispatch),
      turns: toInt(row.turns),
      promptTokens: toInt(row.promptTokens),
      cachedTokens: toInt(row.cachedTokens),
    })),
  };
}

/** Group key of a bucketed scan row. */
function pointKey(t: number, model: string): string {
  return `${t}\u0000${model}`;
}

/** Committed tokens per cycle, weighted by cycles; only cycles whose mean is known count. */
const MTP_WEIGHTED_SELECT = `
  SUM(CASE WHEN mtp_mean_accepted IS NOT NULL THEN mtp_mean_accepted * mtp_cycles END) AS mtpAcceptedCycles,
  SUM(CASE WHEN mtp_mean_accepted IS NOT NULL THEN mtp_cycles END) AS mtpCycles,
  COUNT(mtp_cycles) AS mtpTurns`;

function weighted(sum: unknown, weight: unknown): number | null {
  const w = toNum(weight);
  const s = toNum(sum);
  return w !== null && w > 0 && s !== null ? s / w : null;
}

export function rawMetricsTimeseries(sqlite: DatabaseSync, req: ApiRequest): MetricsTimeseries {
  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const bucket = parseBucket(req.query.get('bucket'));
  const groupBy = parseGroupBy(req.query.get('groupBy'));
  const t = bucketSql(bucket);
  const modelCol = groupBy === 'model' ? 'model_key' : `'${ALL_MODELS}'`;

  const all = traceFilter(range, model);
  const rows = run(
    sqlite.prepare(
      `SELECT ${t} AS t, ${modelCol} AS model, ${TOTALS_SELECT}, ${MTP_WEIGHTED_SELECT},
              SUM(COALESCE(cold_hits, 0)) AS coldHits, SUM(COALESCE(cold_misses, 0)) AS coldMisses,
              MAX(concurrency_peak) AS concurrencyPeak
       FROM traces ${all.where} GROUP BY 1, 2 ORDER BY 1, 2`,
    ),
    all.args,
  );

  const ok = traceFilter(range, model, ["outcome = 'ok'"]);
  const scan = new ValueScan();
  const statement = sqlite.prepare(`SELECT ${t} AS t, ${modelCol} AS model, ${SCAN_COLUMNS} FROM traces ${ok.where}`);
  for (const row of statement.iterate(...ok.args) as Iterable<Row>) {
    scanInto(scan, pointKey(toInt(row.t), String(row.model)), row);
  }

  return {
    range,
    bucket,
    groupBy,
    points: rows.map((row) => {
      const key = pointKey(toInt(row.t), String(row.model));
      return {
        t: toInt(row.t),
        model: String(row.model),
        totals: totalsOf(row),
        ttftMs: quantilesOf(scan.values(key, 'ttftMs')),
        decodeTps: quantilesOf(scan.values(key, 'decodeTps')),
        prefillTps: quantilesOf(scan.values(key, 'prefillTps')),
        totalMs: quantilesOf(scan.values(key, 'totalMs')),
        mtpMeanAccepted: weighted(row.mtpAcceptedCycles, row.mtpCycles),
        mtpTurns: toInt(row.mtpTurns),
        coldHits: toInt(row.coldHits),
        coldMisses: toInt(row.coldMisses),
        concurrencyPeak: toNum(row.concurrencyPeak),
      };
    }),
  };
}

export function rawMetricsDistributions(sqlite: DatabaseSync, req: ApiRequest): MetricsDistributions {
  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const groupBy = parseGroupBy(req.query.get('groupBy'));
  const ok = traceFilter(range, model, ["outcome = 'ok'"]);
  const modelCol = groupBy === 'model' ? 'model_key' : `'${ALL_MODELS}'`;
  const scan = new ValueScan();
  const statement = sqlite.prepare(
    `SELECT ${modelCol} AS model, ${SCAN_COLUMNS} FROM traces ${ok.where} ORDER BY model`,
  );
  for (const row of statement.iterate(...ok.args) as Iterable<Row>) scanInto(scan, String(row.model), row);
  const metrics = Object.keys(HISTOGRAM_EDGES) as DistributionMetric[];
  return {
    range,
    groupBy,
    edges: HISTOGRAM_EDGES,
    series: scan.groups().map((group) => {
      const series = { model: group } as { model: string } & Record<DistributionMetric, Histogram>;
      for (const metric of metrics) series[metric] = histogramOf(scan.values(group, metric), HISTOGRAM_EDGES[metric]);
      return series;
    }),
  };
}

export function rawMetricsSpeculative(sqlite: DatabaseSync, req: ApiRequest): MetricsSpeculative {
  const range = parseRange(req.query);
  const model = parseModel(req.query);
  const bucket = parseBucket(req.query.get('bucket'));
  const all = traceFilter(range, model);
  const ok = traceFilter(range, model, ["outcome = 'ok'"]);

  const perModel = run(
    sqlite.prepare(
      `SELECT model_key AS model, COUNT(*) AS turns,
              SUM(outcome = 'ok' AND mtp_cycles IS NOT NULL) AS mtpTurns,
              SUM(CASE WHEN outcome = 'ok' THEN mtp_cycles END) AS cycles,
              SUM(CASE WHEN outcome = 'ok' AND mtp_mean_accepted IS NOT NULL THEN mtp_mean_accepted * mtp_cycles END) AS acc,
              SUM(CASE WHEN outcome = 'ok' AND mtp_mean_accepted IS NOT NULL THEN mtp_cycles END) AS accW,
              SUM(CASE WHEN outcome = 'ok' AND mtp_mean_drafts IS NOT NULL THEN mtp_mean_drafts * mtp_cycles END) AS drafts,
              SUM(CASE WHEN outcome = 'ok' AND mtp_mean_drafts IS NOT NULL THEN mtp_cycles END) AS draftsW,
              SUM(CASE WHEN outcome = 'ok' AND mtp_mean_depth IS NOT NULL THEN mtp_mean_depth * mtp_cycles END) AS depth,
              SUM(CASE WHEN outcome = 'ok' AND mtp_mean_depth IS NOT NULL THEN mtp_cycles END) AS depthW,
              ${decodeSumSql('mtp_cycles IS NOT NULL', 'decodeWith')},
              ${decodeSumSql('mtp_cycles IS NULL', 'decodeWithout')}
       FROM traces ${all.where} GROUP BY model_key ORDER BY model_key`,
    ),
    all.args,
  );

  const byPos = new Map<string, Array<{ sum: number; cycles: number }>>();
  const posRows = sqlite.prepare(
    `SELECT model_key AS model, mtp_cycles AS cycles, mtp_accept_by_pos AS byPos FROM traces
     ${traceFilter(range, model, ["outcome = 'ok'", 'mtp_accept_by_pos IS NOT NULL']).where}`,
  );
  for (const row of posRows.iterate(...ok.args) as Iterable<Row>) {
    const weight = toNum(row.cycles);
    if (weight === null || weight <= 0 || typeof row.byPos !== 'string') continue;
    let rates: unknown;
    try {
      rates = JSON.parse(row.byPos);
    } catch {
      continue;
    }
    if (!Array.isArray(rates)) continue;
    const key = String(row.model);
    let acc = byPos.get(key);
    if (acc === undefined) {
      acc = [];
      byPos.set(key, acc);
    }
    for (let pos = 0; pos < rates.length; pos++) {
      const rate = toNum(rates[pos]);
      if (rate === null) continue;
      acc[pos] ??= { sum: 0, cycles: 0 };
      acc[pos].sum += rate * weight;
      acc[pos].cycles += weight;
    }
  }

  const tps = new ValueScan();
  const tpsRows = sqlite.prepare(
    `SELECT model_key AS model, mtp_cycles IS NOT NULL AS mtp, ${DECODE_TPS_SQL} AS decodeTps FROM traces ${ok.where}`,
  );
  for (const row of tpsRows.iterate(...ok.args) as Iterable<Row>) {
    tps.add(String(row.model), toInt(row.mtp) === 1 ? 'with' : 'without', toNum(row.decodeTps));
  }

  const trend = run(
    sqlite.prepare(
      `SELECT ${bucketSql(bucket)} AS t, model_key AS model, ${MTP_WEIGHTED_SELECT}
       FROM traces ${ok.where} GROUP BY 1, 2 ORDER BY 1, 2`,
    ),
    ok.args,
  );

  return {
    range,
    models: perModel.map((row) => {
      const key = String(row.model);
      const positions = byPos.get(key) ?? [];
      const acceptByPos: Array<{ pos: number; rate: number; cycles: number }> = [];
      for (let pos = 0; pos < positions.length; pos++) {
        const p = positions[pos];
        if (p !== undefined && p.cycles > 0) acceptByPos.push({ pos, rate: p.sum / p.cycles, cycles: p.cycles });
      }
      return {
        model: key,
        turns: toInt(row.turns),
        mtpTurns: toInt(row.mtpTurns),
        cycles: toInt(row.cycles),
        meanAccepted: weighted(row.acc, row.accW),
        meanDrafts: weighted(row.drafts, row.draftsW),
        meanDepth: weighted(row.depth, row.depthW),
        acceptByPos,
        decodeTpsWithMtp: quantilesOf(tps.values(key, 'with')),
        decodeTpsWithoutMtp: quantilesOf(tps.values(key, 'without')),
        decodeWith: { tokens: toInt(row.decodeWithTokens), ms: toNum(row.decodeWithMs) ?? 0 },
        decodeWithout: { tokens: toInt(row.decodeWithoutTokens), ms: toNum(row.decodeWithoutMs) ?? 0 },
      };
    }),
    trend: trend.map((row) => ({
      t: toInt(row.t),
      model: String(row.model),
      meanAccepted: weighted(row.mtpAcceptedCycles, row.mtpCycles),
      mtpTurns: toInt(row.mtpTurns),
    })),
  };
}

const DAY_SQL = `strftime('%Y-%m-%d', ts / 1000, 'unixepoch', 'localtime')`;

// With exactly one aggregate MAX() in the select list (the MAX inside
// NET_INPUT_SQL is the two-argument scalar one), SQLite takes the bare column
// `ts` from the row that holds the maximum, so `longestTs` belongs to
// `longestMs`. Error and cancelled rows count in the sums and never in it.
const DAYS_SQL = `SELECT ${DAY_SQL} AS day,
       COUNT(*) AS turns,
       SUM(COALESCE(cached_tokens, 0)) AS cached,
       SUM(${NET_INPUT_SQL}) AS input,
       SUM(COALESCE(output_tokens, 0)) AS output,
       SUM(COALESCE(reasoning_tokens, 0)) AS reasoning,
       MAX(CASE WHEN outcome = 'ok' THEN duration_ms END) AS longestMs,
       ts AS longestTs
FROM traces WHERE ts > 0 GROUP BY 1`;

/** Days with rows, as the token activity rules take them. */
export function rawTokenDays(sqlite: DatabaseSync): TokenDay[] {
  const days: TokenDay[] = [];
  for (const row of sqlite.prepare(DAYS_SQL).all()) {
    if (typeof row.day !== 'string') continue;
    const [cached, input, output] = [toInt(row.cached), toInt(row.input), toInt(row.output)];
    const longestMs = toNum(row.longestMs);
    days.push({
      day: row.day,
      tokens: cached + input + output,
      cached,
      input,
      output,
      reasoning: toInt(row.reasoning),
      turns: toInt(row.turns),
      longestMs,
      longestTs: longestMs === null ? null : toNum(row.longestTs),
    });
  }
  return days;
}

const COLD_SUMS = [
  ['enqueued', 'cold_enqueued'],
  ['queueDrops', 'cold_queue_drops'],
  ['evictions', 'cold_evictions'],
  ['corruptions', 'cold_corruptions'],
  ['writeErrors', 'cold_write_errors'],
  ['restoreDeclines', 'cold_restore_declines'],
  ['sidecarCaptureReached', 'cold_sidecar_capture_reached'],
  ['sidecarChainEmpty', 'cold_sidecar_chain_empty'],
  ['sidecarBoundarySkips', 'cold_sidecar_boundary_skips'],
  ['sidecarAlreadyPersisted', 'cold_sidecar_already_persisted'],
  ['sidecarEnqueued', 'cold_sidecar_enqueued'],
  ['sidecarQueueDrops', 'cold_sidecar_queue_drops'],
  ['sidecarInstalled', 'cold_sidecar_installed'],
] as const;
const COLD_MAXIMA = [
  ['corruptionsTotal', 'cold_corruptions_total'],
  ['queueDropsTotal', 'cold_queue_drops_total'],
  ['writeErrorsTotal', 'cold_write_errors_total'],
] as const;

/** The trace numbers of `GET /api/cache` since `since`, for the shown cache and its state tier folders. */
export function rawCacheNumbers(
  sqlite: DatabaseSync,
  since: number,
  scopeRoot: string,
  stateRoots: readonly string[],
): { trend: Row[]; health: Row; scope: Record<string, unknown>; tiers: Array<{ trend: Row[]; health: Row }> } {
  const one = (sql: string, ...args: Args): Row => ({ ...(sqlite.prepare(sql).get(...args) as Row) });
  const trend = (root: string): Row[] =>
    run(
      sqlite.prepare(
        `SELECT ${bucketSql('day')} AS t, COALESCE(SUM(cold_hits), 0) AS hits, COALESCE(SUM(cold_misses), 0) AS misses,
                COALESCE(SUM(cold_bytes_written), 0) AS bytesWritten,
                COALESCE(SUM(cold_bytes_restored), 0) AS bytesRestored
         FROM traces WHERE ts >= ? AND cold_root = ? GROUP BY t ORDER BY t`,
      ),
      [since, root],
    ).map((row) => ({ ...row }));
  const counters = [
    ...COLD_SUMS.map(([name, column]) => `COALESCE(SUM(${column}), 0) AS ${name}`),
    ...COLD_MAXIMA.map(([name, column]) => `COALESCE(MAX(${column}), 0) AS ${name}`),
  ].join(', ');
  const health = (root: string): Row =>
    one(`SELECT ${counters} FROM traces WHERE ts >= ? AND cold_root = ?`, since, root);
  const lookups = (where: string, ...args: Args): Row =>
    one(
      `SELECT COUNT(*) AS turns, COALESCE(SUM(cold_hits), 0) AS hits, COALESCE(SUM(cold_misses), 0) AS misses
       FROM traces WHERE ts >= ? AND outcome = 'ok' AND ${where}`,
      since,
      ...args,
    );
  const isState = `cold_root IN (${stateRoots.map(() => '?').join(', ')})`;
  const unrooted = one(`SELECT ${counters} FROM traces WHERE ts >= ? AND cold_root IS NULL`, since);
  const ok = one(
    `SELECT COUNT(CASE WHEN state_tier IS NULL AND cold_enabled = 0 THEN 1
                       WHEN state_tier IN ('temp', 'off') THEN 1 END) AS disabledTurns,
            COUNT(CASE WHEN state_tier IS NULL AND cold_enabled IS NOT NULL AND cold_enabled <> 0 THEN 1
                       WHEN state_tier = 'persistent' THEN 1 END) AS enabledTurns,
            COALESCE(SUM(CASE WHEN cold_root IS NULL THEN cold_sidecar_capture_reached END), 0)
              AS unrootedSidecarCaptures
     FROM traces WHERE ts >= ? AND outcome = 'ok'`,
    since,
  );
  const faults = [
    'writeErrors',
    'writeErrorsTotal',
    'corruptions',
    'corruptionsTotal',
    'queueDrops',
    'queueDropsTotal',
  ];
  return {
    trend: trend(scopeRoot),
    health: health(scopeRoot),
    scope: {
      legacy: lookups('cold_root IS NULL AND cold_enabled IS NULL'),
      otherRoots: lookups(`cold_root <> ? AND NOT (${isState})`, scopeRoot, ...stateRoots),
      stateTiers: lookups(isState, ...stateRoots),
      unattributed: lookups(
        `cold_root IS NULL AND cold_enabled IS NOT NULL
         AND (cold_enabled <> 0 OR COALESCE(cold_hits, 0) > 0 OR COALESCE(cold_misses, 0) > 0)`,
      ),
      ...ok,
      unrootedFaults: Object.fromEntries(faults.map((name) => [name, unrooted[name]])),
    },
    tiers: stateRoots.map((root) => ({ trend: trend(root), health: health(root) })),
  };
}
