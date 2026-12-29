/**
 * The two kinds of totals and what they add up: turns by model, and the cold tier by cache root.
 *
 * Every number is one {@link Field}: its value in a trace and how two values become one. The same cell takes raw rows
 * and stored rows, so a total cannot differ from what the raw rows say.
 */

import {
  ctxFillPct,
  netInput,
  phaseTimes,
  prefillTps,
  ratedDecode,
  ratedPrefill,
  setupMs,
  totalMs,
  type PhaseTimes,
} from '../api/turn-math.js';
import { BIN_METRICS, BinLog, type BinMetric } from './bins.js';

/** The `traces` columns the totals read, by the name a {@link Trace} has for them. */
const NUMBERS = {
  ts: 'ts',
  ttftMs: 'ttft_ms',
  prefillMs: 'prefill_ms',
  ownPrefillMs: 'own_prefill_ms',
  prefillTokens: 'prefill_tokens',
  decodeTps: 'decode_tps',
  durationMs: 'duration_ms',
  queueMs: 'queue_ms',
  loadWaitMs: 'load_wait_ms',
  resolveMs: 'resolve_ms',
  preDispatchMs: 'pre_dispatch_ms',
  waitMs: 'wait_ms',
  slotMs: 'slot_ms',
  prepareMs: 'prepare_ms',
  promptTokens: 'prompt_tokens',
  cachedTokens: 'cached_tokens',
  outputTokens: 'output_tokens',
  reasoningTokens: 'reasoning_tokens',
  ctxWindow: 'ctx_window',
  stream: 'stream',
  concurrencyPeak: 'concurrency_peak',
  mtpCycles: 'mtp_cycles',
  mtpMeanAccepted: 'mtp_mean_accepted',
  mtpMeanDrafts: 'mtp_mean_drafts',
  mtpMeanDepth: 'mtp_mean_depth',
  coldEnabled: 'cold_enabled',
  coldHits: 'cold_hits',
  coldMisses: 'cold_misses',
  coldBytesWritten: 'cold_bytes_written',
  coldBytesRestored: 'cold_bytes_restored',
  coldEnqueued: 'cold_enqueued',
  coldQueueDrops: 'cold_queue_drops',
  coldEvictions: 'cold_evictions',
  coldCorruptions: 'cold_corruptions',
  coldCorruptionsTotal: 'cold_corruptions_total',
  coldQueueDropsTotal: 'cold_queue_drops_total',
  coldWriteErrors: 'cold_write_errors',
  coldWriteErrorsTotal: 'cold_write_errors_total',
  coldRestoreDeclines: 'cold_restore_declines',
  coldSidecarCaptureReached: 'cold_sidecar_capture_reached',
  coldSidecarChainEmpty: 'cold_sidecar_chain_empty',
  coldSidecarBoundarySkips: 'cold_sidecar_boundary_skips',
  coldSidecarAlreadyPersisted: 'cold_sidecar_already_persisted',
  coldSidecarEnqueued: 'cold_sidecar_enqueued',
  coldSidecarQueueDrops: 'cold_sidecar_queue_drops',
  coldSidecarInstalled: 'cold_sidecar_installed',
} as const;
const TEXTS = {
  modelKey: 'model_key',
  file: 'source_file',
  model: 'model',
  modelId: 'model_id',
  modelType: 'model_type',
  outcome: 'outcome',
  errorKind: 'error_kind',
  failPhase: 'fail_phase',
  finishReason: 'finish_reason',
  endpoint: 'endpoint',
  dispatch: 'dispatch',
  mtpAcceptByPos: 'mtp_accept_by_pos',
  coldRoot: 'cold_root',
  stateTier: 'state_tier',
} as const;

/** One `traces` row as the totals read it. */
export type Trace = { [K in Exclude<keyof typeof NUMBERS, 'ts'>]: number | null } & {
  [K in Exclude<keyof typeof TEXTS, 'modelKey' | 'outcome'>]: string | null;
} & { ts: number; modelKey: string; outcome: string };

/** The columns of a {@link Trace}. An integer past 2^53 makes `node:sqlite` throw, and one such row would stop the totals for good: hence the casts. */
export const TRACE_COLUMNS = [
  ...Object.entries(NUMBERS).map(([name, column]) => `CAST(${column} AS REAL) AS ${name}`),
  ...Object.entries(TEXTS).map(([name, column]) => `${column} AS ${name}`),
].join(', ');

/** A row of a totals table, as an array. */
export type StoredRow = unknown[];

interface Field<T> {
  /** Null adds nothing. */
  of: (trace: T) => number | null;
  how: 'sum' | 'max' | 'min';
}

/** A trace and what follows from it, worked out once. */
interface Turn {
  trace: Trace;
  ok: boolean;
  phases: PhaseTimes;
  prefill: { tokens: number; ms: number } | null;
  decode: { tokens: number; ms: number } | null;
}

const sum = <T>(of: Field<T>['of']): Field<T> => ({ of, how: 'sum' });
const max = <T>(of: Field<T>['of']): Field<T> => ({ of, how: 'max' });
const min = <T>(of: Field<T>['of']): Field<T> => ({ of, how: 'min' });
const flag = (value: boolean): number => (value ? 1 : 0);
/** Null when either is missing. */
const times = (mean: number | null, cycles: number | null): number | null =>
  mean === null || cycles === null ? null : mean * cycles;
/** The cycles behind a known mean. */
const known = (mean: number | null, cycles: number | null): number | null => (mean === null ? null : cycles);

/** Σ mean × cycles and Σ cycles of the rows whose mean is known: their quotient is the mean per cycle. */
const TURN_FIELDS = {
  turns: sum(() => 1),
  ok: sum(({ ok }) => flag(ok)),
  error: sum(({ trace }) => flag(trace.outcome === 'error')),
  cancelled: sum(({ trace }) => flag(trace.outcome === 'cancelled')),
  prefillMeasured: sum(({ ok, phases }) => flag(ok && phases.measured)),
  inputTokens: sum(({ trace }) => netInput(trace)),
  cachedTokens: sum(({ trace }) => trace.cachedTokens),
  outputTokens: sum(({ trace }) => trace.outputTokens),
  reasoningTokens: sum(({ trace }) => trace.reasoningTokens),
  queueWallMs: sum(({ phases }) => phases.queue),
  loadWaitWallMs: sum(({ phases }) => phases.loadWait),
  resolveWallMs: sum(({ phases }) => phases.resolve),
  waitWallMs: sum(({ phases }) => phases.wait),
  slotWallMs: sum(({ phases }) => phases.slot),
  prepareWallMs: sum(({ phases }) => phases.prepare),
  firstTokenWallMs: sum(({ phases }) => phases.firstToken),
  setupWallMs: sum(({ phases }) => phases.setup),
  prefillWallMs: sum(({ phases }) => phases.prefill),
  decodeWallMs: sum(({ phases }) => phases.decode),
  totalWallMs: sum(({ phases }) => phases.total),
  prefillRatedTokens: sum(({ ok, prefill }) => (ok ? (prefill?.tokens ?? null) : null)),
  prefillRatedMs: sum(({ ok, prefill }) => (ok ? (prefill?.ms ?? null) : null)),
  decodeMtpTokens: sum(({ ok, trace, decode }) => (ok && trace.mtpCycles !== null ? (decode?.tokens ?? null) : null)),
  decodeMtpMs: sum(({ ok, trace, decode }) => (ok && trace.mtpCycles !== null ? (decode?.ms ?? null) : null)),
  decodePlainTokens: sum(({ ok, trace, decode }) => (ok && trace.mtpCycles === null ? (decode?.tokens ?? null) : null)),
  decodePlainMs: sum(({ ok, trace, decode }) => (ok && trace.mtpCycles === null ? (decode?.ms ?? null) : null)),
  mtpTurns: sum(({ trace }) => flag(trace.mtpCycles !== null)),
  mtpAccepted: sum(({ trace }) => times(trace.mtpMeanAccepted, trace.mtpCycles)),
  mtpAcceptedCycles: sum(({ trace }) => known(trace.mtpMeanAccepted, trace.mtpCycles)),
  okMtpTurns: sum(({ ok, trace }) => flag(ok && trace.mtpCycles !== null)),
  okMtpCycles: sum(({ ok, trace }) => (ok ? trace.mtpCycles : null)),
  okMtpAccepted: sum(({ ok, trace }) => (ok ? times(trace.mtpMeanAccepted, trace.mtpCycles) : null)),
  okMtpAcceptedCycles: sum(({ ok, trace }) => (ok ? known(trace.mtpMeanAccepted, trace.mtpCycles) : null)),
  okMtpDrafts: sum(({ ok, trace }) => (ok ? times(trace.mtpMeanDrafts, trace.mtpCycles) : null)),
  okMtpDraftsCycles: sum(({ ok, trace }) => (ok ? known(trace.mtpMeanDrafts, trace.mtpCycles) : null)),
  okMtpDepth: sum(({ ok, trace }) => (ok ? times(trace.mtpMeanDepth, trace.mtpCycles) : null)),
  okMtpDepthCycles: sum(({ ok, trace }) => (ok ? known(trace.mtpMeanDepth, trace.mtpCycles) : null)),
  coldHits: sum(({ trace }) => trace.coldHits),
  coldMisses: sum(({ trace }) => trace.coldMisses),
  concurrencyPeak: max(({ trace }) => trace.concurrencyPeak),
  ctxWindow: max(({ trace }) => trace.ctxWindow),
  firstTs: min(({ trace }) => trace.ts),
  lastTs: max(({ trace }) => trace.ts),
} satisfies Record<string, Field<Turn>>;
export type TurnField = keyof typeof TURN_FIELDS;

const ok = (trace: Trace): boolean => trace.outcome === 'ok';
const legacy = (trace: Trace): boolean => ok(trace) && trace.coldRoot === null && trace.coldEnabled === null;
/** The tier was on, or did something, but the row names no root. */
const unattributed = (trace: Trace): boolean =>
  ok(trace) &&
  trace.coldRoot === null &&
  trace.coldEnabled !== null &&
  (trace.coldEnabled !== 0 || (trace.coldHits ?? 0) > 0 || (trace.coldMisses ?? 0) > 0);

/** `*Total` counters restart with each process, so they reduce with MAX; everything else is per turn and adds up. */
const COLD_FIELDS = {
  hits: sum((trace) => trace.coldHits),
  misses: sum((trace) => trace.coldMisses),
  bytesWritten: sum((trace) => trace.coldBytesWritten),
  bytesRestored: sum((trace) => trace.coldBytesRestored),
  enqueued: sum((trace) => trace.coldEnqueued),
  queueDrops: sum((trace) => trace.coldQueueDrops),
  evictions: sum((trace) => trace.coldEvictions),
  corruptions: sum((trace) => trace.coldCorruptions),
  corruptionsTotal: max((trace) => trace.coldCorruptionsTotal),
  queueDropsTotal: max((trace) => trace.coldQueueDropsTotal),
  writeErrors: sum((trace) => trace.coldWriteErrors),
  writeErrorsTotal: max((trace) => trace.coldWriteErrorsTotal),
  restoreDeclines: sum((trace) => trace.coldRestoreDeclines),
  sidecarCaptureReached: sum((trace) => trace.coldSidecarCaptureReached),
  sidecarChainEmpty: sum((trace) => trace.coldSidecarChainEmpty),
  sidecarBoundarySkips: sum((trace) => trace.coldSidecarBoundarySkips),
  sidecarAlreadyPersisted: sum((trace) => trace.coldSidecarAlreadyPersisted),
  sidecarEnqueued: sum((trace) => trace.coldSidecarEnqueued),
  sidecarQueueDrops: sum((trace) => trace.coldSidecarQueueDrops),
  sidecarInstalled: sum((trace) => trace.coldSidecarInstalled),
  okTurns: sum((trace) => flag(ok(trace))),
  okHits: sum((trace) => (ok(trace) ? trace.coldHits : null)),
  okMisses: sum((trace) => (ok(trace) ? trace.coldMisses : null)),
  okSidecarCaptures: sum((trace) => (ok(trace) ? trace.coldSidecarCaptureReached : null)),
  legacyTurns: sum((trace) => flag(legacy(trace))),
  legacyHits: sum((trace) => (legacy(trace) ? trace.coldHits : null)),
  legacyMisses: sum((trace) => (legacy(trace) ? trace.coldMisses : null)),
  unattributedTurns: sum((trace) => flag(unattributed(trace))),
  unattributedHits: sum((trace) => (unattributed(trace) ? trace.coldHits : null)),
  unattributedMisses: sum((trace) => (unattributed(trace) ? trace.coldMisses : null)),
  disabledTurns: sum((trace) =>
    flag(
      ok(trace) &&
        (trace.stateTier === null ? trace.coldEnabled === 0 : trace.stateTier === 'temp' || trace.stateTier === 'off'),
    ),
  ),
  enabledTurns: sum((trace) =>
    flag(
      ok(trace) &&
        (trace.stateTier === null
          ? trace.coldEnabled !== null && trace.coldEnabled !== 0
          : trace.stateTier === 'persistent'),
    ),
  ),
} satisfies Record<string, Field<Trace>>;
export type ColdField = keyof typeof COLD_FIELDS;

const START: Record<Field<never>['how'], number> = { sum: 0, max: -Infinity, min: Infinity };

/** The numbers of one group, one per field. */
class Numbers<T> {
  private readonly fields: ReadonlyArray<Field<T>>;
  private readonly values: Float64Array;

  constructor(fields: ReadonlyArray<Field<T>>) {
    this.fields = fields;
    this.values = Float64Array.from(fields, (field) => START[field.how]);
  }

  addTrace(trace: T): void {
    for (let i = 0; i < this.fields.length; i++) {
      const value = this.fields[i].of(trace);
      if (value !== null) this.put(i, value);
    }
  }

  /** Adds the columns from `at`, in field order. */
  addStored(row: StoredRow, at: number): void {
    for (let i = 0; i < this.fields.length; i++) {
      const value = row[at + i];
      if (typeof value === 'number') this.put(i, value);
    }
  }

  add(other: Numbers<T>): void {
    for (let i = 0; i < this.fields.length; i++) this.put(i, other.values[i]);
  }

  private put(i: number, value: number): void {
    switch (this.fields[i].how) {
      case 'sum':
        this.values[i] += value;
        break;
      case 'max':
        if (value > this.values[i]) this.values[i] = value;
        break;
      case 'min':
        if (value < this.values[i]) this.values[i] = value;
        break;
    }
  }

  /** Null for a maximum or minimum of no values. */
  at(i: number): number | null {
    return Number.isFinite(this.values[i]) ? this.values[i] : null;
  }

  stored(): Array<number | null> {
    return Array.from(this.values, (_, i) => this.at(i));
  }
}

const indexesOf = <K extends string>(fields: Record<K, unknown>): Record<K, number> =>
  Object.fromEntries(Object.keys(fields).map((name, i) => [name, i])) as Record<K, number>;
const columnsOf = (fields: object): string =>
  Object.keys(fields)
    .map((name) => `${name} REAL`)
    .join(', ');

const TURN_LIST: ReadonlyArray<Field<Turn>> = Object.values(TURN_FIELDS);
const TURN_INDEX = indexesOf(TURN_FIELDS);
const COLD_LIST: ReadonlyArray<Field<Trace>> = Object.values(COLD_FIELDS);
const COLD_INDEX = indexesOf(COLD_FIELDS);

const BIN_INDEX = indexesOf(Object.fromEntries(BIN_METRICS.map((name) => [name, 0])) as Record<BinMetric, number>);

/** Turns, prompt tokens and cached tokens of one label. */
type LabelCount = [turns: number, promptTokens: number, cachedTokens: number];
/** What a label counts; its parts follow, joined by `|`. Only the finish reason is free text, and it is the last part. */
export type LabelKind = 'finish' | 'failure' | 'endpoint' | 'dispatch';

export interface LabelTotal {
  /** The text after the kind. */
  label: string;
  turns: number;
  promptTokens: number;
  cachedTokens: number;
}

/** One kind of label over several cells: most turns first, then by text. */
export function labelTotals(cells: readonly TurnCell[], kind: LabelKind): LabelTotal[] {
  const found = new Map<string, LabelTotal>();
  for (const cell of cells) {
    for (const [key, [turns, promptTokens, cachedTokens]] of cell.labels) {
      if (!key.startsWith(`${kind}|`)) continue;
      const label = key.slice(kind.length + 1);
      const held = found.get(label);
      if (held === undefined) found.set(label, { label, turns, promptTokens, cachedTokens });
      else {
        held.turns += turns;
        held.promptTokens += promptTokens;
        held.cachedTokens += cachedTokens;
      }
    }
  }
  return [...found.values()].sort((a, b) => b.turns - a.turns || (a.label < b.label ? -1 : 1));
}

/** Turns of one model in one group. */
export class TurnCell {
  private readonly numbers = new Numbers(TURN_LIST);
  readonly labels = new Map<string, LabelCount>();
  /** Σ rate × cycles and Σ cycles of each draft position, flat. */
  private readonly positions: number[] = [];
  readonly bins = new BinLog();
  modelType: string | null = null;
  /** The longest ok turn and its end; the newest one of equal length. */
  longest: { ms: number; ts: number } | null = null;

  /** The columns of {@link stored}, in its order. */
  static readonly columns = [
    ...Object.keys(TURN_FIELDS),
    'modelType',
    'longestMs',
    'longestTs',
    'labels',
    'positions',
    'bins',
  ];
  static readonly ddl = `${columnsOf(TURN_FIELDS)}, modelType TEXT, longestMs REAL, longestTs REAL, labels TEXT NOT NULL, positions TEXT, bins BLOB NOT NULL`;

  /** 0 when nothing was added. */
  sum(field: TurnField): number {
    return this.numbers.at(TURN_INDEX[field]) ?? 0;
  }

  /** Null when no row had a value. */
  limit(field: 'concurrencyPeak' | 'ctxWindow' | 'firstTs' | 'lastTs'): number | null {
    return this.numbers.at(TURN_INDEX[field]);
  }

  acceptByPos(): Array<{ pos: number; rate: number; cycles: number }> {
    const found: Array<{ pos: number; rate: number; cycles: number }> = [];
    for (let at = 0; at < this.positions.length; at += 2) {
      const cycles = this.positions[at + 1];
      if (cycles > 0) found.push({ pos: at / 2, rate: this.positions[at] / cycles, cycles });
    }
    return found;
  }

  addTrace(trace: Trace): void {
    const phases = phaseTimes(trace);
    const decode = ratedDecode(trace);
    this.numbers.addTrace({ trace, ok: ok(trace), phases, prefill: ratedPrefill(trace), decode });
    this.addModelType(trace.modelType);
    this.label(`finish|${trace.finishReason ?? 'unknown'}`, 1, 0, 0);
    this.label(`endpoint|${trace.endpoint ?? 'unknown'}|${String(trace.stream ?? 0)}`, 1, 0, 0);
    this.label(`dispatch|${trace.dispatch ?? 'unknown'}`, 1, trace.promptTokens ?? 0, trace.cachedTokens ?? 0);
    if (!ok(trace)) {
      this.label(`failure|${trace.outcome}|${trace.errorKind ?? ''}|${trace.failPhase ?? ''}`, 1, 0, 0);
      return;
    }
    this.addLongest(trace.durationMs, trace.ts);
    const { mtpCycles } = trace;
    if (trace.mtpAcceptByPos !== null && mtpCycles !== null && mtpCycles > 0) {
      this.addRates(trace.mtpAcceptByPos, mtpCycles);
    }
    this.bin('ttftMs', trace.ttftMs);
    this.bin('setupMs', setupMs(trace, phases));
    this.bin(mtpCycles === null ? 'decodeTpsPlain' : 'decodeTpsMtp', decode === null ? null : trace.decodeTps);
    this.bin('prefillTps', prefillTps(trace));
    this.bin('totalMs', totalMs(trace));
    this.bin('queueMs', trace.queueMs);
    this.bin('ctxFillPct', ctxFillPct(trace));
    this.bin('promptTokens', trace.promptTokens);
    this.bin('outputTokens', trace.outputTokens);
  }

  addStored(row: StoredRow, at: number): void {
    this.numbers.addStored(row, at);
    at += TURN_LIST.length;
    const [modelType, longestMs, longestTs, labels, positions, bins] = row.slice(at, at + 6);
    this.addModelType(modelType);
    this.addLongest(longestMs, longestTs);
    if (typeof labels === 'string') {
      for (const [key, count] of Object.entries(JSON.parse(labels) as Record<string, LabelCount>)) {
        this.label(key, ...count);
      }
    }
    if (typeof positions === 'string') this.addPositions(JSON.parse(positions) as number[]);
    if (bins instanceof Uint8Array) this.bins.addStored(bins);
  }

  add(other: TurnCell): void {
    this.numbers.add(other.numbers);
    this.addModelType(other.modelType);
    if (other.longest !== null) this.addLongest(other.longest.ms, other.longest.ts);
    for (const [key, count] of other.labels) this.label(key, ...count);
    this.addPositions(other.positions);
    this.bins.addLog(other.bins);
  }

  stored(): Array<number | string | Uint8Array | null> {
    return [
      ...this.numbers.stored(),
      this.modelType,
      this.longest?.ms ?? null,
      this.longest?.ts ?? null,
      JSON.stringify(Object.fromEntries(this.labels)),
      this.positions.length > 0 ? JSON.stringify(this.positions) : null,
      this.bins.encode(),
    ];
  }

  private bin(metric: BinMetric, value: number | null): void {
    if (value !== null) this.bins.add(BIN_INDEX[metric], value);
  }

  private label(key: string, turns: number, promptTokens: number, cachedTokens: number): void {
    const held = this.labels.get(key);
    if (held === undefined) {
      this.labels.set(key, [turns, promptTokens, cachedTokens]);
      return;
    }
    held[0] += turns;
    held[1] += promptTokens;
    held[2] += cachedTokens;
  }

  private addModelType(type: unknown): void {
    if (typeof type === 'string' && (this.modelType === null || type > this.modelType)) this.modelType = type;
  }

  private addLongest(ms: unknown, ts: unknown): void {
    if (typeof ms !== 'number' || typeof ts !== 'number') return;
    if (this.longest === null || ms > this.longest.ms || (ms === this.longest.ms && ts > this.longest.ts)) {
      this.longest = { ms, ts };
    }
  }

  private addRates(text: string, cycles: number): void {
    let rates: unknown;
    try {
      rates = JSON.parse(text);
    } catch {
      return;
    }
    if (!Array.isArray(rates)) return;
    const pairs: number[] = [];
    for (const rate of rates as unknown[]) {
      if (typeof rate === 'number') pairs.push(rate * cycles, cycles);
      else pairs.push(0, 0);
    }
    this.addPositions(pairs);
  }

  private addPositions(pairs: readonly number[]): void {
    for (let i = 0; i < pairs.length; i++) this.positions[i] = (this.positions[i] ?? 0) + pairs[i];
  }
}

const nonEmpty = (text: string | null): string | null => (text === '' ? null : text);

/** Cold tier numbers of the turns that ran against one cache root. */
export class ColdCell {
  private readonly numbers = new Numbers(COLD_LIST);
  /** The newest row, and the model it names. */
  latest: { ts: number; model: string | null } | null = null;

  /** The columns of {@link stored}, in its order. */
  static readonly columns = [...Object.keys(COLD_FIELDS), 'latestTs', 'latestModel'];
  static readonly ddl = `${columnsOf(COLD_FIELDS)}, latestTs REAL, latestModel TEXT`;

  /** A sum or a maximum; 0 when no row had a value. */
  value(field: ColdField): number {
    return this.numbers.at(COLD_INDEX[field]) ?? 0;
  }

  addTrace(trace: Trace): void {
    this.numbers.addTrace(trace);
    this.addLatest(trace.ts, nonEmpty(trace.modelId) ?? nonEmpty(trace.model));
  }

  addStored(row: StoredRow, at: number): void {
    this.numbers.addStored(row, at);
    const [ts, model] = row.slice(at + COLD_LIST.length);
    this.addLatest(ts, typeof model === 'string' ? model : null);
  }

  add(other: ColdCell): void {
    this.numbers.add(other.numbers);
    if (other.latest !== null) this.addLatest(other.latest.ts, other.latest.model);
  }

  stored(): Array<number | string | null> {
    return [...this.numbers.stored(), this.latest?.ts ?? null, this.latest?.model ?? null];
  }

  private addLatest(ts: unknown, model: string | null): void {
    if (typeof ts === 'number' && (this.latest === null || ts > this.latest.ts)) this.latest = { ts, model };
  }
}
