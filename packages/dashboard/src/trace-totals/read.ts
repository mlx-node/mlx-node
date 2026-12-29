/**
 * The one way a handler reads many trace rows: the totals of the whole slots in its range, plus raw rows for what the
 * totals do not hold (an end that is not on a slot, and rows not folded yet). The raw rows go through the same cells, so
 * the answer is complete at every moment of the first fill.
 */

import type { DatabaseSync } from 'node:sqlite';

import { bucketSql, type MetricsBucket, type MetricsRange } from '../api/sql.js';
import type { ColdCell, StoredRow, Trace, TurnCell } from './cells.js';
import {
  COLD,
  FAILURES_TABLE,
  foldedId,
  pendingRows,
  SLOT_MS,
  SPANS,
  STATE_TABLE,
  statement,
  TRACES_SQL,
  transaction,
  TURNS,
  type AnyCell,
  type Kind,
} from './store.js';

/** A bucket start in epoch ms, or the text of a local day; null when a time is past what SQLite's dates take. */
export type BucketKey = number | string | null;

/** Groups by time. */
export interface Buckets {
  /** The bucket of an epoch-ms column. */
  sql: (column: string) => string;
  /** The widest span to look for: one that often lies in a single bucket. */
  widest: number;
}

/** 4 hours. A stored day is a UTC day, so in most time zones none lies in one local day. */
export const LOCAL_DAY_SPAN = 48;

/** The buckets of `bucketSql`. */
export function metricsBuckets(bucket: MetricsBucket): Buckets {
  return {
    sql: (column) => bucketSql(bucket, column),
    widest: { '5m': 1, hour: 12, day: LOCAL_DAY_SPAN }[bucket],
  };
}

export interface Group<C> {
  t: BucketKey;
  /** The model, or the cache root (`NO_ROOT` for rows without one). */
  subject: string;
  cell: C;
}

export interface TurnQuery {
  range: MetricsRange;
  /** Exact `model_key`; null for all. */
  model: string | null;
  /** Null for one group over the whole range. */
  buckets: Buckets | null;
  /** The large columns a caller reads. The rest is always there. */
  parts?: { labels?: true; positions?: true; bins?: true };
}

/** Turns of the range by bucket and model, in no order. */
export function readTurns(sqlite: DatabaseSync, { range, model, buckets, parts = {} }: TurnQuery): Group<TurnCell>[] {
  const columns = TURNS.columns.map((column) => {
    const large = column === 'labels' || column === 'positions' || column === 'bins';
    return large && parts[column] !== true ? 'NULL' : column;
  });
  return readGroups(sqlite, TURNS, columns, range, model, buckets);
}

/** Cold tier numbers of the range by bucket and cache root, in no order. */
export function readColdTier(
  sqlite: DatabaseSync,
  range: MetricsRange,
  buckets: Buckets | null,
): Array<Group<ColdCell>> {
  return readGroups(sqlite, COLD, COLD.columns, range, null, buckets);
}

/** The bucket of a slot. All of a slot lies in one bucket, so its start decides. */
function slotKeys(sqlite: DatabaseSync, buckets: Buckets | null): (slot: number) => BucketKey {
  if (buckets === null) return () => 0;
  const query = statement(sqlite, `SELECT ${buckets.sql('CAST(?1 AS INTEGER)')}`);
  const known = new Map<number, BucketKey>();
  return (slot) => {
    let key = known.get(slot);
    if (key === undefined) {
      const [value] = query.get(slot * SLOT_MS) as unknown as StoredRow;
      key = typeof value === 'number' || typeof value === 'string' ? value : null;
      known.set(slot, key);
    }
    return key;
  };
}

function readGroups<C extends AnyCell>(
  sqlite: DatabaseSync,
  kind: Kind<C>,
  columns: readonly string[],
  range: MetricsRange,
  subject: string | null,
  buckets: Buckets | null,
): Array<Group<C>> {
  const groups = new Map<string, Group<C>>();
  const keyOf = slotKeys(sqlite, buckets);
  const cellOf = (slot: number, of: string): C => {
    const t = keyOf(slot);
    const key = `${String(t)}\u0000${of}`;
    let group = groups.get(key);
    if (group === undefined) groups.set(key, (group = { t, subject: of, cell: kind.make() }));
    return group.cell;
  };
  const subjectArgs = subject === null ? [] : [subject];

  const raw = (where: string, ...args: number[]): void => {
    const rows = statement(sqlite, `${TRACES_SQL} ${where}`).iterate(...args) as Iterable<unknown>;
    for (const trace of rows as Iterable<Trace>) {
      const of = kind.subjectOf(trace);
      if (subject === null || of === subject) cellOf(Math.floor(trace.ts / SLOT_MS), of).addTrace(trace);
    }
  };
  const storedSql = `SELECT slot, ${kind.subject}, ${columns.join(', ')} FROM ${kind.table}
    WHERE span = ? AND slot >= ? AND slot < ?${subject === null ? '' : ` AND ${kind.subject} = ?`}`;
  const stored = (span: number, lo: number, hi: number): void => {
    for (const row of statement(sqlite, storedSql).all(span, lo, hi, ...subjectArgs) as unknown as StoredRow[]) {
      cellOf((row[0] as number) * span, row[1] as string).addStored(row, 2);
    }
  };
  const slotsSql = `SELECT DISTINCT slot FROM ${kind.table} WHERE span = ? AND slot >= ? AND slot < ? ORDER BY slot`;

  /** Everything in the slots `[lo, hi)`, from the widest spans that lie in it and in one bucket. */
  const slots = (level: number, lo: number, hi: number): void => {
    if (lo >= hi) return;
    const span = SPANS[level];
    if (level === 0) {
      stored(span, lo, hi);
      return;
    }
    const a = Math.ceil(lo / span);
    const b = Math.floor(hi / span);
    if (a >= b) {
      slots(level - 1, lo, hi);
      return;
    }
    slots(level - 1, lo, a * span);
    let run = a;
    if (buckets !== null) {
      for (const [slot] of statement(sqlite, slotsSql).all(span, a, b) as unknown as number[][]) {
        if (keyOf(slot * span) === keyOf(slot * span + span - 1)) continue;
        if (run < slot) stored(span, run, slot);
        slots(level - 1, slot * span, (slot + 1) * span);
        run = slot + 1;
      }
    }
    if (run < b) stored(span, run, b);
    slots(level - 1, b * span, hi);
  };

  // One transaction: another process may fold rows, or delete them, between two statements.
  transaction(sqlite, 'BEGIN', () => {
    const from = range.from ?? -Infinity;
    const to = range.to ?? Infinity;
    // Both bounds are inclusive, so a slot is whole when its last millisecond is at or before `to`.
    const first = Math.ceil(from / SLOT_MS);
    const end = Math.floor((Math.floor(to) + 1) / SLOT_MS);
    if (first >= end) {
      raw('ts >= ? AND ts <= ?', from, to);
      return;
    }
    if (from < first * SLOT_MS) raw('ts >= ? AND ts < ?', from, first * SLOT_MS);
    if (to < Infinity) raw('ts >= ? AND ts <= ?', end * SLOT_MS, to);
    if (pendingRows(sqlite) > 0) {
      // `+` keeps SQLite off the index on `ts`: it would walk the whole range to find the few rows past the mark.
      raw('id > ? AND +ts >= ? AND +ts < ?', foldedId(sqlite), first * SLOT_MS, end * SLOT_MS);
    }
    slots(buckets === null ? SPANS.length - 1 : SPANS.indexOf(buckets.widest), first, end);
  });
  return [...groups.values()];
}

export interface FailureQuery {
  outcome: 'error' | 'cancelled';
  range: MetricsRange;
  /** Exact `model_key`; null for all. */
  model: string | null;
  /** Only turns after this one in the list; null for the first page. */
  before: { ts: number; traceId: string } | null;
  limit: number;
}

/**
 * The `traces` ids of the newest turns with one outcome, in the order of the turns list (`ts`, then `trace_id`, both
 * descending). Failures are rare, so finding a page of them in `traces` can mean going over every row of the range.
 */
export function readFailedIds(sqlite: DatabaseSync, { outcome, range, model, before, limit }: FailureQuery): number[] {
  const where = ['outcome = ?'];
  const args: Array<string | number> = [outcome];
  const add = (condition: string, ...values: Array<string | number>): void => {
    where.push(condition);
    args.push(...values);
  };
  if (model !== null) add('model_key = ?', model);
  if (range.from !== null) add('ts >= ?', range.from);
  if (range.to !== null) add('ts <= ?', range.to);
  if (before !== null) add('(ts, trace_id) < (?, ?)', before.ts, before.traceId);
  const newest = 'ORDER BY ts DESC, trace_id DESC LIMIT ?';
  // NOT INDEXED leaves the row id: the few rows past the mark, instead of a walk over the range by its index on `ts`.
  const rows = statement(
    sqlite,
    `SELECT id FROM (
       SELECT * FROM (SELECT id, ts, trace_id FROM ${FAILURES_TABLE} WHERE ${where.join(' AND ')} ${newest})
       UNION ALL
       SELECT * FROM (
         SELECT id, ts, trace_id FROM traces NOT INDEXED
         WHERE id > (SELECT folded_id FROM ${STATE_TABLE}) AND ${where.join(' AND ')} ${newest}
       )
     ) ${newest}`,
  ).all(...args, limit, ...args, limit, limit) as unknown as number[][];
  return rows.map(([id]) => id);
}
