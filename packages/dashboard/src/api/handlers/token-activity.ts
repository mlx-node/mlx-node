/**
 * `GET /api/metrics/token-activity`: tokens per local day over all stored
 * history, plus the lifetime stats. One grouped scan, then the pure rules in
 * `token-activity-rules.ts`.
 */

import type { DatabaseSync } from 'node:sqlite';

import type { DashboardDb } from '../../db/open.js';
import type { WorkerApiContext } from '../context.js';
import { toInt, toNum } from '../context.js';
import { NET_INPUT_SQL } from '../sql.js';
import { localDayText, tokenActivity, type TokenActivity, type TokenDay } from '../token-activity-rules.js';

export type { TokenActivity, TokenDay } from '../token-activity-rules.js';

// 'localtime' is the worker process's zone, the same zone `localDayText` reads
// for `today`, and the zone `bucketSql('day')` buckets by.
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
FROM traces WHERE ts > 0 AND id > ? AND id <= ? GROUP BY 1`;

interface DayParts {
  turns: number;
  cached: number;
  input: number;
  output: number;
  reasoning: number;
  longest: { ms: number; ts: number } | null;
}

/**
 * Per-day totals of every row up to `lastId`. A full scan takes about half a
 * second at a million rows, so the totals stay in worker memory and a call
 * folds in only the rows with a larger id. `id` is AUTOINCREMENT, so a new row
 * always gets a larger id, whatever its `ts`. Trace rows are inserted and
 * deleted but never updated, so a row count below `rows` plus the new ids
 * means a delete, and the memo starts over.
 */
interface Memo {
  zone: string;
  lastId: number;
  rows: number;
  days: Map<string, DayParts>;
}

const memos = new WeakMap<DashboardDb, Memo>();

function scalar(sqlite: DatabaseSync, sql: string, ...args: number[]): number {
  return toInt(sqlite.prepare(sql).get(...args)?.n);
}

function fold(sqlite: DatabaseSync, days: Map<string, DayParts>, afterId: number, lastId: number): void {
  for (const row of sqlite.prepare(DAYS_SQL).all(afterId, lastId)) {
    // NULL when `ts` is past the range SQLite's date functions accept.
    if (typeof row.day !== 'string') continue;
    const ms = toNum(row.longestMs);
    const ts = toNum(row.longestTs);
    const longest = ms !== null && ts !== null ? { ms, ts } : null;
    const held = days.get(row.day);
    if (held === undefined) {
      days.set(row.day, {
        turns: toInt(row.turns),
        cached: toInt(row.cached),
        input: toInt(row.input),
        output: toInt(row.output),
        reasoning: toInt(row.reasoning),
        longest,
      });
      continue;
    }
    held.turns += toInt(row.turns);
    held.cached += toInt(row.cached);
    held.input += toInt(row.input);
    held.output += toInt(row.output);
    held.reasoning += toInt(row.reasoning);
    if (longest !== null && (held.longest === null || longest.ms >= held.longest.ms)) held.longest = longest;
  }
}

function dayTotals(dash: DashboardDb): Map<string, DayParts> {
  const { sqlite } = dash;
  const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  const lastId = scalar(sqlite, 'SELECT MAX(id) AS n FROM traces');
  const rows = scalar(sqlite, 'SELECT COUNT(*) AS n FROM traces');
  let memo = memos.get(dash);
  if (memo !== undefined) {
    const added = scalar(sqlite, 'SELECT COUNT(*) AS n FROM traces WHERE id > ?', memo.lastId);
    if (memo.zone !== zone || rows !== memo.rows + added) memo = undefined;
  }
  if (memo === undefined) {
    memo = { zone, lastId: 0, rows: 0, days: new Map() };
    memos.set(dash, memo);
  }
  if (lastId > memo.lastId) {
    fold(sqlite, memo.days, memo.lastId, lastId);
    memo.lastId = lastId;
  }
  memo.rows = rows;
  return memo.days;
}

export function handleTokenActivity(ctx: WorkerApiContext): TokenActivity {
  const today = localDayText(Date.now());
  const days: TokenDay[] = [];
  for (const [day, part] of dayTotals(ctx.dash)) {
    days.push({
      day,
      tokens: part.cached + part.input + part.output,
      cached: part.cached,
      input: part.input,
      output: part.output,
      reasoning: part.reasoning,
      turns: part.turns,
      longestMs: part.longest?.ms ?? null,
      longestTs: part.longest?.ts ?? null,
    });
  }
  return tokenActivity(days, today);
}
