/**
 * `GET /api/metrics/token-activity`: tokens per local day over all stored
 * history, plus the lifetime stats. One read of the totals, then the pure rules
 * in `token-activity-rules.ts`.
 */

import type { TurnCell } from '../../trace-totals/cells.js';
import { readTurns, LOCAL_DAY_SPAN, type Buckets } from '../../trace-totals/read.js';
import type { WorkerApiContext } from '../context.js';
import { localDayText, tokenActivity, type TokenActivity, type TokenDay } from '../token-activity-rules.js';

export type { TokenActivity, TokenDay } from '../token-activity-rules.js';

// 'localtime' is the worker process's zone, the same zone `localDayText` reads
// for `today`, and the zone `bucketSql('day')` buckets by. The day is a text and
// not a bucket start: in a zone whose clock changes at midnight, a day's first
// moment can read as the day before.
const LOCAL_DAYS: Buckets = {
  sql: (column) => `strftime('%Y-%m-%d', ${column} / 1000, 'unixepoch', 'localtime')`,
  widest: LOCAL_DAY_SPAN,
};

function dayOf(day: string, cells: readonly TurnCell[]): TokenDay {
  const found: TokenDay = {
    day,
    tokens: 0,
    cached: 0,
    input: 0,
    output: 0,
    reasoning: 0,
    turns: 0,
    longestMs: null,
    longestTs: null,
  };
  for (const cell of cells) {
    found.cached += cell.sum('cachedTokens');
    found.input += cell.sum('inputTokens');
    found.output += cell.sum('outputTokens');
    found.reasoning += cell.sum('reasoningTokens');
    found.turns += cell.sum('turns');
    if (cell.longest !== null && (found.longestMs === null || cell.longest.ms >= found.longestMs)) {
      found.longestMs = cell.longest.ms;
      found.longestTs = cell.longest.ts;
    }
  }
  found.tokens = found.cached + found.input + found.output;
  return found;
}

export function handleTokenActivity(ctx: WorkerApiContext): TokenActivity {
  const today = localDayText(Date.now());
  const days = new Map<string, TurnCell[]>();
  // A record without a time has `ts` 0 and belongs to no day.
  for (const { t, cell } of readTurns(ctx.dash.sqlite, {
    range: { from: 1, to: null },
    model: null,
    buckets: LOCAL_DAYS,
  })) {
    if (typeof t !== 'string') continue;
    const cells = days.get(t);
    if (cells === undefined) days.set(t, [cell]);
    else cells.push(cell);
  }
  return tokenActivity(
    [...days].map(([day, cells]) => dayOf(day, cells)),
    today,
  );
}
