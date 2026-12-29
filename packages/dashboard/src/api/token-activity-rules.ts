/**
 * The rules of `GET /api/metrics/token-activity`, as pure functions over local
 * day texts (`YYYY-MM-DD`). All date math runs on day numbers (days since
 * 1970-01-01, from `Date.UTC`), so a DST change can never shift a day.
 */

/** One local day that has at least one trace row. */
export interface TokenDay {
  /** Local date, `YYYY-MM-DD` (SQLite 'localtime', the zone of the worker process). */
  day: string;
  /** cached + input + output. */
  tokens: number;
  cached: number;
  /** Prompt tokens net of the cached prefix (`netInput` in `turn-math.ts`). */
  input: number;
  /** Includes `reasoning`. */
  output: number;
  reasoning: number;
  /** Every outcome. */
  turns: number;
  /** Longest ok turn of the day, ms; null when the day has no ok turn with a duration. */
  longestMs: number | null;
  /** `ts` (end of dispatch, epoch ms) of that turn. */
  longestTs: number | null;
}

export interface TokenActivity {
  /** The worker's local date when it answered. */
  today: string;
  /** Oldest local day with a trace row; null when there are no rows. */
  firstDay: string | null;
  /** `start` is the Monday 52 weeks before the Monday of this week. */
  grid: { start: string; weeks: 53; weekStart: 'monday' };
  /** Days from `grid.start` through `today` that have rows, oldest first. A day that is not listed has 0 tokens. */
  days: TokenDay[];
  /** Tokens of all days before `grid.start`: the start value of the cumulative view. */
  before: number;
  stats: {
    lifetime: { tokens: number; turns: number; activeDays: number };
    peak: { day: string; tokens: number } | null;
    longestTurn: { ms: number; ts: number; day: string } | null;
    longestStreak: { days: number; from: string; to: string } | null;
    /** `days` is 0 when neither today nor yesterday has tokens. */
    currentStreak: { days: number; activeToday: boolean };
    /** Newest day with tokens > 0. */
    lastActiveDay: string | null;
  };
}

const DAY_MS = 86_400_000;
const GRID_WEEKS = 53;

function allDigits(text: string): boolean {
  if (text.length === 0) return false;
  for (const char of text) if (char < '0' || char > '9') return false;
  return true;
}

function pad(value: number, width: number): string {
  return String(value).padStart(width, '0');
}

function ymd(year: number, month: number, day: number): string {
  return `${pad(year, 4)}-${pad(month, 2)}-${pad(day, 2)}`;
}

/** Day number of a `YYYY-MM-DD` text, or null when the text is not a real date in that form. */
export function dayNumber(text: string): number | null {
  const parts = text.split('-');
  if (parts.length !== 3) return null;
  const [year, month, day] = parts;
  if (year.length !== 4 || month.length !== 2 || day.length !== 2) return null;
  if (!allDigits(year) || !allDigits(month) || !allDigits(day)) return null;
  const n = Date.UTC(Number(year), Number(month) - 1, Number(day)) / DAY_MS;
  // `Date.UTC` rolls 02-30 over to 03-02 and maps years 0-99 to 1900-1999.
  return dayText(n) === text ? n : null;
}

/** `YYYY-MM-DD` of a day number. */
export function dayText(n: number): string {
  const date = new Date(n * DAY_MS);
  return ymd(date.getUTCFullYear(), date.getUTCMonth() + 1, date.getUTCDate());
}

/** Local date of an epoch ms, in the zone SQLite's 'localtime' uses (the process zone). */
export function localDayText(ms: number): string {
  const date = new Date(ms);
  return ymd(date.getFullYear(), date.getMonth() + 1, date.getDate());
}

/** 0 for Monday through 6 for Sunday. Day 0 (1970-01-01) was a Thursday. */
function weekdayFromMonday(n: number): number {
  return (((n + 3) % 7) + 7) % 7;
}

/** Monday of the week holding `today`, minus 364 days: the first cell of a 53-week grid. */
export function gridStart(today: number): number {
  return today - weekdayFromMonday(today) - 7 * (GRID_WEEKS - 1);
}

/** Longest run of consecutive active days; the newest run wins a tie. `active` is ascending. */
export function longestStreak(active: readonly number[]): { days: number; from: number; to: number } | null {
  let best: { days: number; from: number; to: number } | null = null;
  let from = 0;
  for (let i = 0; i < active.length; i += 1) {
    if (i === 0 || active[i] !== active[i - 1] + 1) from = active[i];
    const days = active[i] - from + 1;
    if (best === null || days >= best.days) best = { days, from, to: active[i] };
  }
  return best;
}

/** The run that ends today; when today is not active, the run that ends yesterday; else 0. */
export function currentStreak(active: ReadonlySet<number>, today: number): { days: number; activeToday: boolean } {
  const activeToday = active.has(today);
  let day = activeToday ? today : today - 1;
  let days = 0;
  while (active.has(day)) {
    days += 1;
    day -= 1;
  }
  return { days, activeToday };
}

/**
 * The response from every day that has rows (oldest first) and the local
 * `today`. Days after today (a clock that was once set ahead) are left out of
 * everything until their day comes, so `before` plus the listed days always
 * add up to the lifetime total.
 */
export function tokenActivity(all: readonly TokenDay[], today: string): TokenActivity {
  const todayN = dayNumber(today);
  if (todayN === null) throw new Error(`today is not a YYYY-MM-DD date: ${today}`);
  const startN = gridStart(todayN);

  const known: Array<{ n: number; row: TokenDay }> = [];
  for (const row of all) {
    const n = dayNumber(row.day);
    if (n !== null && n <= todayN) known.push({ n, row });
  }
  known.sort((a, b) => a.n - b.n);

  const days: TokenDay[] = [];
  const active: number[] = [];
  let before = 0;
  let tokens = 0;
  let turns = 0;
  let peak: { day: string; tokens: number } | null = null;
  let longestTurn: { ms: number; ts: number; day: string } | null = null;
  for (const { n, row } of known) {
    tokens += row.tokens;
    turns += row.turns;
    if (n < startN) before += row.tokens;
    else days.push(row);
    if (row.tokens > 0) {
      active.push(n);
      if (peak === null || row.tokens >= peak.tokens) peak = { day: row.day, tokens: row.tokens };
    }
    if (row.longestMs !== null && row.longestTs !== null) {
      if (longestTurn === null || row.longestMs >= longestTurn.ms) {
        longestTurn = { ms: row.longestMs, ts: row.longestTs, day: row.day };
      }
    }
  }

  const longest = longestStreak(active);
  return {
    today,
    firstDay: known.length > 0 ? known[0].row.day : null,
    grid: { start: dayText(startN), weeks: GRID_WEEKS, weekStart: 'monday' },
    days,
    before,
    stats: {
      lifetime: { tokens, turns, activeDays: active.length },
      peak,
      longestTurn,
      longestStreak:
        longest === null ? null : { days: longest.days, from: dayText(longest.from), to: dayText(longest.to) },
      currentStreak: currentStreak(new Set(active), todayN),
      lastActiveDay: active.length > 0 ? dayText(active[active.length - 1]) : null,
    },
  };
}
