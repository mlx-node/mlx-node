/**
 * The token activity grid as data: the route's answer turned into cells, the three layers, readouts, sentences and the
 * table. No React. Every date is a local day number (days since 1970-01-01 of its `YYYY-MM-DD` text), so week and
 * streak math never meets a DST hour.
 */

import type {
  ReadoutPart,
  ReadoutRow,
  TerrainReadoutProps,
} from '../components/arc-x/activity-terrain/activity-terrain';
import type {
  TerrainCell,
  TerrainKind,
  TerrainLayer,
  TerrainTick,
} from '../components/arc-x/activity-terrain/terrain-grid';
import { fill } from './chat-strings';
import {
  formatClock,
  formatCount,
  formatDay,
  formatDayLong,
  formatDuration,
  formatDurationParts,
  formatNumber,
  formatPercent,
} from './format';
import { TOKEN_ACTIVITY as S } from './token-activity-strings';
import type { TokenActivity, TokenDay } from './types';

export type TokenView = 'daily' | 'weekly' | 'cumulative';

export const TOKEN_VIEWS: readonly TokenView[] = ['daily', 'weekly', 'cumulative'];

export const GRID_ROWS = 7;

const DAY_MS = 86_400_000;
/** The grid's first, partial month gets a label only when the next month's label is at least this many columns away. */
const FIRST_TICK_GAP = 3;

const DATE_YEAR = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
const DATE_FULL = new Intl.DateTimeFormat('en-US', { weekday: 'long', month: 'long', day: 'numeric', year: 'numeric' });
const DATE_WEEKDAY = new Intl.DateTimeFormat('en-US', { weekday: 'long', month: 'long', day: 'numeric' });
const DATE_MONTH_YEAR = new Intl.DateTimeFormat('en-US', { month: 'long', day: 'numeric', year: 'numeric' });

/** `YYYY-MM-DD` as a day number, or null when the text is not a date. */
export function dayNumber(text: string): number | null {
  const parts = text.split('-');
  if (parts.length !== 3) return null;
  const [y, m, d] = parts.map((part) => (part.length === 0 ? Number.NaN : Number(part)));
  if (!Number.isInteger(y) || !Number.isInteger(m) || !Number.isInteger(d)) return null;
  return Date.UTC(y, m - 1, d) / DAY_MS;
}

/** The `YYYY-MM-DD` text of a day number. */
export function dayText(day: number): string {
  const date = new Date(day * DAY_MS);
  const pad = (n: number): string => (n < 10 ? `0${String(n)}` : String(n));
  return `${String(date.getUTCFullYear())}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())}`;
}

/** Local noon of that day, for the local-time formatters of `format.ts`. */
function localMs(day: number): number {
  const date = new Date(day * DAY_MS);
  return new Date(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate(), 12).getTime();
}

function yearOf(day: number): number {
  return new Date(day * DAY_MS).getUTCFullYear();
}

function dateOfMonth(day: number): number {
  return new Date(day * DAY_MS).getUTCDate();
}

function count(n: number, one: string, other: string, format: (n: number) => string = formatNumber): string {
  return `${format(n)} ${n === 1 ? one : other}`;
}

/** One Mon to Sun column of the grid. */
export interface TokenWeek {
  tokens: number;
  cached: number;
  input: number;
  output: number;
  turns: number;
  /** Days with tokens. */
  active: number;
  /** Recorded days (value cells). */
  tracked: number;
  longestMs: number | null;
}

export interface TokenModel {
  cols: number;
  rows: number;
  /** Day numbers: the grid's Monday, today, the first recorded day. */
  start: number;
  today: number;
  first: number | null;
  /** This year, from the worker's today: dates of another year carry theirs. */
  year: number;
  kinds: TerrainKind[];
  /** The record of each cell; null for a day without rows and for every cell that is not `value`. */
  records: (TokenDay | null)[];
  /** Tokens of each `value` cell (0 for the others). */
  tokens: number[];
  /** Lifetime running total through each `value` cell. */
  running: number[];
  weeks: TokenWeek[];
  layers: Record<TokenView, TerrainLayer>;
  rowLabels: readonly (readonly [string, string])[];
  colTicks: TerrainTick[];
  todayCell: TerrainCell;
  lifetime: number;
  /** Inside the grid. */
  range: { tokens: number; activeDays: number; activeWeeks: number; peak: number; busiest: number };
}

function emptyWeek(): TokenWeek {
  return { tokens: 0, cached: 0, input: 0, output: 0, turns: 0, active: 0, tracked: 0, longestMs: null };
}

/** The route's answer as a grid of `weeks` columns, Monday to Sunday down each one. */
export function buildTokenModel(data: TokenActivity): TokenModel {
  const cols = data.grid.weeks;
  const rows = GRID_ROWS;
  const total = cols * rows;
  const today = dayNumber(data.today) ?? 0;
  const start = dayNumber(data.grid.start) ?? today - (cols - 1) * 7;
  const first = data.firstDay === null ? null : dayNumber(data.firstDay);
  const byDay = new Map<number, TokenDay>();
  for (const day of data.days) {
    const n = dayNumber(day.day);
    if (n !== null) byDay.set(n, day);
  }

  const kinds: TerrainKind[] = [];
  const records: (TokenDay | null)[] = [];
  const tokens: number[] = [];
  const running: number[] = Array.from({ length: total }, () => 0);
  const weeks: TokenWeek[] = Array.from({ length: cols }, emptyWeek);
  for (let i = 0; i < total; i += 1) {
    const row = Math.floor(i / cols);
    const col = i % cols;
    const n = start + col * 7 + row;
    const kind: TerrainKind = n > today ? 'off' : first === null || n < first ? 'empty' : 'value';
    const record = kind === 'value' ? (byDay.get(n) ?? null) : null;
    kinds.push(kind);
    records.push(record);
    tokens.push(record?.tokens ?? 0);
    if (kind !== 'value') continue;
    const week = weeks[col];
    week.tracked += 1;
    if (record === null) continue;
    week.tokens += record.tokens;
    week.cached += record.cached;
    week.input += record.input;
    week.output += record.output;
    week.turns += record.turns;
    if (record.tokens > 0) week.active += 1;
    if (record.longestMs !== null) week.longestMs = Math.max(week.longestMs ?? 0, record.longestMs);
  }

  // Time order is column by column, Monday to Sunday.
  let carry = data.before;
  for (let col = 0; col < cols; col += 1) {
    for (let row = 0; row < rows; row += 1) {
      const i = row * cols + col;
      if (kinds[i] !== 'value') continue;
      carry += tokens[i];
      running[i] = carry;
    }
  }
  const lifetime = Math.max(data.stats.lifetime.tokens, carry);

  let rangeTokens = 0;
  let activeDays = 0;
  let maxDay = 0;
  let peak = -1;
  for (let col = 0; col < cols; col += 1) {
    for (let row = 0; row < rows; row += 1) {
      const i = row * cols + col;
      const v = tokens[i];
      rangeTokens += v;
      if (v > 0) activeDays += 1;
      if (v > 0 && v >= maxDay) {
        maxDay = v;
        peak = i;
      }
    }
  }
  let maxWeek = 0;
  let busiest = -1;
  let activeWeeks = 0;
  weeks.forEach((week, col) => {
    if (week.tokens > 0) activeWeeks += 1;
    if (week.tokens > 0 && week.tokens >= maxWeek) {
      maxWeek = week.tokens;
      busiest = col;
    }
  });

  const key = `${data.today}|${String(lifetime)}|${String(rangeTokens)}|${String(data.days.length)}`;
  const daily: number[] = [];
  const dailyTint: number[] = [];
  const weekly: number[] = [];
  const weeklyTint: number[] = [];
  const cumulative: number[] = [];
  const cumulativeTint: number[] = [];
  for (let i = 0; i < total; i += 1) {
    const v = tokens[i];
    const w = weeks[i % cols].tokens;
    const c = running[i];
    const value = kinds[i] === 'value';
    daily.push(value && maxDay > 0 ? v / maxDay : 0);
    dailyTint.push(value && v > 0 ? 0.4 + 0.6 * Math.sqrt(v / maxDay) : 0);
    weekly.push(value && maxWeek > 0 ? w / maxWeek : 0);
    weeklyTint.push(value && w > 0 ? 0.4 + 0.6 * Math.sqrt(w / maxWeek) : 0);
    cumulative.push(value && lifetime > 0 ? c / lifetime : 0);
    cumulativeTint.push(value && c > 0 ? 0.4 + 0.6 * (c / lifetime) : 0);
  }

  return {
    cols,
    rows,
    start,
    today,
    first,
    year: yearOf(today),
    kinds,
    records,
    tokens,
    running,
    weeks,
    layers: {
      daily: { key: `daily|${key}`, height: daily, tint: dailyTint, unit: 'cell' },
      weekly: { key: `weekly|${key}`, height: weekly, tint: weeklyTint, unit: 'column' },
      cumulative: { key: `cumulative|${key}`, height: cumulative, tint: cumulativeTint, unit: 'cell' },
    },
    rowLabels: S.weekdays,
    colTicks: monthTicks(start, today, cols),
    todayCell: cellOfNumber(start, today),
    lifetime,
    range: { tokens: rangeTokens, activeDays, activeWeeks, peak, busiest },
  };
}

function cellOfNumber(start: number, day: number): TerrainCell {
  const offset = day - start;
  return { row: ((offset % 7) + 7) % 7, col: Math.floor(offset / 7) };
}

/** A tick on the column that holds the 1st of each month up to today; the grid's first month only with room to its next. */
function monthTicks(start: number, today: number, cols: number): TerrainTick[] {
  const ticks: TerrainTick[] = [];
  for (let col = 0; col < cols; col += 1) {
    for (let row = 0; row < GRID_ROWS; row += 1) {
      const n = start + col * 7 + row;
      if (n > today || dateOfMonth(n) !== 1) continue;
      const [text, short] = S.months[new Date(n * DAY_MS).getUTCMonth()];
      ticks.push({ col, text, short });
    }
  }
  if (ticks[0]?.col !== 0 && (ticks[0] === undefined || ticks[0].col >= FIRST_TICK_GAP)) {
    const [text, short] = S.months[new Date(start * DAY_MS).getUTCMonth()];
    ticks.unshift({ col: 0, text, short });
  }
  return ticks;
}

export function dayOf(model: TokenModel, cell: TerrainCell): number {
  return model.start + cell.col * 7 + cell.row;
}

/** The cell of a `YYYY-MM-DD` day, or null outside the grid's days up to today. */
export function cellOfDay(model: TokenModel, text: string | null): TerrainCell | null {
  const n = text === null ? null : dayNumber(text);
  if (n === null || n < model.start || n > model.today) return null;
  return cellOfNumber(model.start, n);
}

export function dayTextOf(model: TokenModel, cell: TerrainCell): string {
  return dayText(dayOf(model, cell));
}

function index(model: TokenModel, cell: TerrainCell): number {
  return cell.row * model.cols + cell.col;
}

/** `Nov 23 to 29`, `Nov 30 to Dec 6`. */
export function weekText(model: TokenModel, col: number): string {
  const monday = model.start + col * 7;
  const sunday = monday + 6;
  const from = formatDay(localMs(monday));
  return new Date(monday * DAY_MS).getUTCMonth() === new Date(sunday * DAY_MS).getUTCMonth()
    ? fill(S.week, { from, day: dateOfMonth(sunday) })
    : fill(S.weekAcross, { from, to: formatDay(localMs(sunday)) });
}

/** Text of the column-axis pill. */
export function colPillText(model: TokenModel, view: TokenView, cell: TerrainCell): string {
  return view === 'weekly' ? weekText(model, cell.col) : formatDay(localMs(dayOf(model, cell)));
}

const PART_COLORS = { cached: 'var(--data-cached)', input: 'var(--data-input)', output: 'var(--data-output)' };

function partsOf(values: { cached: number; input: number; output: number }): ReadoutPart[] {
  return (['cached', 'input', 'output'] as const).map((key) => ({
    key,
    label: S.rows[key],
    value: values[key],
    color: PART_COLORS[key],
    text: formatNumber(values[key]),
  }));
}

function tokenValue(n: number): { text: string; unit: string } {
  return { text: formatNumber(n), unit: n === 1 ? S.token : S.tokens };
}

/** What the floating readout shows for a cell in a view. */
export function readoutOf(model: TokenModel, view: TokenView, cell: TerrainCell): TerrainReadoutProps {
  const i = index(model, cell);
  const day = dayOf(model, cell);
  const kind = model.kinds[i];
  if (view === 'weekly' && kind === 'value') {
    const week = model.weeks[cell.col];
    const head = weekText(model, cell.col);
    const aside = String(yearOf(model.start + cell.col * 7));
    if (week.turns === 0) return { head, aside, value: tokenValue(0), line: S.lines.zeroWeek };
    const rows: ReadoutRow[] = [
      { key: 'turns', label: S.rows.turns, text: formatNumber(week.turns) },
      {
        key: 'active',
        label: S.rows.activeDays,
        text: fill(S.ofDays, { n: formatNumber(week.active), total: formatNumber(week.tracked) }),
      },
    ];
    if (week.longestMs !== null)
      rows.push({ key: 'longest', label: S.rows.longest, text: formatDuration(week.longestMs) });
    return { head, aside, value: tokenValue(week.tokens), parts: partsOf(week), rows };
  }
  const head = formatDayLong(localMs(day));
  const aside = String(yearOf(day));
  if (kind !== 'value') {
    const line =
      model.first === null
        ? S.lines.noHistory
        : fill(S.lines.notRecorded, { day: DATE_YEAR.format(localMs(model.first)) });
    return { head, aside, line };
  }
  const record = model.records[i];
  if (view === 'cumulative') {
    const c = model.running[i];
    return {
      head,
      aside,
      value: tokenValue(c),
      rows: [
        { key: 'added', label: S.rows.added, text: fill(S.added, { n: formatNumber(model.tokens[i]) }) },
        { key: 'turns', label: S.rows.turnsDay, text: formatNumber(record?.turns ?? 0) },
        { key: 'share', label: S.rows.share, text: formatPercent(model.lifetime > 0 ? c / model.lifetime : null) },
      ],
    };
  }
  if (record === null || record.turns === 0) return { head, aside, value: tokenValue(0), line: S.lines.zeroDay };
  const rows: ReadoutRow[] = [{ key: 'turns', label: S.rows.turns, text: formatNumber(record.turns) }];
  if (record.longestMs !== null)
    rows.push({ key: 'longest', label: S.rows.longest, text: formatDuration(record.longestMs) });
  return { head, aside, value: tokenValue(record.tokens), parts: partsOf(record), rows };
}

/** The live region's sentence for a cell. */
export function describeCell(model: TokenModel, view: TokenView, cell: TerrainCell): string {
  const i = index(model, cell);
  const day = dayOf(model, cell);
  const full = DATE_FULL.format(localMs(day));
  if (model.kinds[i] !== 'value') return fill(S.live.empty, { day: full });
  if (view === 'weekly') {
    const week = model.weeks[cell.col];
    return fill(S.live.week, {
      week: DATE_MONTH_YEAR.format(localMs(model.start + cell.col * 7)),
      tokens: count(week.tokens, S.token, S.tokens),
      days: count(week.active, S.activeDay, S.activeDays),
    });
  }
  if (view === 'cumulative')
    return fill(S.live.cumulative, { day: full, total: count(model.running[i], S.token, S.tokens) });
  return fill(S.live.day, {
    day: full,
    tokens: count(model.tokens[i], S.token, S.tokens),
    turns: count(model.records[i]?.turns ?? 0, S.turn, S.turns),
  });
}

/** The left side of the row under the plot. */
export function footnoteOf(model: TokenModel, view: TokenView): string {
  if (model.first === null) return S.footnote.none;
  const tokens = count(model.range.tokens, S.token, S.tokens, formatCount);
  if (view === 'cumulative') {
    return fill(S.footnote.cumulative, {
      total: count(model.lifetime, S.token, S.tokens, formatCount),
      added: formatCount(model.range.tokens),
    });
  }
  if (view === 'weekly') {
    const text = fill(S.footnote.weekly, {
      tokens,
      weeks: count(model.range.activeWeeks, S.activeWeek, S.activeWeeks),
    });
    return model.range.busiest < 0
      ? text
      : text + fill(S.footnote.busiest, { week: weekText(model, model.range.busiest) });
  }
  const text = fill(S.footnote.daily, { tokens, days: count(model.range.activeDays, S.activeDay, S.activeDays) });
  return model.first > model.start
    ? text + fill(S.footnote.since, { day: formatDay(localMs(model.first)) })
    : text + S.footnote.whole;
}

/** The canvas's text alternative. */
export function summaryOf(model: TokenModel, view: TokenView, camera: 'top' | 'perspective'): string {
  const from = DATE_YEAR.format(localMs(model.start));
  const to = DATE_YEAR.format(localMs(model.today));
  if (model.first === null) return fill(S.summary.none, { from, to });
  let text = fill(S.summary.range, { kind: S.summary[camera][view], from, to });
  const { range } = model;
  if (view === 'daily') {
    text += fill(S.summary.daily, {
      tokens: count(range.tokens, S.token, S.tokens),
      days: count(range.activeDays, S.activeDay, S.activeDays),
    });
    if (range.peak >= 0) {
      const cell = { row: Math.floor(range.peak / model.cols), col: range.peak % model.cols };
      text += fill(S.summary.peak, {
        day: DATE_WEEKDAY.format(localMs(dayOf(model, cell))),
        tokens: formatNumber(model.tokens[range.peak]),
      });
    }
  } else if (view === 'weekly') {
    text += fill(S.summary.weekly, {
      tokens: count(range.tokens, S.token, S.tokens),
      weeks: count(range.activeWeeks, S.activeWeek, S.activeWeeks),
    });
    if (range.busiest >= 0) {
      text += fill(S.summary.busiest, {
        week: weekText(model, range.busiest),
        tokens: formatNumber(model.weeks[range.busiest].tokens),
      });
    }
  } else {
    text += fill(S.summary.cumulative, {
      total: count(model.lifetime, S.token, S.tokens),
      added: formatNumber(range.tokens),
    });
  }
  return text + S.summary.table;
}

export interface TokenTable {
  caption: string;
  columns: readonly string[];
  rows: { key: string; head: string; cells: string[] }[];
}

/** One row per week, oldest first: the hidden table under the canvas. */
export function tableOf(model: TokenModel, view: TokenView): TokenTable {
  const caption = fill(S.table.caption[view], {
    from: DATE_YEAR.format(localMs(model.start)),
    to: DATE_YEAR.format(localMs(model.today)),
  });
  const days = S.weekdays.map(([text]) => text);
  const columns =
    view === 'weekly'
      ? [S.table.week, S.table.tokens]
      : view === 'daily'
        ? [S.table.week, ...days, S.table.total]
        : [S.table.week, ...days];
  const rows: TokenTable['rows'] = [];
  for (let col = 0; col < model.cols; col += 1) {
    const head = fill(S.table.weekOf, { day: DATE_YEAR.format(localMs(model.start + col * 7)) });
    const week = model.weeks[col];
    let cells: string[];
    if (view === 'weekly') cells = [week.tracked > 0 ? formatNumber(week.tokens) : S.table.notRecorded];
    else {
      cells = [];
      for (let row = 0; row < model.rows; row += 1) {
        const i = row * model.cols + col;
        const kind = model.kinds[i];
        cells.push(
          kind === 'off'
            ? ''
            : kind === 'empty'
              ? S.table.notRecorded
              : formatNumber(view === 'daily' ? model.tokens[i] : model.running[i]),
        );
      }
      if (view === 'daily') cells.push(week.tracked > 0 ? formatNumber(week.tokens) : S.table.notRecorded);
    }
    rows.push({ key: String(col), head, cells });
  }
  return { caption, columns, rows };
}

export type TokenTileKey = 'lifetime' | 'peak' | 'longest' | 'longestStreak' | 'currentStreak';

export interface TokenTile {
  key: TokenTileKey;
  label: string;
  value: string | null;
  unit?: string;
  hint: string;
  /** The day the tile selects in the grid; null when it names none inside it. */
  day: string | null;
}

/** The five tiles over all stored history. */
export function tokenTiles(model: TokenModel, data: TokenActivity): TokenTile[] {
  const { stats } = data;
  const inGrid = (text: string): string | null => (cellOfDay(model, text) === null ? null : text);
  const named = (text: string, format: (ms: number) => string): string => {
    const n = dayNumber(text);
    if (n === null) return '';
    const day = format(localMs(n));
    return yearOf(n) === model.year ? day : fill(S.withYear, { day, year: yearOf(n) });
  };
  const days = (n: number): string => (n === 1 ? S.day : S.days);

  const first = data.firstDay;
  const lifetime: TokenTile = {
    key: 'lifetime',
    label: S.tiles.lifetime,
    value: formatCount(stats.lifetime.tokens),
    hint: first === null ? S.noHistory : fill(S.since, { day: named(first, formatDay) }),
    day: null,
  };
  const peak: TokenTile = {
    key: 'peak',
    label: S.tiles.peak,
    value: stats.peak === null ? null : formatCount(stats.peak.tokens),
    hint: stats.peak === null ? '' : named(stats.peak.day, formatDayLong),
    day: stats.peak === null ? null : inGrid(stats.peak.day),
  };
  const turn = stats.longestTurn;
  const parts = formatDurationParts(turn?.ms);
  const turnYear = turn === null ? model.year : new Date(turn.ts).getFullYear();
  const turnDay = turn === null ? '' : formatDay(turn.ts);
  const longest: TokenTile = {
    key: 'longest',
    label: S.tiles.longest,
    value: turn === null ? null : parts.value,
    unit: turn === null || parts.unit === '' ? undefined : parts.unit,
    hint:
      turn === null
        ? ''
        : fill(S.turnAt, {
            day: turnYear === model.year ? turnDay : fill(S.withYear, { day: turnDay, year: turnYear }),
            clock: formatClock(turn.ts),
          }),
    day: turn === null ? null : inGrid(turn.day),
  };
  const run = stats.longestStreak;
  const longestStreak: TokenTile = {
    key: 'longestStreak',
    label: S.tiles.longestStreak,
    value: String(run?.days ?? 0),
    unit: days(run?.days ?? 0),
    hint:
      run === null
        ? ''
        : run.from === run.to
          ? named(run.to, formatDay)
          : fill(S.span, { from: named(run.from, formatDay), to: named(run.to, formatDay) }),
    day: null,
  };
  const current = stats.currentStreak;
  const currentStreak: TokenTile = {
    key: 'currentStreak',
    label: S.tiles.currentStreak,
    value: String(current.days),
    unit: days(current.days),
    hint:
      current.days > 0
        ? current.activeToday
          ? S.activeToday
          : S.notYetToday
        : stats.lastActiveDay === null
          ? ''
          : fill(S.lastActive, { day: named(stats.lastActiveDay, formatDay) }),
    day: null,
  };
  return [lifetime, peak, longest, longestStreak, currentStreak];
}
