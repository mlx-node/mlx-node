import { describe, expect, it } from 'vite-plus/test';

import {
  currentStreak,
  dayNumber,
  dayText,
  gridStart,
  localDayText,
  longestStreak,
  tokenActivity,
  type TokenDay,
} from '../src/api/token-activity-rules.js';

/** A day row with `tokens` split as all output, one turn, no longest turn. */
function day(text: string, tokens: number, extra: Partial<TokenDay> = {}): TokenDay {
  return {
    day: text,
    tokens,
    cached: 0,
    input: 0,
    output: tokens,
    reasoning: 0,
    turns: 1,
    longestMs: null,
    longestTs: null,
    ...extra,
  };
}

function n(text: string): number {
  const value = dayNumber(text);
  if (value === null) throw new Error(`bad day ${text}`);
  return value;
}

describe('day text and day numbers', () => {
  it('round-trips a date through its day number', () => {
    expect(dayNumber('1970-01-01')).toBe(0);
    expect(dayNumber('1970-01-02')).toBe(1);
    expect(dayText(0)).toBe('1970-01-01');
    for (const text of ['2024-02-29', '2025-12-31', '2026-01-01', '2026-11-29']) expect(dayText(n(text))).toBe(text);
    expect(n('2026-01-01') - n('2025-12-31')).toBe(1);
    expect(n('2025-03-01') - n('2025-02-28')).toBe(1);
  });

  it('refuses text that is not a real YYYY-MM-DD date', () => {
    for (const text of [
      '',
      '2026-11',
      '2026-11-29-1',
      '2026-1-29',
      '26-11-29',
      '2026-11-2x',
      '2026-02-30',
      '2025-02-29',
      '0050-01-01',
      '2026-13-01',
      '2026-00-10',
      '+026-11-29',
    ]) {
      expect(dayNumber(text)).toBeNull();
    }
  });

  it('reads the local date of an epoch ms in the process zone', () => {
    expect(localDayText(new Date(2026, 10, 29, 0, 0, 1).getTime())).toBe('2026-11-29');
    expect(localDayText(new Date(2026, 10, 29, 23, 59, 59).getTime())).toBe('2026-11-29');
    expect(localDayText(new Date(2027, 0, 1, 0, 0, 0).getTime())).toBe('2027-01-01');
  });
});

describe('grid start', () => {
  // 2026-11-23 is a Monday; its week runs to Sunday 2026-11-29.
  it('is the Monday 52 weeks before the Monday of this week, on every weekday', () => {
    const monday = n('2026-11-23');
    for (let i = 0; i < 7; i += 1) {
      const start = gridStart(monday + i);
      expect(dayText(start)).toBe('2025-11-24');
      expect(monday - start).toBe(364);
    }
    expect(dayText(gridStart(n('2026-11-30')))).toBe('2025-12-01');
  });

  it('crosses a year boundary', () => {
    // 2027-01-01 is a Friday: this week starts Monday 2026-12-28.
    expect(dayText(gridStart(n('2027-01-01')))).toBe('2025-12-29');
    // 2026-01-04 is a Sunday: this week started Monday 2025-12-29.
    expect(dayText(gridStart(n('2026-01-04')))).toBe('2024-12-30');
    // 2024 is a leap year: Monday 2024-03-04 minus 364 days.
    expect(dayText(gridStart(n('2024-03-04')))).toBe('2023-03-06');
  });

  it('works before 1970 too (a negative day number)', () => {
    // 1969-12-31 is a Wednesday; its Monday is 1969-12-29.
    expect(dayText(gridStart(n('1969-12-31')))).toBe('1968-12-30');
  });
});

describe('streaks', () => {
  it('finds the longest run; the newest run wins a tie', () => {
    expect(longestStreak([])).toBeNull();
    expect(longestStreak([10])).toEqual({ days: 1, from: 10, to: 10 });
    expect(longestStreak([1, 2, 3, 7, 8, 20, 21, 22])).toEqual({ days: 3, from: 20, to: 22 });
    expect(longestStreak([1, 2, 3, 4, 7, 8, 20, 21, 22])).toEqual({ days: 4, from: 1, to: 4 });
  });

  it('runs the current streak through today, else through yesterday, else 0', () => {
    const today = 100;
    expect(currentStreak(new Set([98, 99, 100]), today)).toEqual({ days: 3, activeToday: true });
    expect(currentStreak(new Set([97, 98, 99]), today)).toEqual({ days: 3, activeToday: false });
    expect(currentStreak(new Set([96, 97, 98]), today)).toEqual({ days: 0, activeToday: false });
    // Broken by one day: only the run that touches today counts.
    expect(currentStreak(new Set([95, 96, 97, 99, 100]), today)).toEqual({ days: 2, activeToday: true });
    expect(currentStreak(new Set(), today)).toEqual({ days: 0, activeToday: false });
  });
});

describe('tokenActivity', () => {
  const TODAY = '2026-11-29';

  it('answers an empty history', () => {
    expect(tokenActivity([], TODAY)).toEqual({
      today: TODAY,
      firstDay: null,
      grid: { start: '2025-11-24', weeks: 53, weekStart: 'monday' },
      days: [],
      before: 0,
      stats: {
        lifetime: { tokens: 0, turns: 0, activeDays: 0 },
        peak: null,
        longestTurn: null,
        longestStreak: null,
        currentStreak: { days: 0, activeToday: false },
        lastActiveDay: null,
      },
    });
  });

  it('keeps days before the grid in `before` and the lifetime, and lists only the grid days', () => {
    const rows = [
      day('2025-01-10', 500),
      day('2025-11-23', 40),
      day('2025-11-24', 7),
      day('2026-11-28', 3),
      day(TODAY, 2),
    ];
    const out = tokenActivity(rows, TODAY);
    expect(out.firstDay).toBe('2025-01-10');
    expect(out.before).toBe(540);
    expect(out.days.map((d) => d.day)).toEqual(['2025-11-24', '2026-11-28', TODAY]);
    expect(out.stats.lifetime).toEqual({ tokens: 552, turns: 5, activeDays: 5 });
    expect(out.before + out.days.reduce((sum, d) => sum + d.tokens, 0)).toBe(out.stats.lifetime.tokens);
    expect(out.stats.currentStreak).toEqual({ days: 2, activeToday: true });
    expect(out.stats.lastActiveDay).toBe(TODAY);
  });

  it('counts a day with rows but no tokens as a recorded day, not an active one', () => {
    const out = tokenActivity([day('2026-11-20', 0, { turns: 3 }), day('2026-11-21', 9)], TODAY);
    expect(out.firstDay).toBe('2026-11-20');
    expect(out.days).toHaveLength(2);
    expect(out.stats.lifetime).toEqual({ tokens: 9, turns: 4, activeDays: 1 });
    expect(out.stats.peak).toEqual({ day: '2026-11-21', tokens: 9 });
    expect(out.stats.longestStreak).toEqual({ days: 1, from: '2026-11-21', to: '2026-11-21' });
    expect(out.stats.currentStreak).toEqual({ days: 0, activeToday: false });
    expect(out.stats.lastActiveDay).toBe('2026-11-21');
  });

  it('has no peak when every day is zero', () => {
    const out = tokenActivity([day('2026-11-20', 0), day('2026-11-21', 0)], TODAY);
    expect(out.stats.peak).toBeNull();
    expect(out.stats.longestStreak).toBeNull();
    expect(out.stats.lastActiveDay).toBeNull();
    expect(out.firstDay).toBe('2026-11-20');
  });

  it('runs the current streak through yesterday when today has no tokens yet', () => {
    const rows = [day('2026-11-26', 1), day('2026-11-27', 1), day('2026-11-28', 1)];
    expect(tokenActivity(rows, TODAY).stats.currentStreak).toEqual({ days: 3, activeToday: false });
    expect(tokenActivity([...rows, day(TODAY, 0)], TODAY).stats.currentStreak).toEqual({ days: 3, activeToday: false });
    expect(tokenActivity(rows.slice(0, 2), TODAY).stats.currentStreak).toEqual({ days: 0, activeToday: false });
  });

  it('streaks across a month and a year boundary', () => {
    const rows = [day('2025-12-30', 1), day('2025-12-31', 1), day('2026-01-01', 1), day('2026-01-02', 1)];
    expect(tokenActivity(rows, '2026-01-02').stats.longestStreak).toEqual({
      days: 4,
      from: '2025-12-30',
      to: '2026-01-02',
    });
    expect(tokenActivity(rows, '2026-01-02').stats.currentStreak).toEqual({ days: 4, activeToday: true });
  });

  it('breaks ties toward the newest day: peak, longest turn and longest streak', () => {
    const rows = [
      day('2026-11-01', 50, { longestMs: 900, longestTs: 1 }),
      day('2026-11-02', 50, { longestMs: 900, longestTs: 2 }),
      day('2026-11-05', 10, { longestMs: 100, longestTs: 3 }),
      day('2026-11-06', 10),
    ];
    const out = tokenActivity(rows, TODAY);
    expect(out.stats.peak).toEqual({ day: '2026-11-02', tokens: 50 });
    expect(out.stats.longestTurn).toEqual({ ms: 900, ts: 2, day: '2026-11-02' });
    expect(out.stats.longestStreak).toEqual({ days: 2, from: '2026-11-05', to: '2026-11-06' });
  });

  it('takes the longest turn from any day, inside the grid or not', () => {
    const rows = [
      day('2024-06-01', 5, { longestMs: 20_000, longestTs: 11 }),
      day('2026-11-28', 5, { longestMs: 1_000, longestTs: 12 }),
      day(TODAY, 5),
    ];
    expect(tokenActivity(rows, TODAY).stats.longestTurn).toEqual({ ms: 20_000, ts: 11, day: '2024-06-01' });
  });

  it('leaves days after today out of everything, and sorts its input', () => {
    const rows = [day('2026-12-01', 1000), day(TODAY, 2), day('2026-11-27', 3)];
    const out = tokenActivity(rows, TODAY);
    expect(out.days.map((d) => d.day)).toEqual(['2026-11-27', TODAY]);
    expect(out.firstDay).toBe('2026-11-27');
    expect(out.stats.lifetime.tokens).toBe(5);
    expect(out.stats.peak).toEqual({ day: '2026-11-27', tokens: 3 });
  });

  it('skips a row whose day text is not a date', () => {
    const out = tokenActivity([day('garbage', 99), day(TODAY, 1)], TODAY);
    expect(out.days.map((d) => d.day)).toEqual([TODAY]);
    expect(out.stats.lifetime.tokens).toBe(1);
  });

  it('refuses a `today` that is not a date', () => {
    expect(() => tokenActivity([], '2026-11-31')).toThrow();
  });
});
