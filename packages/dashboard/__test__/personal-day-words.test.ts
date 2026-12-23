import { describe, expect, test } from 'vite-plus/test';

import {
  clockLines,
  readDay,
  readDeadline,
  readMoment,
  readRepeat,
  readSince,
  readTime,
  whenAt,
  type DayClock,
} from '../src/personal/day-words.js';
import type { When } from '../src/personal/types.js';
import { momentAt, momentLabel } from '../src/personal/zone-time.js';

const zone = 'Europe/Berlin';
const at = (text: string): number => momentAt(text.slice(0, 10), text.slice(11), zone);
/** Tuesday 2026-12-22, 08:14. */
const clock: DayClock = { now: at('2026-12-22T08:14'), zone };
const on = (text: string): DayClock => ({ now: at(text), zone });
const label = (moment: number | null): string | null => (moment === null ? null : momentLabel(moment, zone));

describe('one day', () => {
  test.each([
    ['today', '2026-12-22'],
    ['Tomorrow', '2026-12-23'],
    ['yesterday', '2026-12-21'],
    ['fri', '2026-12-25'],
    ['Friday', '2026-12-25'],
    ['on friday', '2026-12-25'],
    ['next monday', '2026-12-28'],
    ['mon', '2026-12-28'],
    ['+3d', '2026-12-25'],
    ['+ 3 days', '2026-12-25'],
    ['in 3 days', '2026-12-25'],
    ['-1d', '2026-12-21'],
    ['+1w', '2026-12-29'],
    ['next week', '2026-12-29'],
    // Wednesday, Thursday, Friday, then Monday.
    ['+4wd', '2026-12-28'],
    ['-2wd', '2026-12-18'],
    ['2027-02-28', '2027-02-28'],
  ])('%s', (word, date) => expect(readDay(word, clock)).toBe(date));

  test.each([
    '',
    'soon',
    '2027-02-29',
    '+3',
    '+3m',
    '+99999d',
    '31.12.2026',
    'friday the 13th',
    '__proto__',
    'constructor',
  ])('no guess for "%s"', (word) => expect(readDay(word, clock)).toBeNull());

  test('the weekday of today is today while its time is ahead', () => {
    expect(readDay('tue', clock)).toBe('2026-12-22');
    expect(readDay('tue', clock, '17:00')).toBe('2026-12-22');
    expect(readDay('tue', clock, '08:00')).toBe('2026-12-29');
    expect(readDay('next tuesday', clock, '17:00')).toBe('2026-12-29');
  });

  test('a day is counted on the calendar of the user, not in 24 hours', () => {
    // The clock goes back an hour in this night, and it is 00:10 with 25 hours to go.
    expect(readDay('tomorrow', on('2026-10-25T00:10'))).toBe('2026-10-26');
    expect(readDay('today', { now: Date.UTC(2026, 11, 22, 23, 30), zone })).toBe('2026-12-23');
  });
});

test('clock times', () => {
  expect(['8:00', '17:30', '17:30:00', '5pm', '5:30 PM', '12am', '12pm', '9 a.m.', 'noon'].map(readTime)).toEqual([
    '08:00',
    '17:30',
    '17:30',
    '17:00',
    '17:30',
    '00:00',
    '12:00',
    '09:00',
    '12:00',
  ]);
  expect(['5', '24:00', '25:00', '8:60', '13pm', '0am', 'evening', ''].map(readTime)).toEqual(Array(8).fill(null));
});

describe('a moment', () => {
  const moment = (input: Parameters<typeof readMoment>[0], from = clock): string => {
    const read = readMoment(input, from);
    return read.ok ? momentLabel(read.at, zone) : read.why;
  };

  test('day and time, with what is left out', () => {
    expect(moment({ day: 'fri', time: '17:00' })).toBe('Friday 2026-12-25 17:00');
    expect(moment({ day: 'fri' })).toBe('Friday 2026-12-25 09:00');
    expect(moment({ day: 'tonight' })).toBe('Tuesday 2026-12-22 19:00');
    expect(moment({ day: 'tomorrow 7pm' })).toBe('Wednesday 2026-12-23 19:00');
    expect(moment({ time: '17:00' })).toBe('Tuesday 2026-12-22 17:00');
    expect(moment({ time: '07:00' })).toBe('Wednesday 2026-12-23 07:00');
    expect(moment({ inMinutes: 20 })).toBe('Tuesday 2026-12-22 08:34');
  });

  test('what has passed or cannot be read is no moment', () => {
    expect(moment({ day: 'today', time: '08:00' })).toBe('past');
    expect(moment({ day: '2025-12-24' })).toBe('past');
    expect(moment({ day: 'someday', time: '08:00' })).toBe('day');
    expect(moment({ day: 'fri', time: 'morning' })).toBe('time');
    expect(moment({})).toBe('day');
    expect(moment({ inMinutes: 0 })).toBe('time');
  });

  test('20 minutes are 20 minutes also over a change of the clock', () => {
    const from = on('2027-03-28T01:50');
    const read = readMoment({ inMinutes: 20 }, from);
    expect(read).toMatchObject({ ok: true, at: from.now + 20 * 60_000, time: '03:10' });
  });
});

test('a date to act by', () => {
  expect(label(readDeadline('fri 18:00', clock))).toBe('Friday 2026-12-25 18:00');
  expect(label(readDeadline('Friday, 6 pm', clock))).toBe('Friday 2026-12-25 18:00');
  expect(label(readDeadline('tomorrow at 17:00', clock))).toBe('Wednesday 2026-12-23 17:00');
  expect(label(readDeadline('2027-01-09T12:00', clock))).toBe('Saturday 2027-01-09 12:00');
  expect(label(readDeadline('18:00', clock))).toBe('Tuesday 2026-12-22 18:00');
  // A day alone counts to its end.
  expect(label(readDeadline('2027-01-09', clock))).toBe('Saturday 2027-01-09 23:59');
  expect(label(readDeadline('today', clock))).toBe('Tuesday 2026-12-22 23:59');
  for (const text of ['', 'none', 'as soon as possible', '08:00', '2026-12-21', 'fri 25:00']) {
    expect(readDeadline(text, clock), text).toBeNull();
  }
});

test('a look back begins at the start of a day and never ahead', () => {
  expect(label(readSince('today', clock))).toBe('Tuesday 2026-12-22 00:00');
  expect(label(readSince('-7d', clock))).toBe('Tuesday 2026-12-15 00:00');
  expect(label(readSince('monday', clock))).toBe('Monday 2026-12-21 00:00');
  expect(label(readSince('last friday', clock))).toBe('Friday 2026-12-18 00:00');
  expect(readSince('tomorrow', clock)).toBeNull();
  expect(readSince('long ago', clock)).toBeNull();
});

describe('later', () => {
  const quiet = { on: true, from: '22:00', to: '07:00' };
  const later = (when: When, from: string, hours = quiet): string | null => label(whenAt(when, on(from), hours));

  test('this evening is 19:00, and two hours from now when that is near', () => {
    expect(later('evening', '2026-12-22T08:14')).toBe('Tuesday 2026-12-22 19:00');
    expect(later('evening', '2026-12-22T17:59')).toBe('Tuesday 2026-12-22 19:00');
    expect(later('evening', '2026-12-22T18:00')).toBe('Tuesday 2026-12-22 20:00');
  });

  test('tomorrow is the end of the quiet hours', () => {
    expect(later('tomorrow', '2026-12-22T21:00')).toBe('Wednesday 2026-12-23 07:00');
    expect(later('tomorrow', '2026-12-22T21:00', { ...quiet, on: false })).toBe('Wednesday 2026-12-23 08:00');
    expect(later('tomorrow', '2027-03-27T21:00')).toBe('Sunday 2027-03-28 07:00');
  });

  test('an hour is an hour, and a moment is itself', () => {
    expect(later('hour', '2026-12-22T08:14')).toBe('Tuesday 2026-12-22 09:14');
    expect(whenAt(5, clock, quiet)).toBe(5);
  });
});

describe('repeats', () => {
  const first = { date: '2026-12-22', time: '08:00' };
  const plan = (text: string, from = first): unknown => {
    const read = readRepeat(text, from, clock);
    return read.ok ? read.plan : read.nearest;
  };

  test('every form of the grammar', () => {
    const base = { type: 'week', time: '08:00', every: 1, from: '2026-12-22' };
    expect(plan('daily')).toEqual({ ...base, days: ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'] });
    expect(plan('weekdays')).toEqual({ ...base, days: ['mon', 'tue', 'wed', 'thu', 'fri'] });
    expect(plan('thu,mon')).toEqual({ ...base, days: ['mon', 'thu'] });
    expect(plan('Monday')).toEqual({ ...base, days: ['mon'] });
    expect(plan('every friday')).toEqual({ ...base, days: ['fri'] });
    expect(plan('fri-mon')).toEqual({ ...base, days: ['mon', 'fri', 'sat', 'sun'] });
    expect(plan('monthly:15')).toEqual({ type: 'month', day: 15, time: '08:00' });
    expect(plan('monthly')).toEqual({ type: 'month', day: 22, time: '08:00' });
    expect(plan('yearly', { date: '2027-05-03', time: '09:00' })).toEqual({
      type: 'year',
      month: 5,
      day: 3,
      time: '09:00',
    });
    expect(plan('every:120')).toEqual({ type: 'every', minutes: 120 });
  });

  test('each second week begins with the next such day', () => {
    // It is Tuesday 08:14, so Tuesday 08:00 has passed.
    expect(plan('2weeks:tue')).toMatchObject({ days: ['tue'], every: 2, from: '2026-12-29' });
    expect(plan('2weeks:tue', { date: '2026-12-22', time: '17:00' })).toMatchObject({ from: '2026-12-22' });
    expect(plan('2weeks:mon,wed')).toMatchObject({ from: '2026-12-23' });
  });

  test('any other form answers two that work', () => {
    expect(plan('every second tuesday')).toEqual(['2weeks:tue', 'tue']);
    expect(plan('every 2 hours')).toEqual(['every:120', 'daily']);
    expect(plan('every 30 minutes')).toEqual(['every:30', 'daily']);
    expect(plan('monthly:40')).toEqual(['monthly:22', 'yearly']);
    expect(plan('each month on the 3rd')).toEqual(['monthly:3', 'yearly']);
    expect(plan('annually')).toEqual(['yearly', 'monthly:22']);
    expect(plan('sometimes')).toEqual(['daily', 'weekdays']);
    expect(plan('0 8 * * 1')).toEqual(['daily', 'weekdays']);
    for (const text of [
      'every second tuesday',
      'every 90 min',
      'biweekly',
      'each month',
      'every other week',
      '???',
      'every:0',
    ]) {
      const nearest = plan(text) as string[];
      expect(nearest, text).toHaveLength(2);
      for (const form of nearest) expect(readRepeat(form, first, clock).ok, `${text}: ${form}`).toBe(true);
    }
  });
});

test('the clock of a prompt names every day of the next week', () => {
  expect(clockLines(clock)).toBe(
    [
      'Tuesday 2026-12-22, 08:14, Europe/Berlin (UTC+01:00)',
      'Yesterday was Monday 2026-12-21. Next days: Wednesday 2026-12-23, Thursday 2026-12-24, Friday 2026-12-25, Saturday 2026-12-26, Sunday 2026-12-27, Monday 2026-12-28, Tuesday 2026-12-29.',
    ].join('\n'),
  );
});
