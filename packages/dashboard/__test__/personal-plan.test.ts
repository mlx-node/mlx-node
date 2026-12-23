import { describe, expect, test } from 'vite-plus/test';

import {
  firstTime,
  lastMissed,
  nextTime,
  nextTimes,
  planLabel,
  planProblem,
  planWords,
  readPlan,
  timeAfter,
} from '../src/personal/plan.js';
import type { Plan } from '../src/personal/types.js';
import { isOtherDay, localOf, momentAt, momentLabel, offsetText, zoneOf } from '../src/personal/zone-time.js';

const BERLIN = 'Europe/Berlin';
const at = (text: string, zone = BERLIN): number => momentAt(text.slice(0, 10), text.slice(11), zone);
const week = (days: string, time = '08:00', every: 1 | 2 = 1, from = '2026-01-01'): Plan => ({
  type: 'week',
  days: days.split(',') as never,
  time,
  every,
  from,
});
const times = (plan: Plan, after: string, count = 3, zone = BERLIN): string[] =>
  nextTimes(plan, at(after, zone), zone, count).map((time) => momentLabel(time, zone));

describe('local time', () => {
  test('a time that the clock jumps over is the moment of the jump', () => {
    // 2027-03-28, 02:00 becomes 03:00.
    expect(localOf(momentAt('2027-03-28', '02:30', BERLIN), BERLIN)).toEqual({ date: '2027-03-28', time: '03:00' });
    expect(momentAt('2027-03-28', '02:30', BERLIN)).toBe(Date.UTC(2027, 2, 28, 1, 0));
    // Midnight itself does not exist in Beirut on this day.
    expect(localOf(momentAt('2027-03-28', '00:00', 'Asia/Beirut'), 'Asia/Beirut').time).toBe('01:00');
    // Lord Howe Island moves by half an hour.
    expect(localOf(momentAt('2026-10-04', '02:10', 'Australia/Lord_Howe'), 'Australia/Lord_Howe').time).toBe('02:30');
  });

  test('a time that comes twice is its first one', () => {
    expect(momentAt('2026-10-25', '02:30', BERLIN)).toBe(Date.UTC(2026, 9, 25, 0, 30));
  });

  test('a day that a zone left out begins at the next one', () => {
    expect(localOf(momentAt('2011-12-30', '09:00', 'Pacific/Apia'), 'Pacific/Apia').date).toBe('2011-12-31');
  });

  test('a zone of the settings that does not exist is the zone of the computer', () => {
    expect(zoneOf('Europe/Berlin')).toBe('Europe/Berlin');
    expect(zoneOf('Mars/Base')).toBe(zoneOf(null));
    expect(offsetText(at('2026-12-22T08:00', 'Asia/Kolkata'), 'Asia/Kolkata')).toBe('UTC+05:30');
    expect(offsetText(at('2026-12-22T08:00', 'America/New_York'), 'America/New_York')).toBe('UTC-05:00');
  });
});

describe('the day of a talk', () => {
  test('ends at four in the morning, after an hour without a message', () => {
    const evening = at('2026-03-10 23:30');
    expect(isOtherDay(evening, at('2026-03-11 00:45'), BERLIN)).toBe(false);
    expect(isOtherDay(evening, at('2026-03-11 03:59'), BERLIN)).toBe(false);
    expect(isOtherDay(evening, at('2026-03-11 04:00'), BERLIN)).toBe(true);
    expect(isOtherDay(at('2026-03-11 03:30'), at('2026-03-11 04:20'), BERLIN)).toBe(false);
    expect(isOtherDay(at('2026-03-11 04:00'), at('2026-03-11 23:59'), BERLIN)).toBe(false);
  });

  test('ends by the clock of the zone', () => {
    const lastAt = at('2026-03-10 22:00');
    const now = at('2026-03-11 05:00');
    expect(isOtherDay(lastAt, now, BERLIN)).toBe(true);
    expect(isOtherDay(lastAt, now, 'America/New_York')).toBe(false);
  });
});

describe('next time', () => {
  test('08:00 stays 08:00 over both changes of the clock', () => {
    expect(times(week('mon,tue,wed,thu,fri,sat,sun'), '2027-03-26T12:00')).toEqual([
      'Saturday 2027-03-27 08:00',
      'Sunday 2027-03-28 08:00',
      'Monday 2027-03-29 08:00',
    ]);
    const [before, after] = nextTimes(week('sat,sun'), at('2026-10-24T00:00'), BERLIN, 2);
    expect(after! - before!).toBe(25 * 3_600_000);
  });

  test('02:30 runs once on the day it comes twice and once on the day it does not come', () => {
    const daily = week('mon,tue,wed,thu,fri,sat,sun', '02:30');
    expect(times(daily, '2026-10-24T12:00', 2)).toEqual(['Sunday 2026-10-25 02:30', 'Monday 2026-10-26 02:30']);
    expect(times(daily, '2027-03-27T12:00', 2)).toEqual(['Sunday 2027-03-28 03:00', 'Monday 2027-03-29 02:30']);
  });

  test('the time itself is over: the next one is a week away', () => {
    expect(times(week('tue'), '2026-12-22T07:59', 1)).toEqual(['Tuesday 2026-12-22 08:00']);
    expect(times(week('tue'), '2026-12-22T08:00', 1)).toEqual(['Tuesday 2026-12-29 08:00']);
  });

  test('each second week counts from the week of its first day, also over a new year', () => {
    const plan = week('tue', '08:00', 2, '2026-12-22');
    expect(times(plan, '2026-12-22T09:00')).toEqual([
      'Tuesday 2027-01-05 08:00',
      'Tuesday 2027-01-19 08:00',
      'Tuesday 2027-02-02 08:00',
    ]);
    // The first day is a Sunday, so its week is nearly over.
    expect(times(week('mon', '08:00', 2, '2026-12-27'), '2026-12-22T09:00', 1)).toEqual(['Monday 2027-01-04 08:00']);
  });

  test('nothing comes before the first day', () => {
    expect(times(week('mon,wed', '08:00', 1, '2027-02-03'), '2026-12-22T09:00', 2)).toEqual([
      'Wednesday 2027-02-03 08:00',
      'Monday 2027-02-08 08:00',
    ]);
  });

  test('a day past the end of the month is its last day', () => {
    expect(times({ type: 'month', day: 31, time: '09:00' }, '2027-01-31T10:00')).toEqual([
      'Sunday 2027-02-28 09:00',
      'Wednesday 2027-03-31 09:00',
      'Friday 2027-04-30 09:00',
    ]);
  });

  test('29 February is 28 February in other years', () => {
    const plan: Plan = { type: 'year', month: 2, day: 29, time: '09:00' };
    expect(times(plan, '2026-12-22T09:00', 2)).toEqual(['Sunday 2027-02-28 09:00', 'Tuesday 2028-02-29 09:00']);
  });

  test('every 3 days stays at its hour over both changes of the clock', () => {
    const plan: Plan = { type: 'every', minutes: 3 * 1_440 };
    expect(times(plan, '2027-03-26T09:00', 2)).toEqual(['Monday 2027-03-29 09:00', 'Thursday 2027-04-01 09:00']);
    expect(times(plan, '2026-10-23T09:00', 2)).toEqual(['Monday 2026-10-26 09:00', 'Thursday 2026-10-29 09:00']);
    // A plan of hours counts hours.
    expect(times({ type: 'every', minutes: 720 }, '2027-03-27T21:00', 1)).toEqual(['Sunday 2027-03-28 10:00']);
  });

  test('a day belongs to the zone of the user', () => {
    const plan = week('mon');
    expect(nextTime(plan, Date.UTC(2026, 11, 27, 20), 'Pacific/Auckland')).toBe(
      at('2027-01-04T08:00', 'Pacific/Auckland'),
    );
    expect(nextTime(plan, Date.UTC(2026, 11, 27, 12), 'Pacific/Auckland')).toBe(
      at('2026-12-28T08:00', 'Pacific/Auckland'),
    );
  });
});

describe('after a sleep', () => {
  test('the newest time that was missed counts, however long ago the first one was', () => {
    const daily = week('mon,tue,wed,thu,fri,sat,sun');
    expect(lastMissed(daily, at('2024-05-01T08:00'), at('2026-12-22T10:00'), BERLIN)).toBe(at('2026-12-22T08:00'));
    expect(lastMissed(daily, at('2026-12-22T08:00'), at('2026-12-22T08:01'), BERLIN)).toBe(at('2026-12-22T08:00'));
    const monthly: Plan = { type: 'month', day: 31, time: '09:00' };
    expect(lastMissed(monthly, at('2026-10-31T09:00'), at('2026-12-22T10:00'), BERLIN)).toBe(at('2026-11-30T09:00'));
  });

  test('a plan of minutes keeps its beat', () => {
    const plan: Plan = { type: 'every', minutes: 60 };
    const planned = at('2026-12-22T08:00');
    expect(lastMissed(plan, planned, at('2026-12-22T11:20'), BERLIN)).toBe(at('2026-12-22T11:00'));
    expect(timeAfter(plan, planned, at('2026-12-22T11:20'), BERLIN)).toBe(at('2026-12-22T12:00'));
  });

  test('a plan of whole days keeps its hour on a day of 23 or 25 hours', () => {
    const plan: Plan = { type: 'every', minutes: 1_440 };
    const spring = at('2027-03-27T09:00');
    expect(lastMissed(plan, spring, at('2027-03-28T08:59'), BERLIN)).toBe(spring);
    expect(lastMissed(plan, spring, at('2027-03-28T09:00'), BERLIN)).toBe(at('2027-03-28T09:00'));
    expect(timeAfter(plan, spring, at('2027-04-02T12:00'), BERLIN)).toBe(at('2027-04-03T09:00'));
    const autumn = at('2026-10-24T09:00');
    expect(lastMissed(plan, autumn, at('2026-10-25T08:59'), BERLIN)).toBe(autumn);
    expect(timeAfter(plan, autumn, at('2026-10-25T08:59'), BERLIN)).toBe(at('2026-10-25T09:00'));
    // Its seconds stay: the run of a time is known by it.
    expect(lastMissed(plan, autumn + 33_000, autumn + 60_000, BERLIN)).toBe(autumn + 33_000);
  });

  test('a single time has none after it', () => {
    const plan: Plan = { type: 'once', at: at('2026-12-22T08:00') };
    expect(timeAfter(plan, plan.at, plan.at, BERLIN)).toBeNull();
  });
});

describe('turned on now', () => {
  const now = at('2026-12-22T14:12');
  const job = (minutes: number, nextAt: string | null, state: 'draft' | 'paused' | 'on') =>
    ({
      kind: 'routine',
      plan: { type: 'every', minutes },
      state,
      nextAt: nextAt === null ? null : at(nextAt),
    }) as const;
  const first = (...input: Parameters<typeof job>): string =>
    momentLabel(firstTime(job(...input), now, BERLIN)!, BERLIN);

  test('a plan of whole days goes on at its hour, after a pause too', () => {
    expect(first(4_320, '2026-12-24T08:00', 'paused')).toBe('Thursday 2026-12-24 08:00');
    expect(first(4_320, '2026-12-17T08:00', 'paused')).toBe('Wednesday 2026-12-23 08:00');
  });

  test('a card begins on the day that it was made for', () => {
    expect(first(2_880, '2026-12-28T08:00', 'draft')).toBe('Monday 2026-12-28 08:00');
    expect(first(4_320, null, 'draft')).toBe('Friday 2026-12-25 14:12');
  });

  test('the far time of another plan does not hold up a new one', () => {
    expect(first(1_440, '2027-08-01T08:00', 'on')).toBe('Wednesday 2026-12-23 08:00');
    expect(first(1_440, '2027-08-01T16:00', 'on')).toBe('Tuesday 2026-12-22 16:00');
  });

  test('a plan of hours begins now', () => {
    expect(first(120, '2026-12-22T14:30', 'paused')).toBe('Tuesday 2026-12-22 16:12');
  });
});

describe('checks', () => {
  const now = at('2026-12-22T08:14');
  const problem = (
    kind: 'routine' | 'monitor' | 'reminder' | 'task',
    plan: Plan,
    target: 'page' | 'folder' | null = null,
  ) =>
    planProblem(
      {
        kind,
        plan,
        target:
          target === 'page'
            ? { type: 'page', url: 'https://a.example', lookFor: null }
            : target && { type: 'folder', path: '/x' },
      },
      now,
      BERLIN,
    );

  test('what can work has no problem', () => {
    expect(problem('routine', week('mon'))).toBeNull();
    expect(problem('reminder', { type: 'every', minutes: 15 })).toBeNull();
    expect(problem('monitor', { type: 'every', minutes: 1 }, 'folder')).toBeNull();
    // A task whose time passed starts at once.
    expect(problem('task', { type: 'once', at: now - 1 })).toBeNull();
    expect(problem('reminder', { type: 'year', month: 2, day: 29, time: '09:00' })).toBeNull();
  });

  test('what cannot work says so in a sentence', () => {
    expect(problem('reminder', { type: 'once', at: now - 1 })).toBe('This time has passed. Choose a later one.');
    expect(problem('reminder', { type: 'every', minutes: 5 })).toBe('A reminder can come at most every 15 minutes.');
    expect(problem('routine', { type: 'every', minutes: 30 })).toBe('A routine can run at most every hour.');
    expect(problem('monitor', { type: 'every', minutes: 5 }, 'page')).toBe(
      'A monitor can look at a page at most every 15 minutes.',
    );
    expect(problem('monitor', { type: 'once', at: now + 1 }, 'page')).toContain('again and again');
    expect(problem('task', week('mon'))).toContain('A task runs once.');
    expect(problem('routine', { type: 'week', days: [], time: '08:00', every: 1, from: '2026-12-22' })).toContain(
      'one day',
    );
    expect(problem('routine', week('mon', '24:00'))).toContain('08:00');
    expect(problem('reminder', { type: 'year', month: 4, day: 31, time: '09:00' })).toBe('April has no such day.');
    expect(problem('reminder', { type: 'month', day: 1.5, time: '09:00' })).toContain('1 to 31');
    expect(problem('reminder', { type: 'once', at: Number.NaN })).not.toBeNull();
  });

  test('a plan from outside is copied field by field, with its days in order and once', () => {
    expect(
      readPlan({ type: 'week', days: ['fri', 'mon', 'fri'], time: '08:00', every: 1, from: '2026-12-22', x: 1 }),
    ).toEqual({
      type: 'week',
      days: ['mon', 'fri'],
      time: '08:00',
      every: 1,
      from: '2026-12-22',
    });
    expect(readPlan({ type: 'week', days: ['fre'], time: '08:00', every: 1, from: '2026-12-22' })).toBeNull();
    expect(readPlan({ type: 'week', days: ['fri'], time: '08:00', every: 3, from: '2026-12-22' })).toBeNull();
    expect(readPlan({ type: 'once', at: '17:00' })).toBeNull();
    expect(readPlan('daily')).toBeNull();
  });
});

test('a plan in words', () => {
  const now = at('2026-12-22T08:14');
  const words = (plan: Plan): string => planWords(plan, now, BERLIN);
  expect(words(week('mon,tue,wed,thu,fri'))).toBe('Weekdays at 08:00');
  expect(words(week('mon,tue,wed,thu,fri,sat,sun'))).toBe('Every day at 08:00');
  expect(words(week('sun,sat'))).toBe('Weekends at 08:00');
  expect(words(week('mon'))).toBe('Every Monday at 08:00');
  expect(words(week('fri,mon,wed'))).toBe('Every Monday, Wednesday and Friday at 08:00');
  expect(words(week('tue', '09:30', 2))).toBe('Every second Tuesday at 09:30');
  expect(words(week('tue,thu', '09:30', 2))).toBe('Every second week on Tuesday and Thursday at 09:30');
  expect(words({ type: 'every', minutes: 60 })).toBe('Every hour');
  expect(words({ type: 'every', minutes: 90 })).toBe('Every 90 minutes');
  expect(words({ type: 'every', minutes: 1440 })).toBe('Every day');
  expect(words({ type: 'every', minutes: 4320 })).toBe('Every 3 days');
  expect(words({ type: 'month', day: 1, time: '09:00' })).toBe('Monthly on the 1st at 09:00');
  expect(words({ type: 'month', day: 12, time: '09:00' })).toBe('Monthly on the 12th at 09:00');
  expect(words({ type: 'month', day: 31, time: '09:00' })).toBe('On the last day of each month at 09:00');
  expect(words({ type: 'year', month: 12, day: 24, time: '18:00' })).toBe('Every year on Dec 24 at 18:00');
});

test('a single time in words: near days by their name, for a model always with its date', () => {
  const now = at('2026-12-22T08:14');
  const once = (day: string): Plan => ({ type: 'once', at: at(`${day}T17:00`) });
  const words = (day: string): string => planWords(once(day), now, BERLIN);
  expect(words('2026-12-22')).toBe('Today at 17:00');
  expect(words('2026-12-23')).toBe('Tomorrow at 17:00');
  expect(words('2026-12-21')).toBe('Yesterday at 17:00');
  expect(words('2026-12-28')).toBe('Monday at 17:00');
  expect(words('2026-12-16')).toBe('Wednesday at 17:00');
  expect(words('2026-12-29')).toBe('Tue, Dec 29 at 17:00');
  expect(words('2027-01-05')).toBe('Tue, Jan 5, 2027 at 17:00');
  expect(planLabel(once('2026-12-23'), now, BERLIN)).toBe('Wednesday 23 December at 17:00');
  expect(planLabel(once('2027-01-05'), now, BERLIN)).toBe('Tuesday 5 January 2027 at 17:00');
  expect(planLabel({ type: 'every', minutes: 60 }, now, BERLIN)).toBe('Every hour');
});
