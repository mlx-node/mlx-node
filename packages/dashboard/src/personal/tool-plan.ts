/**
 * The plan of a tool call: the day words, times and repeats of the model become a plan and its first time, or a sentence
 * that says how to write it. Code owns every date; the model only copies the words of the user.
 */

import { isDeepStrictEqual } from 'node:util';

import {
  DAY_TIME,
  EVENING_TIME,
  readDay,
  readMoment,
  readRepeat,
  readTime,
  splitDay,
  type DayClock,
} from './day-words.js';
import { isEveryDays, nextTime, timeAfter } from './plan.js';
import { WEEKDAYS, type Plan } from './types.js';
import { dayLabel, localOf, momentAt, partsOf, startOfDay, weekdayOf } from './zone-time.js';

export interface PlanWords {
  day?: string;
  time?: string;
  inMinutes?: number;
  repeat?: string;
}

export interface Planned {
  plan: Plan;
  /** The first time, or null when the plan has none. */
  nextAt: number | null;
}

export interface Refusal {
  code: string;
  sentence: string;
}

export const DAY_SENTENCE =
  'Write "day" as today, tomorrow, a weekday such as fri, +3d, +2wd (working days), +2w, +6 months or a date such as 2026-12-24.';
const NO_SUCH_REPEAT =
  'There is no such repeat. There are daily, weekdays, mon,thu, 2weeks:tue, every 3 days (up to 7), monthly:15, monthly:last, yearly and every:120 (minutes). If none of them is what the user wants, tell them.';
const TIME_SENTENCE = 'Write "time" with hours and minutes, such as 17:00.';
const MINUTE_MS = 60_000;

/** What a model writes for "it does not repeat". */
const NO_REPEAT = ['once', 'no', 'never', 'false'];

export function repeats(words: PlanWords): boolean {
  return words.repeat !== undefined && !NO_REPEAT.includes(words.repeat.trim().toLowerCase());
}

/** `Friday 2026-12-25 17:00`. */
function clockNow(clock: DayClock): string {
  const { date, time } = localOf(clock.now, clock.zone);
  return `${dayLabel(date)}, ${time}`;
}

function wrong(why: 'day' | 'time' | 'past', clock: DayClock): Refusal {
  if (why === 'day') return { code: 'day', sentence: DAY_SENTENCE };
  if (why === 'time') return { code: 'time', sentence: TIME_SENTENCE };
  return { code: 'past', sentence: `That time has passed. It is ${clockNow(clock)} now. Give a later day or time.` };
}

export function isRefusal(value: object): value is Refusal {
  return 'sentence' in value;
}

/** One moment: "at 5 on Friday", "in 20 minutes". */
export function readOnce(words: PlanWords, clock: DayClock): Planned | Refusal {
  const moment = readMoment({ day: words.day, time: words.time, inMinutes: words.inMinutes }, clock);
  if (!moment.ok) return wrong(moment.why, clock);
  return { plan: { type: 'once', at: moment.at }, nextAt: moment.at };
}

/** The first day and the clock time of a plan that repeats; the day may have passed, as a birthday has. */
function readFirst(words: PlanWords, clock: DayClock): { date: string; time: string } | Refusal {
  if (words.inMinutes !== undefined) return localOf(clock.now + words.inMinutes * MINUTE_MS, clock.zone);
  const split = words.day === undefined ? { day: null, time: null } : splitDay(words.day);
  if (split === null) return wrong('day', clock);
  const usual = isEvening(split.day) ? EVENING_TIME : DAY_TIME;
  const time = words.time === undefined ? (split.time ?? usual) : readTime(words.time);
  if (time === null) return wrong('time', clock);
  const date = split.day === null ? localOf(clock.now, clock.zone).date : readDay(split.day, clock, time);
  return date === null ? wrong('day', clock) : { date, time };
}

function isEvening(day: string | null): boolean {
  return day === 'tonight' || day === 'this evening';
}

/** A plan that comes again and again, and its first time from its first day on. */
export function readRepeated(words: PlanWords, clock: DayClock): Planned | Refusal {
  const first = readFirst(words, clock);
  if (isRefusal(first)) return first;
  const read = readRepeat(words.repeat ?? '', first, clock);
  if (!read.ok) {
    return {
      code: 'repeat',
      sentence: read.nearest === null ? NO_SUCH_REPEAT : `Write "repeat" as "${read.nearest}".`,
    };
  }
  const { plan } = read;
  const hasDay = words.day !== undefined || words.inMinutes !== undefined;
  if (plan.type === 'year' && !hasDay) {
    return { code: 'day', sentence: 'Give "day" too: the date it comes each year, such as 2027-05-03.' };
  }
  if (plan.type === 'month' && !hasDay && !/:|last/i.test(words.repeat!)) {
    return { code: 'repeat', sentence: 'Write the day of the month into "repeat", such as "monthly:15".' };
  }
  if (plan.type !== 'every') {
    return { plan, nextAt: nextTime(plan, Math.max(clock.now, startOfDay(first.date, clock.zone) - 1), clock.zone) };
  }
  const hasFirst = words.time !== undefined || hasDay || isEveryDays(plan);
  return { plan, nextAt: beatFrom(plan, hasFirst ? momentAt(first.date, first.time, clock.zone) : clock.now, clock) };
}

/** The first time of a plan of minutes that counts from `at`. */
function beatFrom(plan: Plan, at: number, { now, zone }: DayClock): number | null {
  return at > now ? at : timeAfter(plan, at, now, zone);
}

/** What a plan is without its clock time and its first week; null for one time. */
function beatOf(plan: Plan): unknown {
  if (plan.type === 'once') return null;
  if (plan.type === 'week') return [plan.every, ...plan.days.toSorted()];
  return { ...plan, time: null };
}

/** Both come on the same days, or after the same minutes. */
export function isSameBeat(a: Plan, b: Plan): boolean {
  return beatOf(a) !== null && isDeepStrictEqual(beatOf(a), beatOf(b));
}

/**
 * The plan of a job after "move it to 6" or "make it Tuesday": what the call leaves out stays as it was. A new repeat
 * is a whole new plan that keeps the time. `nextAt`: the next time of the job, null when it has none.
 */
export function changedPlan(old: Plan, words: PlanWords, clock: DayClock, nextAt: number | null): Planned | Refusal {
  if (repeats(words)) {
    const planned = readRepeated(hasTime(words) ? words : { ...words, time: timeOf(old, clock, nextAt) }, clock);
    if (isRefusal(planned)) return planned;
    // "Every second Thursday" or "every 3 days" once more stays in the weeks and on the days that it has.
    const isSame = words.day === undefined && words.inMinutes === undefined && isSameBeat(planned.plan, old);
    if (isSame && old.type !== 'once' && (old.type !== 'every' || (isEveryDays(old) && nextAt !== null))) {
      return movedRepeat(old, { ...words, repeat: undefined }, clock, nextAt);
    }
    if (nextAt === null || words.day !== undefined || hasTime(words)) return planned;
    // The same beat once more moves nothing.
    return old.type === 'every' && isDeepStrictEqual(planned.plan, old) ? { plan: old, nextAt } : planned;
  }
  if (old.type === 'once') return movedOnce(old.at, words, clock);
  if (words.repeat !== undefined) return readOnce(words, clock);
  if (words.inMinutes === undefined) return movedRepeat(old, words, clock, nextAt);
  return { code: 'repeat', sentence: 'It repeats, so it cannot move by minutes. Set a new reminder for one time.' };
}

/** The hour the plan comes at; undefined for one of minutes. */
function timeOf(plan: Plan, { zone }: DayClock, nextAt: number | null): string | undefined {
  if (plan.type === 'once') return localOf(plan.at, zone).time;
  if (plan.type !== 'every') return plan.time;
  return isEveryDays(plan) && nextAt !== null ? localOf(nextAt, zone).time : undefined;
}

/** The call says at what time, in one of its fields. */
function hasTime(words: PlanWords): boolean {
  if (words.time !== undefined || words.inMinutes !== undefined) return true;
  const split = words.day === undefined ? null : splitDay(words.day);
  return split !== null && (split.time !== null || isEvening(split.day));
}

function movedOnce(at: number, words: PlanWords, clock: DayClock): Planned | Refusal {
  const old = localOf(at, clock.zone);
  if (words.day !== undefined) return readOnce(hasTime(words) ? words : { ...words, time: old.time }, clock);
  // A new time alone stays on its day while that is still ahead.
  const sameDay = at > clock.now && words.inMinutes === undefined ? readOnce({ ...words, day: old.date }, clock) : null;
  return sameDay !== null && !isRefusal(sameDay) ? sameDay : readOnce(words, clock);
}

function movedRepeat(
  old: Exclude<Plan, { type: 'once' }>,
  words: PlanWords,
  clock: DayClock,
  nextAt: number | null,
): Planned | Refusal {
  if (old.type === 'every') {
    if (!isEveryDays(old) || nextAt === null) {
      return { code: 'repeat', sentence: `Give "repeat" too, such as "every:${old.minutes}".` };
    }
    const next = localOf(nextAt, clock.zone);
    const day = words.day ?? next.date;
    const first = readFirst(hasTime(words) ? { ...words, day } : { day, time: next.time }, clock);
    if (isRefusal(first)) return first;
    return { plan: old, nextAt: beatFrom(old, momentAt(first.date, first.time, clock.zone), clock) };
  }
  const first = readFirst(hasTime(words) ? words : { ...words, time: old.time }, clock);
  if (isRefusal(first)) return first;
  const plan = words.day === undefined ? { ...old, time: first.time } : onDay(old, first);
  if (plan === null) {
    return {
      code: 'repeat',
      sentence: 'It comes on several days. Give "repeat" with all its days, such as "mon,thu".',
    };
  }
  return { plan, nextAt: nextTime(plan, clock.now, clock.zone) };
}

/** The same repeat on another day; null when a single day cannot say it. */
function onDay(old: Exclude<Plan, { type: 'once' | 'every' }>, first: { date: string; time: string }): Plan | null {
  const { month, day } = partsOf(first.date);
  switch (old.type) {
    case 'week':
      if (old.days.length !== 1) return null;
      return { ...old, days: [WEEKDAYS[weekdayOf(first.date)]!], time: first.time, from: first.date };
    case 'month':
      return { ...old, day, time: first.time };
    case 'year':
      return { ...old, month, day, time: first.time };
  }
}
