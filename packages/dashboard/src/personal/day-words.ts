/**
 * The day words of the tools. A model never works out a date: it writes `today`, `fri`, `+3d` or `+2wd`, and the
 * moment comes from the clock and the zone here. The answer always names the weekday, so a wrong word is seen at once.
 */

import { DAY_MINUTES } from './plan.js';
import { WEEKDAYS, type PersonalSettings, type Plan, type Weekday, type When } from './types.js';
import {
  addDays,
  dateIn,
  dateText,
  dayLabel,
  dayNumber,
  daysInMonth,
  endOfDay,
  isClock,
  isDate,
  localOf,
  momentAt,
  offsetText,
  partsOf,
  startOfDay,
  weekdayOf,
} from './zone-time.js';

/** A day without a time. */
export const DAY_TIME = '09:00';
export const EVENING_TIME = '19:00';
/** The end of the quiet hours when they are off. */
export const MORNING_TIME = '08:00';
const DAYS_MAX = 3_660;
const HOUR_MS = 3_600_000;

const WEEKDAY_WORDS: Readonly<Record<string, Weekday>> = {
  mon: 'mon',
  monday: 'mon',
  mondays: 'mon',
  tue: 'tue',
  tues: 'tue',
  tuesday: 'tue',
  tuesdays: 'tue',
  wed: 'wed',
  weds: 'wed',
  wednesday: 'wed',
  wednesdays: 'wed',
  thu: 'thu',
  thur: 'thu',
  thurs: 'thu',
  thursday: 'thu',
  thursdays: 'thu',
  fri: 'fri',
  friday: 'fri',
  fridays: 'fri',
  sat: 'sat',
  saturday: 'sat',
  saturdays: 'sat',
  sun: 'sun',
  sunday: 'sun',
  sundays: 'sun',
};

function weekdayWord(word: string): Weekday | null {
  return Object.hasOwn(WEEKDAY_WORDS, word) ? WEEKDAY_WORDS[word]! : null;
}

function flat(text: string): string {
  return text.trim().toLowerCase().replace(/\s+/g, ' ');
}

// ---- One day -----------------------------------------------------------------------------------------------------

export interface DayClock {
  now: number;
  zone: string;
}

/** A clock time as `HH:MM`: `8:00`, `17:30`, `5pm`, `5:30 pm`, `noon`; null for anything else. */
export function readTime(text: string): string | null {
  const word = flat(text);
  if (word === 'noon') return '12:00';
  if (word === 'midnight') return '00:00';
  const match = /^(\d{1,2})(?::(\d{2}))?(?::00)? ?(am|pm|a\.m\.|p\.m\.)?$/.exec(word);
  if (match === null) return null;
  const [, hourText, minute, half] = match;
  let hour = Number(hourText);
  if (half === undefined) {
    if (minute === undefined) return null;
  } else {
    if (hour < 1 || hour > 12) return null;
    hour = (hour % 12) + (half.startsWith('p') ? 12 : 0);
  }
  const clock = `${String(hour).padStart(2, '0')}:${minute ?? '00'}`;
  return isClock(clock) ? clock : null;
}

/**
 * The date of a day word: `today`, `tomorrow`, `fri`, `next monday`, `+3d`, `-1d`, `+2wd` (working days), `+1w`,
 * `2026-12-24`. A weekday is the next such day, and today when `time` is still ahead (or not given); `next` never
 * means today.
 */
export function readDay(text: string, clock: DayClock, time: string | null = null): string | null {
  const word = flat(text);
  const today = dateIn(clock.now, clock.zone);
  if (isDate(word)) return word;
  if (word === 'today' || word === 'tonight' || word === 'this evening') return today;
  if (word === 'tomorrow') return addDays(today, 1);
  if (word === 'yesterday') return addDays(today, -1);
  if (word === 'next week') return addDays(today, 7);
  const isNext = word.startsWith('next ');
  const weekday = weekdayWord(word.replace(/^(?:next|this|on) /, ''));
  if (weekday !== null) {
    const ahead = (WEEKDAYS.indexOf(weekday) - weekdayOf(today) + 7) % 7;
    const passed = time !== null && momentAt(today, time, clock.zone) <= clock.now;
    return addDays(today, ahead === 0 && (isNext || passed) ? 7 : ahead);
  }
  return stepsAway(word, today);
}

/** No `m`: it can mean minutes. */
const UNIT_WORDS: Readonly<Record<string, 'd' | 'w' | 'wd' | 'mo' | 'y'>> = {
  d: 'd',
  day: 'd',
  days: 'd',
  w: 'w',
  week: 'w',
  weeks: 'w',
  wd: 'wd',
  'working day': 'wd',
  'working days': 'wd',
  mo: 'mo',
  month: 'mo',
  months: 'mo',
  year: 'y',
  years: 'y',
};

/** `+3d`, `-1d`, `+2wd`, `+1w`, `+6 months`, and the long form `in 3 days`. */
function stepsAway(word: string, today: string): string | null {
  const match = /^(\+|-|in )? ?(\d{1,4}) ?([a-z]+(?: [a-z]+)?)$/.exec(word);
  if (match === null) return null;
  const [, sign, size, unitWord] = match;
  const unit = Object.hasOwn(UNIT_WORDS, unitWord!) ? UNIT_WORDS[unitWord!] : undefined;
  if (unit === undefined) return null;
  const count = Number(size) * (sign === '-' ? -1 : 1);
  if (unit === 'mo' || unit === 'y') return monthsAway(today, unit === 'y' ? count * 12 : count);
  const days = unit === 'w' ? count * 7 : count;
  if (Math.abs(days) > DAYS_MAX) return null;
  return unit === 'wd' ? workingDay(today, count) : addDays(today, days);
}

/** The same day of that month, or its last one when it is shorter. */
export function monthsAway(from: string, count: number): string | null {
  const { year, month, day } = partsOf(from);
  const months = year * 12 + month - 1 + count;
  const [toYear, toMonth] = [Math.floor(months / 12), (months % 12) + 1];
  const date = dateText(toYear, toMonth, Math.min(day, daysInMonth(toYear, toMonth)));
  return Math.abs(dayNumber(date) - dayNumber(from)) > DAYS_MAX ? null : date;
}

/** Monday to Friday. No calendar of holidays is asked. */
function workingDay(from: string, count: number): string {
  let date = from;
  const step = count < 0 ? -1 : 1;
  for (let left = Math.abs(count); left > 0;) {
    date = addDays(date, step);
    if (weekdayOf(date) < 5) left--;
  }
  return date;
}

/** `fri 18:00`, `2027-01-09`, `tomorrow at 5pm`, `2026-12-24T18:00`, `18:00`: the two words of one text. */
export function splitDay(text: string): { day: string | null; time: string | null } | null {
  const words = flat(text).replace(/^by /, '');
  if (words === '') return null;
  const stamp = /^(\d{4}-\d{2}-\d{2})t(\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?$/.exec(words);
  if (stamp !== null) return { day: stamp[1]!, time: stamp[2]! };
  if (readTime(words) !== null) return { day: null, time: readTime(words) };
  // The time stands last: the longest end that reads as one.
  const parts = words.split(' ');
  for (const size of [2, 1]) {
    if (parts.length <= size) continue;
    const time = readTime(parts.slice(-size).join(' '));
    if (time === null) continue;
    const day = parts.slice(0, -size);
    if (day.at(-1) === 'at' || day.at(-1) === 'by') day.pop();
    return { day: day.join(' ').replace(/,$/, ''), time };
  }
  return { day: words, time: null };
}

/** `3 days`, `3d`: a whole number and the word after it. */
function counted(text: string): { count: number; unit: string } | null {
  let end = 0;
  while (end < 4 && text[end]! >= '0' && text[end]! <= '9') end++;
  const unit = text.slice(end).trim();
  return end === 0 || unit === '' ? null : { count: Number(text.slice(0, end)), unit };
}

const MINUTES: ReadonlyMap<string, number> = new Map([
  ...['m', 'min', 'mins', 'minute', 'minutes'].map((word) => [word, 1] as const),
  ...['h', 'hr', 'hrs', 'hour', 'hours'].map((word) => [word, 60] as const),
]);

/** The minutes of `+1h`, `+90m`, `in 2 hours` or `an hour`; null for anything else. A number alone has no unit. */
export function minutesAhead(text: string): number | null {
  const word = flat(text);
  const start = ['+', 'in '].find((one) => word.startsWith(one)) ?? '';
  const size = word.slice(start.length).trim();
  const read = counted(size.startsWith('an ') ? `1 ${size.slice(3)}` : size);
  const minutes = read === null ? 0 : read.count * (MINUTES.get(read.unit) ?? 0);
  return minutes > 0 ? minutes : null;
}

// ---- Moments -----------------------------------------------------------------------------------------------------

export type Moment = { ok: true; at: number; date: string; time: string } | { ok: false; why: 'day' | 'time' | 'past' };

/**
 * The moment of `day`, `time` and `inMinutes` of a tool call. A day without a time is 09:00 and `tonight` 19:00. A
 * time without a day is its next one, today or tomorrow. `usual` replaces 09:00.
 */
export function readMoment(
  input: { day?: string | null; time?: string | null; inMinutes?: number | null },
  clock: DayClock,
  usual = DAY_TIME,
): Moment {
  if (input.inMinutes !== undefined && input.inMinutes !== null) {
    if (!Number.isFinite(input.inMinutes) || input.inMinutes <= 0) return { ok: false, why: 'time' };
    const at = clock.now + Math.round(input.inMinutes) * 60_000;
    return { ok: true, at, ...localOf(at, clock.zone) };
  }
  const split = input.day ? splitDay(input.day) : { day: null, time: null };
  if (split === null) return { ok: false, why: 'day' };
  const given = input.time ? readTime(input.time) : split.time;
  if (given === null && input.time) return { ok: false, why: 'time' };
  if (split.day === null) return given === null ? { ok: false, why: 'day' } : nextClock(given, clock);
  const isEvening = split.day === 'tonight' || split.day === 'this evening';
  const time = given ?? (isEvening ? EVENING_TIME : usual);
  const date = readDay(split.day, clock, time);
  if (date === null) return { ok: false, why: 'day' };
  const at = momentAt(date, time, clock.zone);
  return at > clock.now ? { ok: true, at, date, time } : { ok: false, why: 'past' };
}

function nextClock(time: string, clock: DayClock): Moment {
  const today = dateIn(clock.now, clock.zone);
  const date = momentAt(today, time, clock.zone) > clock.now ? today : addDays(today, 1);
  return { ok: true, at: momentAt(date, time, clock.zone), date, time };
}

/**
 * The last moment of a text such as `fri 18:00` or `2027-01-09`: a day alone counts to its end. Null when it does not
 * parse or has passed.
 */
export function readDeadline(text: string, clock: DayClock): number | null {
  const split = splitDay(text);
  if (split === null) return null;
  const date = split.day === null ? dateIn(clock.now, clock.zone) : readDay(split.day, clock, split.time);
  if (date === null) return null;
  const at = split.time === null ? endOfDay(date, clock.zone) : momentAt(date, split.time, clock.zone);
  return at > clock.now ? at : null;
}

/** The start of the day of `today`, `yesterday`, `-7d`, `monday` or a date, for a look back; null for a day ahead. */
export function readSince(text: string, clock: DayClock): number | null {
  const word = flat(text);
  const today = dateIn(clock.now, clock.zone);
  const weekday = weekdayWord(word.replace(/^(?:last|on|since) /, ''));
  // Looking back, "monday" is the last one.
  const back = weekday === null ? 0 : (weekdayOf(today) - WEEKDAYS.indexOf(weekday) + 7) % 7;
  const date = weekday === null ? readDay(word, clock) : addDays(today, -back);
  return date === null || date > today ? null : startOfDay(date, clock.zone);
}

/** A {@link When} in the user's zone. */
export function whenAt(when: When, clock: DayClock, quiet: PersonalSettings['quiet']): number {
  const today = dateIn(clock.now, clock.zone);
  switch (when) {
    case 'hour':
      return clock.now + HOUR_MS;
    case 'evening': {
      const evening = momentAt(today, EVENING_TIME, clock.zone);
      return clock.now < evening - HOUR_MS ? evening : clock.now + 2 * HOUR_MS;
    }
    case 'tomorrow':
      return momentAt(addDays(today, 1), quiet.on && isClock(quiet.to) ? quiet.to : MORNING_TIME, clock.zone);
    default:
      return when;
  }
}

// ---- Repeats -----------------------------------------------------------------------------------------------------

/** `nearest`: a form that works and means the same; null when no plan has this rhythm. */
export type Repeat = { ok: true; plan: Plan } | { ok: false; nearest: string | null };

/**
 * The plan of `daily`, `weekdays`, `mon,thu`, `2weeks:tue`, `every 3 days`, `monthly:15`, `monthly:last`, `yearly` or
 * `every:120`. `first`: the first day it may come, which also gives `yearly` its day.
 */
export function readRepeat(text: string, first: { date: string; time: string }, clock: DayClock): Repeat {
  const word = flat(text)
    .replace(/^every (?=[a-z])/, '')
    .replace(/ ?([,:]) ?/g, '$1');
  const plan = repeatPlan(word, first, clock);
  return plan === null ? { ok: false, nearest: nearestRepeat(word, first.date) } : { ok: true, plan };
}

function repeatPlan(word: string, first: { date: string; time: string }, clock: DayClock): Plan | null {
  const { time } = first;
  const { month, day } = partsOf(first.date);
  const each = (days: readonly Weekday[], every: 1 | 2 = 1): Plan => ({
    type: 'week',
    days: [...days],
    time,
    every,
    from: every === 1 ? first.date : firstOf(days, first, clock),
  });
  const own = WEEKDAYS[weekdayOf(first.date)]!;
  if (word === 'daily' || word === 'day') return each(WEEKDAYS);
  if (word === 'weekdays' || word === 'weekday') return each(WEEKDAYS.slice(0, 5));
  if (word === 'weekends' || word === 'weekend') return each(WEEKDAYS.slice(5));
  if (word === 'weekly' || word === 'week') return each([own]);
  if (word === '2weeks') return each([own], 2);
  if (word === 'monthly' || word === 'month') return { type: 'month', day, time };
  if (word === 'yearly' || word === 'year') return { type: 'year', month, day, time };
  if (word === 'hourly' || word === 'hour') return { type: 'every', minutes: 60 };
  if (isLastDay(word)) return { type: 'month', day: 31, time };
  const count = dayCount(word);
  // Weeks where they mean the same: such a plan has its clock time in it.
  if (count === 1) return each(WEEKDAYS);
  if (count === 7 || count === 14) return each([own], count === 7 ? 1 : 2);
  if (count !== null) return count > 0 && count < 7 ? { type: 'every', minutes: count * DAY_MINUTES } : null;
  const [head, rest] = splitOnce(word, ':');
  if (rest === null) {
    const days = dayList(word);
    return days === null ? null : each(days);
  }
  const days = dayList(rest);
  if ((head === 'weekly' || head === 'week') && days !== null) return each(days);
  if (head === '2weeks' && days !== null) return each(days, 2);
  if (!/^\d{1,5}$/.test(rest)) return null;
  if (head === 'monthly' && Number(rest) >= 1 && Number(rest) <= 31) return { type: 'month', day: Number(rest), time };
  return head === 'every' && Number(rest) >= 1 ? { type: 'every', minutes: Number(rest) } : null;
}

/** The days of `every 3 days`, `every:3d` or `3 days`. */
function dayCount(word: string): number | null {
  const start = ['every:', 'every ', 'each '].find((one) => word.startsWith(one)) ?? '';
  const read = counted(word.slice(start.length));
  return read !== null && ['d', 'day', 'days'].includes(read.unit) ? read.count : null;
}

const LAST_DAY = ['on', 'the', 'last', 'day', 'of', 'each', 'every', 'a', 'month', 'monthly'];

/** `monthly:last`, `last day of the month`. The last Friday of a month is another thing. */
function isLastDay(word: string): boolean {
  if (word === 'monthly:-1') return true;
  const words = word.replaceAll(':', ' ').split(' ');
  const isDay = words.includes('last') && (words.includes('day') || words.includes('monthly'));
  return isDay && words.every((one) => LAST_DAY.includes(one));
}

function splitOnce(text: string, mark: string): [string, string | null] {
  const at = text.indexOf(mark);
  return at === -1 ? [text, null] : [text.slice(0, at), text.slice(at + 1)];
}

/** `mon,thu`, `monday and friday`, `mon-wed`. */
function dayList(text: string): Weekday[] | null {
  const days: Weekday[] = [];
  for (const part of text.split(/,| and | & | (?=[a-z])/)) {
    const [head, rest] = splitOnce(part.trim(), '-');
    const first = weekdayWord(head);
    const last = rest === null ? first : weekdayWord(rest);
    if (first === null || last === null) return null;
    for (let i = WEEKDAYS.indexOf(first); ; i = (i + 1) % 7) {
      days.push(WEEKDAYS[i]!);
      if (WEEKDAYS[i] === last) break;
    }
  }
  return WEEKDAYS.filter((day) => days.includes(day));
}

/** The first of the days whose time is still ahead: "every second Tuesday" counts from the next Tuesday. */
function firstOf(days: readonly Weekday[], first: { date: string; time: string }, clock: DayClock): string {
  for (let date = first.date, i = 0; i < 14; i++, date = addDays(date, 1)) {
    if (!days.includes(WEEKDAYS[weekdayOf(date)]!)) continue;
    if (momentAt(date, first.time, clock.zone) > clock.now) return date;
  }
  return first.date;
}

const COUNT_WORDS: ReadonlyMap<string | undefined, number> = new Map([
  ['other', 2],
  ['second', 2],
  ['third', 3],
]);

/** The number of the unit at `at`: `3 weeks`, `2nd day`, `every other month`, `biweekly`. */
function countOf(words: readonly string[], at: number): number {
  if (words[at]?.startsWith('bi')) return 2;
  const before = words.slice(0, Math.max(at, 0)).findLast((word) => !['nd', 'rd', 'th'].includes(word));
  return COUNT_WORDS.get(before) ?? (Number(before) || 1);
}

/** The form that means the same as `word`. Null: another rhythm would only look like an answer. */
function nearestRepeat(word: string, date: string): string | null {
  const words = word.match(/[a-z]+|\d+/g) ?? [];
  const at = (...parts: string[]): number => words.findIndex((one) => parts.some((part) => one.includes(part)));
  const has = (...units: string[]): boolean => words.some((one) => units.includes(one));
  const named = words.map(weekdayWord).filter((day) => day !== null);
  const days = WEEKDAYS.filter((day) => named.includes(day)).join(',') || WEEKDAYS[weekdayOf(date)]!;
  const number = Number(words.find((one) => Number(one) > 0) ?? 0);
  if (has('twice', 'times')) return null;
  if (has('daily')) return 'daily';
  if (at('year', 'annual') !== -1) return countOf(words, at('year', 'annual')) === 1 ? 'yearly' : null;
  if (at('month') !== -1) {
    if (countOf(words, at('month')) !== 1 || named.length > 0) return null;
    if (has('last', 'end')) return 'monthly:last';
    return `monthly:${number >= 1 && number <= 31 ? number : partsOf(date).day}`;
  }
  if (at('hour') !== -1 || has('h', 'hr', 'hrs')) return `every:${Math.max(1, number) * 60}`;
  if (at('minute') !== -1 || has('m', 'min', 'mins')) return `every:${Math.max(15, number)}`;
  const day = words.findIndex((one) => ['d', 'day', 'days'].includes(one));
  const count = countOf(words, day);
  if (day !== -1 && count > 1) return count <= 7 || count === 14 ? `every ${count} days` : null;
  if (at('weekend') !== -1) return 'weekends';
  if (at('weekday', 'workday', 'working', 'business') !== -1) return 'weekdays';
  if (named.length > 0 || at('week') !== -1) {
    const unit = at('week') === -1 ? words.findIndex((one) => weekdayWord(one) !== null) : at('week');
    const weeks = countOf(words, unit);
    return weeks === 1 ? days : weeks === 2 ? `2weeks:${days}` : null;
  }
  return day !== -1 || at('morning', 'evening', 'night') !== -1 ? 'daily' : null;
}

// ---- The clock for a model ---------------------------------------------------------------------------------------

/**
 * The clock lines of a prompt: `Tuesday 2026-12-22, 08:14, Europe/Berlin (UTC+01:00)`, then yesterday and the next
 * seven days with their dates.
 */
export function clockLines(clock: DayClock): string {
  const { date, time } = localOf(clock.now, clock.zone);
  const next = [1, 2, 3, 4, 5, 6, 7].map((days) => dayLabel(addDays(date, days)));
  return [
    `${dayLabel(date)}, ${time}, ${clock.zone} (${offsetText(clock.now, clock.zone)})`,
    `Yesterday was ${dayLabel(addDays(date, -1))}. Next days: ${next.join(', ')}.`,
  ].join('\n');
}
