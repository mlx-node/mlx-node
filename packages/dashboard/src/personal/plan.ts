/**
 * When a job runs. A plan is local clock time in the user's zone, so 08:00 stays 08:00 when summer time begins or ends.
 * Every time worked out here is a planned time: the same plan gives the same moments whenever it is asked.
 */

import {
  MONITOR_MIN_MINUTES,
  REMINDER_MIN_MINUTES,
  ROUTINE_MIN_MINUTES,
  WEEKDAYS,
  type JobInput,
  type JobKind,
  type JobState,
  type MonitorTarget,
  type Plan,
  type Weekday,
} from './types.js';
import {
  addDays,
  dateIn,
  dateText,
  dayInWords,
  dayNumber,
  daysInMonth,
  isClock,
  isDate,
  localOf,
  momentAt,
  momentWords,
  MONTH_NAMES,
  partsOf,
  WEEKDAY_NAMES,
  weekdayOf,
} from './zone-time.js';

const MINUTE_MS = 60_000;
const DAY_MS = 86_400_000;
export const DAY_MINUTES = 24 * 60;
/** Longer than this between two runs is a plan with days. */
export const EVERY_MAX_MINUTES = 7 * DAY_MINUTES;
const YEARS_AHEAD = 10;
/** A routine later than this is not made up for. */
export const ROUTINE_LATE_MAX_MS = DAY_MS / 2;

// ---- The next time -----------------------------------------------------------------------------------------------

/** The first planned time after `after`; null when there is none. */
export function nextTime(plan: Plan, after: number, zone: string): number | null {
  switch (plan.type) {
    case 'once':
      return plan.at > after ? plan.at : null;
    case 'every':
      return onBeat(plan.minutes, after, 1, zone);
    case 'week':
      return nextOfWeek(plan, after, zone);
    case 'month': {
      const { year, month } = partsOf(dateIn(after, zone));
      return firstAfter(after, 3, (i) => {
        const at = new Date(Date.UTC(year, month - 1 + i, 1));
        return monthDay(at.getUTCFullYear(), at.getUTCMonth() + 1, plan.day, plan.time, zone);
      });
    }
    case 'year': {
      const { year } = partsOf(dateIn(after, zone));
      return firstAfter(after, 3, (i) => monthDay(year + i, plan.month, plan.day, plan.time, zone));
    }
  }
}

/** `every` whole days. Its hour is that of its last time: the plan itself has none. */
export function isEveryDays(plan: Plan): plan is Extract<Plan, { type: 'every' }> {
  return plan.type === 'every' && plan.minutes % DAY_MINUTES === 0;
}

/** `steps` times later. Whole days go by the calendar: 09:00 stays 09:00 when summer time begins or ends. */
function onBeat(minutes: number, from: number, steps: number, zone: string): number {
  if (steps === 0 || minutes % DAY_MINUTES !== 0) return from + steps * minutes * MINUTE_MS;
  const { date, time } = localOf(from, zone);
  return momentAt(addDays(date, (steps * minutes) / DAY_MINUTES), time, zone);
}

/** The steps from `from` to the first time after `now`. Below zero when that one is before `from`. */
function stepsTo(minutes: number, from: number, now: number, zone: string): number {
  let steps = Math.floor((now - from) / (minutes * MINUTE_MS));
  while (onBeat(minutes, from, steps, zone) <= now) steps++;
  return steps;
}

function monthDay(year: number, month: number, day: number, time: string, zone: string): number {
  return momentAt(dateText(year, month, Math.min(day, daysInMonth(year, month))), time, zone);
}

function firstAfter(after: number, tries: number, at: (i: number) => number): number | null {
  for (let i = 0; i < tries; i++) {
    const moment = at(i);
    if (moment > after) return moment;
  }
  return null;
}

/** Nothing comes before the day the plan counts from. */
function nextOfWeek(plan: Extract<Plan, { type: 'week' }>, after: number, zone: string): number | null {
  const today = dateIn(after, zone);
  let date = plan.from > today ? plan.from : today;
  for (let i = 0; i <= 7 * plan.every; i++, date = addDays(date, 1)) {
    if (!plan.days.includes(WEEKDAYS[weekdayOf(date)]!)) continue;
    if (plan.every === 2 && (weekOf(date) - weekOf(plan.from)) % 2 !== 0) continue;
    const at = momentAt(date, plan.time, zone);
    if (at > after) return at;
  }
  return null;
}

/** The number of the week, from Monday to Sunday, that holds the day. */
function weekOf(date: string): number {
  return Math.floor((dayNumber(date) + 3) / 7);
}

/** The next `count` times. */
export function nextTimes(plan: Plan, after: number, zone: string, count = 3): number[] {
  const times: number[] = [];
  let at: number | null = after;
  while (times.length < count) {
    at = nextTime(plan, at, zone);
    if (at === null) break;
    times.push(at);
  }
  return times;
}

/**
 * The newest planned time up to `now`, for a job whose time was `planned`: after days asleep it is told about the last
 * time, not the first one it missed.
 */
export function lastMissed(plan: Plan, planned: number, now: number, zone: string): number {
  if (plan.type === 'once' || planned > now) return planned;
  if (plan.type === 'every') {
    return onBeat(plan.minutes, planned, stepsTo(plan.minutes, planned, now, zone) - 1, zone);
  }
  const window = plan.type === 'week' ? 15 * DAY_MS : plan.type === 'month' ? 63 * DAY_MS : 800 * DAY_MS;
  let last = planned;
  let at = nextTime(plan, Math.max(planned, now - window), zone);
  while (at !== null && at <= now) {
    last = at;
    at = nextTime(plan, at, zone);
  }
  return last;
}

/** The time after a run for `planned`: a plan of minutes keeps its beat and never drifts with a late run. */
export function timeAfter(plan: Plan, planned: number, now: number, zone: string): number | null {
  return plan.type === 'every' ? nextTime(plan, lastMissed(plan, planned, now, zone), zone) : nextTime(plan, now, zone);
}

/**
 * The first time of a job that is turned on now: a monitor looks at once, and a task without a later time starts.
 * `nextAt`: the time the job had until now, or was made for on its card. A plan of whole days has its hour from it.
 */
export function firstTime(
  job: Pick<JobInput, 'kind' | 'plan'> & { state?: JobState; nextAt?: number | null },
  now: number,
  zone: string,
): number | null {
  if (job.kind === 'monitor') return now;
  if (job.kind === 'task') return job.plan.type === 'once' ? Math.max(job.plan.at, now) : now;
  const { plan, state, nextAt = null } = job;
  if (!isEveryDays(plan) || nextAt === null) return nextTime(plan, now, zone);
  // On a card it is the first day that the user named. Else a far one is the time of another plan.
  if (state === 'draft' && nextAt > now) return nextAt;
  return onBeat(plan.minutes, nextAt, stepsTo(plan.minutes, nextAt, now, zone), zone);
}

// ---- Checks ------------------------------------------------------------------------------------------------------

/** The plan in a body of a request or in a row; null when it has another shape. Values are checked by {@link planProblem}. */
export function readPlan(raw: unknown): Plan | null {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return null;
  const { type, at, days, time, every, from, day, month, minutes } = raw as Record<string, unknown>;
  switch (type) {
    case 'once':
      return typeof at === 'number' && Number.isFinite(at) ? { type, at: Math.round(at) } : null;
    case 'week': {
      if (!Array.isArray(days) || typeof time !== 'string' || typeof from !== 'string') return null;
      if (every !== 1 && every !== 2) return null;
      if (!days.every((item): item is Weekday => (WEEKDAYS as readonly unknown[]).includes(item))) return null;
      return { type, days: WEEKDAYS.filter((item) => days.includes(item)), time, every, from };
    }
    case 'month':
      return typeof day === 'number' && typeof time === 'string' ? { type, day, time } : null;
    case 'year':
      if (typeof month !== 'number' || typeof day !== 'number' || typeof time !== 'string') return null;
      return { type, month, day, time };
    case 'every':
      return typeof minutes === 'number' ? { type, minutes } : null;
    default:
      return null;
  }
}

/** A full sentence when the plan can never work for this kind of job; null when it can. */
export function planProblem(
  job: { kind: JobKind; plan: Plan; target?: MonitorTarget | null },
  now: number,
  zone: string,
): string | null {
  const { kind, plan } = job;
  if (kind === 'task' && plan.type !== 'once')
    return 'A task runs once. Make a routine for something that comes again.';
  if (kind === 'monitor' && plan.type === 'once') return 'A monitor looks again and again. Choose how often it looks.';
  switch (plan.type) {
    case 'once':
      return onceProblem(kind, plan.at, now);
    case 'every':
      return everyProblem(kind, plan.minutes, job.target ?? null);
    case 'week':
      if (plan.days.length === 0) return 'Choose at least one day of the week.';
      if (!isDate(plan.from)) return 'The first day must be a date.';
      break;
    case 'month':
      if (!Number.isInteger(plan.day) || plan.day < 1 || plan.day > 31)
        return 'Choose a day of the month from 1 to 31.';
      break;
    case 'year':
      if (!Number.isInteger(plan.month) || plan.month < 1 || plan.month > 12) return 'Choose a month from 1 to 12.';
      // 2028 has a 29 February.
      if (!Number.isInteger(plan.day) || plan.day < 1 || plan.day > daysInMonth(2028, plan.month)) {
        return `${MONTH_NAMES[plan.month - 1]} has no such day.`;
      }
  }
  if (!isClock(plan.time)) return 'Write the time with hours and minutes, for example 08:00.';
  return nextTime(plan, now, zone) === null ? 'This plan has no next time.' : null;
}

function onceProblem(kind: JobKind, at: number, now: number): string | null {
  if (!Number.isFinite(at)) return 'Choose a day and a time.';
  // A task whose time passed starts at once.
  if (at <= now) return kind === 'task' ? null : 'This time has passed. Choose a later one.';
  return at - now > YEARS_AHEAD * 366 * DAY_MS ? 'This is more than ten years away. Choose an earlier day.' : null;
}

function everyProblem(kind: JobKind, minutes: number, target: MonitorTarget | null): string | null {
  if (!Number.isInteger(minutes) || minutes < 1) return 'Choose a whole number of minutes.';
  if (minutes > EVERY_MAX_MINUTES) return 'The longest repeat is 7 days. Choose days of the week or of the month.';
  const [least, what] = shortestRepeat(kind, target);
  return minutes < least ? `${what} at most every ${durationText(least)}.` : null;
}

function shortestRepeat(kind: JobKind, target: MonitorTarget | null): [number, string] {
  if (kind === 'reminder') return [REMINDER_MIN_MINUTES, 'A reminder can come'];
  if (kind !== 'monitor' || target === null) return [ROUTINE_MIN_MINUTES, 'A routine can run'];
  const what = { page: 'a page', search: 'search results', feed: 'a feed', folder: 'a folder' }[target.type];
  return [MONITOR_MIN_MINUTES[target.type], `A monitor can look at ${what}`];
}

// ---- Words -------------------------------------------------------------------------------------------------------

/** For the user, now: `Weekdays at 08:00`, `Every hour`, `Tomorrow at 17:00`, `Fri, Dec 25 at 17:00`. */
export function planWords(plan: Plan, now: number, zone: string): string {
  return plan.type === 'once' ? capital(momentWords(plan.at, now, zone)) : repeatWords(plan);
}

/**
 * For a model and for a file, which are read again on another day: a single time has its date, `Friday 25 December at
 * 17:00`, with the year only when it is another one.
 */
export function planLabel(plan: Plan, now: number, zone: string): string {
  if (plan.type !== 'once') return repeatWords(plan);
  const { date, time } = localOf(plan.at, zone);
  return `${dayInWords(date, partsOf(dateIn(now, zone)).year)} at ${time}`;
}

function capital(words: string): string {
  return words[0]!.toUpperCase() + words.slice(1);
}

function repeatWords(plan: Exclude<Plan, { type: 'once' }>): string {
  switch (plan.type) {
    case 'every':
      return `Every ${durationText(plan.minutes)}`;
    case 'week':
      return `${weekWords(plan.days, plan.every)} at ${plan.time}`;
    case 'month':
      return plan.day === 31
        ? `On the last day of each month at ${plan.time}`
        : `Monthly on the ${ordinal(plan.day)} at ${plan.time}`;
    case 'year':
      return `Every year on ${MONTH_NAMES[plan.month - 1]!.slice(0, 3)} ${plan.day} at ${plan.time}`;
  }
}

function weekWords(given: readonly Weekday[], every: 1 | 2): string {
  const days = WEEKDAYS.filter((day) => given.includes(day));
  const names = days.map((day) => WEEKDAY_NAMES[WEEKDAYS.indexOf(day)]!);
  const key = days.join();
  const group =
    key === WEEKDAYS.join()
      ? 'every day'
      : key === 'mon,tue,wed,thu,fri'
        ? 'weekdays'
        : key === 'sat,sun'
          ? 'weekends'
          : null;
  if (every === 2) {
    if (group !== null) return `Every second week, ${group}`;
    return names.length === 1 ? `Every second ${names[0]}` : `Every second week on ${listWords(names)}`;
  }
  return group === null ? `Every ${listWords(names)}` : capital(group);
}

function listWords(words: readonly string[]): string {
  return words.length < 2 ? words.join('') : `${words.slice(0, -1).join(', ')} and ${words[words.length - 1]}`;
}

function ordinal(n: number): string {
  const teen = n % 100 >= 11 && n % 100 <= 13;
  return `${n}${(teen ? undefined : ['th', 'st', 'nd', 'rd'][n % 10]) ?? 'th'}`;
}

/** What stands after "every": `90 minutes`, `2 hours`, `day`. */
function durationText(minutes: number): string {
  const [size, unit] =
    minutes % 10_080 === 0
      ? [minutes / 10_080, 'week']
      : minutes % 1_440 === 0
        ? [minutes / 1_440, 'day']
        : minutes % 60 === 0
          ? [minutes / 60, 'hour']
          : [minutes, 'minute'];
  return size === 1 ? unit : `${size} ${unit}s`;
}
