/** Moments in words, in the user's zone: "today 17:00", "in 20 minutes", "Friday 08:00". */

import { useMemo } from 'react';

import {
  addDays,
  dateIn,
  dayInWords,
  dayNumber,
  localOf,
  momentAt,
  MONTH_NAMES,
  partsOf,
  WEEKDAY_NAMES,
  weekdayOf,
  zoneOf,
} from '../../../../src/personal/zone-time.js';
import { useSettings } from './lists';
import { useMinute } from './minute';

const MINUTE_MS = 60_000;
const HOUR_MS = 60 * MINUTE_MS;

function count(n: number, unit: string): string {
  return `${n} ${unit}${n === 1 ? '' : 's'}`;
}

/** "24 December", with the year when it is not this one. */
function dateWords(date: string, today: string): string {
  const { year, month, day } = partsOf(date);
  const words = `${day} ${MONTH_NAMES[month - 1]}`;
  return year === partsOf(today).year ? words : `${words} ${year}`;
}

/** "today", "yesterday", "tomorrow", "Friday" for the six days on each side, else "24 December". */
export function dayWords(at: number, now: number, zone: string): string {
  const date = dateIn(at, zone);
  const today = dateIn(now, zone);
  const away = dayNumber(date) - dayNumber(today);
  if (away === 0) return 'today';
  if (away === 1) return 'tomorrow';
  if (away === -1) return 'yesterday';
  return Math.abs(away) < 7 ? WEEKDAY_NAMES[weekdayOf(date)]! : dateWords(date, today);
}

/** "today 17:00", "Friday 08:00", "24 December 08:00". */
export function momentWords(at: number, now: number, zone: string): string {
  return `${dayWords(at, now, zone)} ${localOf(at, zone).time}`;
}

/** The time of something to come: "in 20 minutes" within the hour, else as {@link momentWords}. "now" when it is due. */
export function aheadWords(at: number, now: number, zone: string): string {
  if (at <= now) return 'now';
  if (at - now < HOUR_MS) return `in ${count(Math.max(1, Math.round((at - now) / MINUTE_MS)), 'minute')}`;
  return momentWords(at, now, zone);
}

/** The time of something that was: "just now", "4 minutes ago", "3 hours ago", else as {@link momentWords}. */
export function agoWords(at: number, now: number, zone: string): string {
  const past = now - at;
  if (past < MINUTE_MS) return 'just now';
  if (past < HOUR_MS) return `${count(Math.floor(past / MINUTE_MS), 'minute')} ago`;
  if (past < 12 * HOUR_MS && dateIn(at, zone) === dateIn(now, zone)) {
    return `${count(Math.floor(past / HOUR_MS), 'hour')} ago`;
  }
  return momentWords(at, now, zone);
}

/** A line that names a day: "Today", "Yesterday", "Tuesday 22 December". */
export function dayLine(at: number, now: number, zone: string): string {
  const date = dateIn(at, zone);
  const today = dateIn(now, zone);
  if (date === today) return 'Today';
  if (date === addDays(today, -1)) return 'Yesterday';
  if (date === addDays(today, 1)) return 'Tomorrow';
  return dayInWords(date, partsOf(today).year);
}

export interface TimeWords {
  /** To the minute. */
  now: number;
  zone: string;
  /** "17:00" */
  clock: (at: number) => string;
  /** `2026-12-22`: equal for two moments of one day. */
  date: (at: number) => string;
  day: (at: number) => string;
  dayLine: (at: number) => string;
  moment: (at: number) => string;
  ahead: (at: number) => string;
  ago: (at: number) => string;
  /** The words of a clock time in the user's zone, `2026-12-25T17:00`, as a tool's result has it. */
  local: (text: string) => string;
}

export function timeWords(now: number, zone: string): TimeWords {
  return {
    now,
    zone,
    clock: (at) => localOf(at, zone).time,
    date: (at) => dateIn(at, zone),
    day: (at) => dayWords(at, now, zone),
    dayLine: (at) => dayLine(at, now, zone),
    moment: (at) => momentWords(at, now, zone),
    ahead: (at) => aheadWords(at, now, zone),
    ago: (at) => agoWords(at, now, zone),
    local: (text) => momentWords(momentAt(text.slice(0, 10), text.slice(11), zone), now, zone),
  };
}

/** The words of now, in the zone of the settings. The reader renders again when a minute ends. */
export function useTimes(): TimeWords {
  const now = useMinute();
  const zone = zoneOf(useSettings().data?.timeZone ?? null);
  return useMemo(() => timeWords(now, zone), [now, zone]);
}
