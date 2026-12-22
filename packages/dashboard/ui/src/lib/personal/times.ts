/** Moments in words, in the user's zone: "today at 17:00", "in 20 minutes", "Friday at 08:00". */

import { useMemo } from 'react';

import { dateIn, localOf, momentAt, storedMoment, zoneOf } from '../../../../src/personal/zone-time.js';
import { useMinute } from './minute';
import { dayWords, momentWords } from './moment-words';
import { usePersonalValue } from './state';

export { dayWords, momentWords } from './moment-words';

const MINUTE_MS = 60_000;
const HOUR_MS = 60 * MINUTE_MS;

function count(n: number, unit: string): string {
  return `${n} ${unit}${n === 1 ? '' : 's'}`;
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

/** A line that names a day: "Today", "Friday", "Tue, Dec 1". */
export function dayLine(at: number, now: number, zone: string): string {
  const words = dayWords(at, now, zone);
  return words.charAt(0).toUpperCase() + words.slice(1);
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
  /**
   * The words of a clock time in the user's zone, `2026-12-25T17:00`, as a tool's result has it. A day that is over has
   * its date: "Reminder set for Friday" would be the coming one.
   */
  local: (text: string) => string;
}

export function timeWords(now: number, zone: string): TimeWords {
  const today = dateIn(now, zone);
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
    local: (text) => {
      const at = momentAt(text.slice(0, 10), text.slice(11), zone);
      return text.slice(0, 10) < today ? storedMoment(at, now, zone) : momentWords(at, now, zone);
    },
  };
}

/** The words of now, in the zone of Personal, also of one on another computer. The reader renders again when a minute ends. */
export function useTimes(): TimeWords {
  const now = useMinute();
  const zone = zoneOf(usePersonalValue((state) => state?.zone ?? null));
  return useMemo(() => timeWords(now, zone), [now, zone]);
}
