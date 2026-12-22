/** Times of day as minutes from 00:00, on a clock of 24 hours. The engine and the phone keep the same text, `09:30`. */

import { digitsAt } from '../date-field/calendar-day';

export const TIME_STEPS = [1, 5, 10, 15, 30] as const;
export type TimeStep = (typeof TIME_STEPS)[number];

export const HOURS = 24;

/** `HH:MM` in exactly this form, 00:00 to 23:59; else null. */
export function parseTime(text: string): number | null {
  if (text.length !== 5 || text[2] !== ':') return null;
  const hour = digitsAt(text, 0, 2);
  const minute = digitsAt(text, 3, 5);
  return hour < HOURS && minute < 60 ? hour * 60 + minute : null;
}

export const twoDigits = (value: number): string => String(value).padStart(2, '0');

/** The time as `HH:MM`. */
export function timeText(minutes: number): string {
  return `${twoDigits(Math.floor(minutes / 60))}:${twoDigits(minutes % 60)}`;
}

/** The time at or before `minutes` on the grid of `step` minutes from 00:00. */
export function stepDown(minutes: number, step: TimeStep): number {
  return minutes - (minutes % step);
}

/** The step, or the nearest one a time field has; 5 for no number. */
export function stepOf(value: unknown): TimeStep {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 5;
  let best: TimeStep = 1;
  for (const step of TIME_STEPS) if (Math.abs(step - value) < Math.abs(best - value)) best = step;
  return best;
}

/** What the reels of a field with no time show: the time on this computer's clock, down to the step. */
export function timeOfClock(now: Date, step: TimeStep): number {
  return stepDown(now.getHours() * 60 + now.getMinutes(), step);
}
