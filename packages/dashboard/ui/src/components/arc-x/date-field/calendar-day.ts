/**
 * Days of the Gregorian calendar as a year, a month from 1 and a day: never a time stamp, so no time zone moves them.
 * The engine (`crates/mlx-genui/src/date.rs`) and the phone read and write the same text.
 */

export interface Month {
  year: number;
  /** 1 to 12. */
  month: number;
}

export interface Day extends Month {
  day: number;
}

export const MONTH_NAMES = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
] as const;

export const WEEKDAY_NAMES = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'] as const;

const FIRST_YEAR = 1;
const LAST_YEAR = 9999;
/** Days of a 400-year cycle, and from the day the cycles count from (0000-03-01) to 1970-01-01. */
const CYCLE = 146_097;
const TO_1970 = 719_468;

export function monthDays({ year, month }: Month): number {
  if (month === 2) return year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0) ? 29 : 28;
  return month === 4 || month === 6 || month === 9 || month === 11 ? 30 : 31;
}

/** The number in `text` from `from` up to `to`, or NaN when one of them is not a digit. */
export function digitsAt(text: string, from: number, to: number): number {
  let out = 0;
  for (let i = from; i < to; i += 1) {
    const digit = text.charCodeAt(i) - 48;
    if (!(digit >= 0 && digit <= 9)) return Number.NaN;
    out = out * 10 + digit;
  }
  return out;
}

const pad = (value: number, size: number): string => String(value).padStart(size, '0');

/** `YYYY-MM-DD` in exactly this form, a real day of the years 1 to 9999; else null. */
export function parseDay(text: string): Day | null {
  if (text.length !== 10 || text[4] !== '-' || text[7] !== '-') return null;
  const day: Day = { year: digitsAt(text, 0, 4), month: digitsAt(text, 5, 7), day: digitsAt(text, 8, 10) };
  const good = day.year >= FIRST_YEAR && day.month >= 1 && day.month <= 12 && day.day >= 1 && day.day <= monthDays(day);
  return good ? day : null;
}

/** The day as `YYYY-MM-DD`. */
export function dayText({ year, month, day }: Day): string {
  return `${pad(year, 4)}-${pad(month, 2)}-${pad(day, 2)}`;
}

/** Days from 1970-01-01. The year starts on March 1 here, so a leap day is the last day of its year. */
export function dayNumber({ year, month, day }: Day): number {
  const from = month <= 2 ? year - 1 : year;
  const cycle = Math.floor(from / 400);
  const ofCycle = from - cycle * 400;
  const ofYear = Math.floor((153 * ((month + 9) % 12) + 2) / 5) + day - 1;
  return cycle * CYCLE + ofCycle * 365 + Math.floor(ofCycle / 4) - Math.floor(ofCycle / 100) + ofYear - TO_1970;
}

export function dayOfNumber(number: number): Day {
  const days = number + TO_1970;
  const cycle = Math.floor(days / CYCLE);
  const ofCycle = days - cycle * CYCLE;
  const year = Math.floor(
    (ofCycle - Math.floor(ofCycle / 1460) + Math.floor(ofCycle / 36_524) - Math.floor(ofCycle / 146_096)) / 365,
  );
  const ofYear = ofCycle - (365 * year + Math.floor(year / 4) - Math.floor(year / 100));
  const fromMarch = Math.floor((5 * ofYear + 2) / 153);
  const month = ((fromMarch + 2) % 12) + 1;
  return {
    year: year + cycle * 400 + (month <= 2 ? 1 : 0),
    month,
    day: ofYear - Math.floor((153 * fromMarch + 2) / 5) + 1,
  };
}

/** 0 is Sunday. */
export function weekdayOf(day: Day): number {
  // 1970-01-01 was a Thursday.
  return (((dayNumber(day) + 4) % 7) + 7) % 7;
}

/** `Jan 5, 2027`, the text of `format(x, "date")`. */
export function showDay({ year, month, day }: Day): string {
  return `${MONTH_NAMES[month - 1]!.slice(0, 3)} ${day}, ${year}`;
}

/** `Tuesday, January 5, 2027`, for a screen reader. */
export function sayDay(day: Day): string {
  return `${WEEKDAY_NAMES[weekdayOf(day)]}, ${MONTH_NAMES[day.month - 1]} ${day.day}, ${day.year}`;
}

/** `January 2027` */
export function showMonth({ year, month }: Month): string {
  return `${MONTH_NAMES[month - 1]} ${year}`;
}

/** The day `by` days later. */
export function addDays(day: Day, by: number): Day {
  return dayOfNumber(dayNumber(day) + by);
}

/** The month `by` months later. */
export function addMonths({ year, month }: Month, by: number): Month {
  const months = year * 12 + month - 1 + by;
  const at = Math.floor(months / 12);
  return { year: at, month: months - at * 12 + 1 };
}

/** The same day `by` months later, or the last day of a shorter month: January 31 and one month is February 28. */
export function shiftMonths(day: Day, by: number): Day {
  const to = addMonths(day, by);
  return { ...to, day: Math.min(day.day, monthDays(to)) };
}

export interface DayLimits {
  min?: Day;
  max?: Day;
}

export function inLimits(day: Day, { min, max }: DayLimits): boolean {
  if (day.year < FIRST_YEAR || day.year > LAST_YEAR) return false;
  const at = dayNumber(day);
  return (min === undefined || at >= dayNumber(min)) && (max === undefined || at <= dayNumber(max));
}

/** The day, or the limit it is past. */
export function clampDay(day: Day, { min, max }: DayLimits): Day {
  const first = min ?? { year: FIRST_YEAR, month: 1, day: 1 };
  const last = max ?? { year: LAST_YEAR, month: 12, day: 31 };
  if (dayNumber(day) <= dayNumber(first)) return first;
  return dayNumber(day) >= dayNumber(last) ? last : day;
}

const monthIndex = ({ year, month }: Month): number => year * 12 + month;

/** The month, or the month of the limit it is past. */
export function clampMonth(month: Month, limits: DayLimits): Month {
  const first = clampDay({ year: FIRST_YEAR, month: 1, day: 1 }, limits);
  const last = clampDay({ year: LAST_YEAR, month: 12, day: 31 }, limits);
  if (monthIndex(month) <= monthIndex(first)) return { year: first.year, month: first.month };
  return monthIndex(month) >= monthIndex(last) ? { year: last.year, month: last.month } : month;
}

/** Six weeks from the Sunday on or before the first of the month, so every month is as high as the others. */
export function monthGrid(month: Month): Day[][] {
  const first: Day = { ...month, day: 1 };
  const start = dayNumber(first) - weekdayOf(first);
  return Array.from({ length: 6 }, (_, week) =>
    Array.from({ length: 7 }, (_unused, day) => dayOfNumber(start + week * 7 + day)),
  );
}

const YEARS_BACK = 100;
const YEARS_AHEAD = 10;

/**
 * The years of the year reel: 100 back to 10 ahead of today, cut or widened to the limits, and to the years in `shown`
 * (the date that is set, the month on view). A limit that leaves nothing of them moves the other end along.
 */
export function yearRange(
  today: Day,
  { min, max }: DayLimits,
  shown: readonly number[] = [],
): { first: number; last: number } {
  let first = min?.year ?? today.year - YEARS_BACK;
  let last = max?.year ?? today.year + YEARS_AHEAD;
  if (first > last) {
    if (max === undefined) last = first + YEARS_AHEAD;
    else first = last - YEARS_BACK;
  }
  for (const year of shown) {
    first = Math.min(first, year);
    last = Math.max(last, year);
  }
  return { first: Math.max(FIRST_YEAR, first), last: Math.min(LAST_YEAR, last) };
}

/** The day on the clock of this computer. */
export function dayOfClock(now: Date): Day {
  return { year: now.getFullYear(), month: now.getMonth() + 1, day: now.getDate() };
}
