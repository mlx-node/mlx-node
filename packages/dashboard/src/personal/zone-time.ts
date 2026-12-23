/**
 * Clock time in a zone, with `Intl` alone. A day is `YYYY-MM-DD`, a clock `HH:MM`, and a moment is epoch ms. The zone's
 * own rules decide what a day is: its length, and which clock times it has.
 */

const DAY_MS = 86_400_000;

export const WEEKDAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'] as const;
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

// ---- Zones -------------------------------------------------------------------------------------------------------

const formats = new Map<string, Intl.DateTimeFormat>();

function formatOf(zone: string): Intl.DateTimeFormat {
  let format = formats.get(zone);
  if (format === undefined) {
    format = new Intl.DateTimeFormat('en-US', {
      timeZone: zone,
      calendar: 'gregory',
      numberingSystem: 'latn',
      hourCycle: 'h23',
      year: 'numeric',
      month: 'numeric',
      day: 'numeric',
      hour: 'numeric',
      minute: 'numeric',
      second: 'numeric',
    });
    formats.set(zone, format);
  }
  return format;
}

export function isZone(zone: string): boolean {
  try {
    formatOf(zone);
    return true;
  } catch {
    return false;
  }
}

/** The zone of the settings, else the computer's. */
export function zoneOf(setting: string | null): string {
  if (setting !== null && isZone(setting)) return setting;
  return Intl.DateTimeFormat().resolvedOptions().timeZone;
}

/** What to add to UTC at this moment, in ms. */
export function offsetAt(at: number, zone: string): number {
  const second = Math.floor(at / 1_000) * 1_000;
  const part: Record<string, number> = {};
  for (const { type, value } of formatOf(zone).formatToParts(second)) part[type] = Number(value);
  return Date.UTC(part.year!, part.month! - 1, part.day, part.hour, part.minute, part.second) - second;
}

/** `UTC+01:00`. */
export function offsetText(at: number, zone: string): string {
  const minutes = Math.round(offsetAt(at, zone) / 60_000);
  const size = Math.abs(minutes);
  return `UTC${minutes < 0 ? '-' : '+'}${two(Math.floor(size / 60))}:${two(size % 60)}`;
}

function two(n: number): string {
  return String(n).padStart(2, '0');
}

// ---- Days --------------------------------------------------------------------------------------------------------

export function dateText(year: number, month: number, day: number): string {
  return `${String(year).padStart(4, '0')}-${two(month)}-${two(day)}`;
}

export function partsOf(date: string): { year: number; month: number; day: number } {
  const [year, month, day] = date.split('-').map(Number);
  return { year: year!, month: month!, day: day! };
}

/** Days since 1970-01-01. */
export function dayNumber(date: string): number {
  const { year, month, day } = partsOf(date);
  return Math.round(Date.UTC(year, month - 1, day) / DAY_MS);
}

function dateOfNumber(n: number): string {
  return new Date(n * DAY_MS).toISOString().slice(0, 10);
}

export function addDays(date: string, days: number): string {
  return dateOfNumber(dayNumber(date) + days);
}

export function daysInMonth(year: number, month: number): number {
  return new Date(Date.UTC(year, month, 0)).getUTCDate();
}

/** A real day between 1970 and 9999. */
export function isDate(text: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(text)) return false;
  const { year, month, day } = partsOf(text);
  return year >= 1970 && month >= 1 && month <= 12 && day >= 1 && day <= daysInMonth(year, month);
}

export function isClock(text: string): boolean {
  return /^(?:[01]\d|2[0-3]):[0-5]\d$/.test(text);
}

/** 0 is Monday. */
export function weekdayOf(date: string): number {
  return (((dayNumber(date) + 3) % 7) + 7) % 7;
}

/** `Tuesday 2026-12-22`: a model never has to work out the weekday. */
export function dayLabel(date: string): string {
  return `${WEEKDAY_NAMES[weekdayOf(date)]} ${date}`;
}

/** `Tuesday 22 December`, with the year when it is not `year`. */
export function dayInWords(date: string, year: number): string {
  const parts = partsOf(date);
  const words = `${WEEKDAY_NAMES[weekdayOf(date)]} ${parts.day} ${MONTH_NAMES[parts.month - 1]}`;
  return parts.year === year ? words : `${words} ${parts.year}`;
}

/**
 * `Fri, Dec 25`, with the year when it is not `year`: the one short form of a date in the words of Personal, on the
 * pages and in the sentences of the service.
 */
export function shortDay(date: string, year: number): string {
  const parts = partsOf(date);
  const weekday = WEEKDAY_NAMES[weekdayOf(date)]!.slice(0, 3);
  const words = `${weekday}, ${MONTH_NAMES[parts.month - 1]!.slice(0, 3)} ${parts.day}`;
  return parts.year === year ? words : `${words}, ${parts.year}`;
}

// ---- Moments -----------------------------------------------------------------------------------------------------

/** What the clock on the wall shows. */
export function localOf(at: number, zone: string): { date: string; time: string } {
  const local = new Date(at + offsetAt(at, zone)).toISOString();
  return { date: local.slice(0, 10), time: local.slice(11, 16) };
}

export function dateIn(at: number, zone: string): string {
  return localOf(at, zone).date;
}

/**
 * The moment the clock of `zone` shows `time` on `date`. A time that comes twice is its first one. A time that the
 * clock jumps over is the moment of the jump, the next time that exists.
 */
export function momentAt(date: string, time: string, zone: string): number {
  const { year, month, day } = partsOf(date);
  const [hour, minute] = time.split(':').map(Number);
  const wall = Date.UTC(year, month - 1, day, hour, minute);
  const before = wall - offsetAt(wall - DAY_MS, zone);
  const after = wall - offsetAt(wall + DAY_MS, zone);
  const shows = [before, after].filter((at) => at + offsetAt(at, zone) === wall);
  if (shows.length > 0) return Math.min(...shows);
  // The jump is between the two: the first second whose clock is past `wall`.
  let low = Math.min(before, after);
  let high = Math.max(before, after);
  while (high - low > 1_000) {
    const middle = Math.floor((low + high) / 2_000) * 1_000;
    if (middle + offsetAt(middle, zone) < wall) low = middle;
    else high = middle;
  }
  return high;
}

export function startOfDay(date: string, zone: string): number {
  return momentAt(date, '00:00', zone);
}

/** The last ms of the day. */
export function endOfDay(date: string, zone: string): number {
  return startOfDay(addDays(date, 1), zone) - 1;
}

/** Before this time the talk of an evening still goes on. */
const TALK_DAY_BEGINS = '04:00';
const TALK_PAUSE_MS = 3_600_000;

/** The next message of the thread is of another day than `lastAt`, the time of the one before: it begins a new session. */
export function isOtherDay(lastAt: number, now: number, zone: string): boolean {
  const date = dateIn(now, zone);
  const today = momentAt(date, TALK_DAY_BEGINS, zone);
  const began = today <= now ? today : momentAt(addDays(date, -1), TALK_DAY_BEGINS, zone);
  return lastAt < began && now - lastAt > TALK_PAUSE_MS;
}

/**
 * For the user: `today`, `yesterday`, `tomorrow`, `Friday` for the six days on each side, else {@link shortDay}. A text
 * that is kept is read again on another day: it takes {@link storedMoment}.
 */
export function dayWords(at: number, now: number, zone: string): string {
  const date = dateIn(at, zone);
  const today = dateIn(now, zone);
  const away = dayNumber(date) - dayNumber(today);
  if (away === 0) return 'today';
  if (Math.abs(away) === 1) return away === 1 ? 'tomorrow' : 'yesterday';
  return Math.abs(away) < 7 ? WEEKDAY_NAMES[weekdayOf(date)]! : shortDay(date, partsOf(today).year);
}

/** For the user: `today at 17:00`, `Friday at 08:00`, `Fri, Dec 25 at 08:00`. */
export function momentWords(at: number, now: number, zone: string): string {
  return `${dayWords(at, now, zone)} at ${localOf(at, zone).time}`;
}

/** For the user, in a text that is kept: `Tue, Dec 22 at 23:55`, which stays true on each day. */
export function storedMoment(at: number, now: number, zone: string): string {
  const { date, time } = localOf(at, zone);
  return `${shortDay(date, partsOf(dateIn(now, zone)).year)} at ${time}`;
}

/** `Tuesday 2026-12-22 14:20`. */
export function momentLabel(at: number, zone: string): string {
  const { date, time } = localOf(at, zone);
  return `${dayLabel(date)} ${time}`;
}
