/**
 * Days, times and scores of the generated views' controls (`ui/src/components/arc-x/{date-field,time-field,star-rating}`).
 * The iPhone app has the same cases. A day is no time stamp: the file passes in every time zone (`TZ=Pacific/Kiritimati`).
 */

import { describe, expect, it } from 'vite-plus/test';

import {
  addDays,
  addMonths,
  clampDay,
  clampMonth,
  type Day,
  dayNumber,
  dayOfClock,
  dayOfNumber,
  dayText,
  inLimits,
  monthDays,
  monthGrid,
  parseDay,
  sayDay,
  shiftMonths,
  showDay,
  showMonth,
  weekdayOf,
  yearRange,
} from '../ui/src/components/arc-x/date-field/calendar-day.js';
import { halfStars, scoreAt, starCount, wholeStars } from '../ui/src/components/arc-x/star-rating/score.js';
import {
  parseTime,
  stepDown,
  stepOf,
  TIME_STEPS,
  timeOfClock,
  timeText,
} from '../ui/src/components/arc-x/time-field/day-time.js';

function day(text: string): Day {
  const value = parseDay(text);
  if (value === null) throw new Error(`${text} is no day`);
  return value;
}

describe('the text of a day', () => {
  it.each([
    ['2027-01-05', 'Jan 5, 2027', 'Tuesday, January 5, 2027'],
    ['2026-12-31', 'Dec 31, 2026', 'Thursday, December 31, 2026'],
    ['2028-02-29', 'Feb 29, 2028', 'Tuesday, February 29, 2028'],
    ['2000-02-29', 'Feb 29, 2000', 'Tuesday, February 29, 2000'],
    ['0099-07-04', 'Jul 4, 99', 'Saturday, July 4, 99'],
    ['0001-01-01', 'Jan 1, 1', 'Monday, January 1, 1'],
    ['9999-12-31', 'Dec 31, 9999', 'Friday, December 31, 9999'],
  ])('%s reads %s', (text, shown, said) => {
    expect(showDay(day(text))).toBe(shown);
    expect(sayDay(day(text))).toBe(said);
    expect(dayText(day(text))).toBe(text);
  });

  it.each([
    '',
    '2027-1-5',
    '2027-01-5',
    '27-01-05',
    '2027/01/05',
    '2027-01-05T00:00',
    ' 2027-01-05',
    '2027-13-01',
    '2027-00-10',
    '2027-04-31',
    '2027-01-00',
    '2027-02-29',
    '1900-02-29',
    '0000-01-01',
    '-001-01-01',
    '+027-01-05',
    '2027-0a-05',
    '２０２７-01-05',
    'tomorrow!!',
  ])('"%s" is no day', (text) => {
    expect(parseDay(text)).toBeNull();
  });

  it('names a month', () => {
    expect(showMonth({ year: 2027, month: 5 })).toBe('May 2027');
    expect(showMonth({ year: 99, month: 12 })).toBe('December 99');
  });
});

describe('days in a row', () => {
  it('counts from 1970-01-01, and back', () => {
    expect(dayNumber(day('1970-01-01'))).toBe(0);
    expect(dayNumber(day('2027-01-05'))).toBe(20_823);
    expect(dayNumber(day('0001-01-01'))).toBe(-719_162);
    expect(dayNumber(day('9999-12-31'))).toBe(2_932_896);
    for (let number = -719_162; number <= 2_932_896; number += 9_973) {
      expect(dayNumber(dayOfNumber(number))).toBe(number);
    }
  });

  it('goes over the end of a month, a year and a leap day', () => {
    expect(dayText(addDays(day('2027-01-31'), 1))).toBe('2027-02-01');
    expect(dayText(addDays(day('2026-12-31'), 1))).toBe('2027-01-01');
    expect(dayText(addDays(day('2028-02-28'), 1))).toBe('2028-02-29');
    expect(dayText(addDays(day('2027-02-28'), 1))).toBe('2027-03-01');
    expect(dayText(addDays(day('2027-01-01'), -1))).toBe('2026-12-31');
    // The days the clocks change in most places.
    expect(dayText(addDays(day('2027-03-14'), 1))).toBe('2027-03-15');
    expect(dayText(addDays(day('2027-11-07'), 1))).toBe('2027-11-08');
  });

  it('knows the weekday', () => {
    expect(weekdayOf(day('2027-01-03'))).toBe(0);
    expect(weekdayOf(day('2027-01-05'))).toBe(2);
    expect(weekdayOf(day('1969-12-31'))).toBe(3);
  });
});

describe('months', () => {
  it.each([
    [2027, 2, 28],
    [2028, 2, 29],
    [1900, 2, 28],
    [2000, 2, 29],
    [4, 2, 29],
    [2027, 4, 30],
    [2027, 12, 31],
  ])('%i-%i has %i days', (year, month, days) => {
    expect(monthDays({ year, month })).toBe(days);
  });

  it('moves by months and years', () => {
    expect(addMonths({ year: 2026, month: 12 }, 1)).toEqual({ year: 2027, month: 1 });
    expect(addMonths({ year: 2027, month: 1 }, -1)).toEqual({ year: 2026, month: 12 });
    expect(addMonths({ year: 2027, month: 5 }, -29)).toEqual({ year: 2024, month: 12 });
    expect(dayText(shiftMonths(day('2027-01-31'), 1))).toBe('2027-02-28');
    expect(dayText(shiftMonths(day('2028-02-29'), 12))).toBe('2029-02-28');
    expect(dayText(shiftMonths(day('2027-03-31'), -1))).toBe('2027-02-28');
    expect(dayText(shiftMonths(day('0099-12-31'), 2))).toBe('0100-02-28');
  });

  it.each([
    // The month starts on a Friday, on a Sunday, and a February of four whole weeks.
    [2027, 1, '2026-12-27', '2027-02-06'],
    [2027, 8, '2027-08-01', '2027-09-11'],
    [2026, 2, '2026-02-01', '2026-03-14'],
    [99, 12, '0099-11-29', '0100-01-09'],
  ])('%i-%i is 6 weeks from a Sunday', (year, month, first, last) => {
    const weeks = monthGrid({ year, month });
    expect(weeks).toHaveLength(6);
    expect(weeks.every((week) => week.length === 7)).toBe(true);
    const days = weeks.flat();
    expect(dayText(days[0]!)).toBe(first);
    expect(dayText(days[41]!)).toBe(last);
    expect(days.every((at, index) => weekdayOf(at) === index % 7)).toBe(true);
    expect(days.filter((at) => at.year === year && at.month === month)).toHaveLength(monthDays({ year, month }));
  });
});

describe('the limits of a date field', () => {
  const limits = { min: day('2027-05-03'), max: day('2027-06-10') };

  it('holds a day in them', () => {
    expect(dayText(clampDay(day('2027-05-02'), limits))).toBe('2027-05-03');
    expect(dayText(clampDay(day('2027-05-20'), limits))).toBe('2027-05-20');
    expect(dayText(clampDay(day('2030-01-01'), limits))).toBe('2027-06-10');
    expect(dayText(clampDay(day('1999-01-01'), {}))).toBe('1999-01-01');
    expect(dayText(clampDay({ year: 10_000, month: 1, day: 1 }, {}))).toBe('9999-12-31');
    expect(dayText(clampDay({ year: 0, month: 12, day: 31 }, {}))).toBe('0001-01-01');
    // The engine sends no max before the min; the min holds then.
    expect(dayText(clampDay(day('2027-05-20'), { min: limits.max, max: limits.min }))).toBe('2027-06-10');
  });

  it('takes a day on a limit, not past it', () => {
    expect(inLimits(day('2027-05-03'), limits)).toBe(true);
    expect(inLimits(day('2027-06-10'), limits)).toBe(true);
    expect(inLimits(day('2027-05-02'), limits)).toBe(false);
    expect(inLimits(day('2027-06-11'), limits)).toBe(false);
    expect(inLimits({ year: 10_000, month: 1, day: 1 }, {})).toBe(false);
    expect(inLimits({ year: 0, month: 12, day: 31 }, {})).toBe(false);
  });

  it('holds a month in the months of the limits', () => {
    expect(clampMonth({ year: 2027, month: 4 }, limits)).toEqual({ year: 2027, month: 5 });
    expect(clampMonth({ year: 2027, month: 5 }, limits)).toEqual({ year: 2027, month: 5 });
    expect(clampMonth({ year: 2027, month: 6 }, limits)).toEqual({ year: 2027, month: 6 });
    expect(clampMonth({ year: 2028, month: 1 }, limits)).toEqual({ year: 2027, month: 6 });
    expect(clampMonth({ year: 0, month: 12 }, {})).toEqual({ year: 1, month: 1 });
    expect(clampMonth({ year: 10_000, month: 1 }, {})).toEqual({ year: 9999, month: 12 });
  });
});

describe('the years of the year reel', () => {
  const today = day('2026-12-22');

  it.each<[string, Parameters<typeof yearRange>[1], number[], number, number]>([
    ['no limits', {}, [], 1926, 2036],
    ['a min cuts', { min: day('2027-05-01') }, [], 2027, 2036],
    ['a min widens', { min: day('1800-01-01') }, [], 1800, 2036],
    ['a max cuts', { max: day('2026-01-01') }, [], 1926, 2026],
    ['a max widens', { max: day('2090-01-01') }, [], 1926, 2090],
    ['both', { min: day('2027-05-01'), max: day('2027-05-31') }, [], 2027, 2027],
    ['a min past the last year', { min: day('2050-01-01') }, [], 2050, 2060],
    ['a max before the first year', { max: day('1900-01-01') }, [], 1800, 1900],
    ['a date before the first year', {}, [1887], 1887, 2036],
    ['a month on view past the last year', {}, [2027, 2041], 1926, 2041],
    ['the calendar ends', { max: day('0050-01-01') }, [], 1, 50],
  ])('%s', (_name, limits, shown, first, last) => {
    expect(yearRange(today, limits, shown)).toEqual({ first, last });
  });
});

describe('today', () => {
  it('is the day on the clock of the computer, in any time zone', () => {
    expect(dayText(dayOfClock(new Date(2026, 11, 22, 0, 0)))).toBe('2026-12-22');
    expect(dayText(dayOfClock(new Date(2026, 11, 22, 23, 59)))).toBe('2026-12-22');
  });
});

describe('times', () => {
  it.each([
    ['00:00', 0],
    ['09:30', 570],
    ['16:05', 965],
    ['23:59', 1439],
  ])('%s is %i minutes', (text, minutes) => {
    expect(parseTime(text)).toBe(minutes);
    expect(timeText(minutes)).toBe(text);
  });

  it.each(['', '9:30', '24:00', '12:60', '09.30', '09:3', '09:30:00', '-1:30', 'ab:cd'])('"%s" is no time', (text) => {
    expect(parseTime(text)).toBeNull();
  });

  it.each([
    ['09:07', 1, '09:07'],
    ['09:07', 5, '09:05'],
    ['09:07', 10, '09:00'],
    ['09:44', 15, '09:30'],
    ['09:59', 30, '09:30'],
    ['00:04', 5, '00:00'],
    ['23:59', 30, '23:30'],
    ['09:30', 30, '09:30'],
  ] as const)('%s goes down to a step of %i: %s', (from, step, to) => {
    expect(timeText(stepDown(parseTime(from)!, step))).toBe(to);
  });

  it('shows the time of now, down to the step, for a field with no time', () => {
    expect(timeText(timeOfClock(new Date(2026, 11, 22, 14, 38, 59), 5))).toBe('14:35');
    expect(timeText(timeOfClock(new Date(2026, 11, 22, 14, 38), 30))).toBe('14:30');
    expect(timeText(timeOfClock(new Date(2026, 11, 22, 0, 0), 15))).toBe('00:00');
    expect(timeText(timeOfClock(new Date(2026, 11, 22, 23, 59), 1))).toBe('23:59');
  });

  it('takes the nearest step, the smaller of two as near', () => {
    for (const step of TIME_STEPS) expect(stepOf(step)).toBe(step);
    expect([0, 3, 7, 7.5, 20, 22.5, 60, -5].map(stepOf)).toEqual([1, 1, 5, 5, 15, 15, 30, 1]);
    expect([undefined, null, '15', Number.NaN].map(stepOf)).toEqual([5, 5, 5, 5]);
  });
});

describe('stars', () => {
  it('shows a value at the nearest half', () => {
    const at = [4.3, 4.2, 4.25, 4.74, 4.75, 0.2, 0, -1, 5, 7];
    expect(at.map((value) => halfStars(value, 5))).toEqual([4.5, 4, 4.5, 4.5, 5, 0, 0, 0, 5, 5]);
  });

  it('keeps a bound value whole', () => {
    expect([0, 3, 3.4, 3.5, 9, -2].map((value) => wholeStars(value, 5))).toEqual([0, 3, 3, 4, 5, 0]);
  });

  it('has 1 to 10 stars, 5 for no number', () => {
    expect([5, 10, 3.6, 40, 0, undefined, 'x', Number.NaN].map(starCount)).toEqual([5, 10, 4, 10, 1, 5, 5, 5]);
  });

  it('reads the score under the pointer', () => {
    // Five cells of 38 px.
    const at = [-0.1, 0, 37.9, 38, 113.9, 114, 189.9, 190, 400];
    expect(at.map((x) => scoreAt(x, 190, 5))).toEqual([0, 1, 1, 2, 3, 4, 5, 5, 5]);
    // Ten cells on a narrow card.
    expect([-5, 0, 100, 299, 301].map((x) => scoreAt(x, 300, 10))).toEqual([0, 1, 4, 10, 10]);
    expect(scoreAt(10, 0, 5)).toBe(0);
  });
});
