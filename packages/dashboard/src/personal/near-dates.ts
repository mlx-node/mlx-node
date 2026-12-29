/**
 * The date of today and of the seven days after it, as people write it in a search: "December 31 2026", "31. Dezember",
 * "31.12.2026", "2026-12-31", "12月31日". Any other date, and a number that stands in no such form, is none.
 */

import { MONTHS, WEEKDAYS } from './said-time.js';
import { plain, wordsOf, type Word } from './words.js';
import { addDays, partsOf, weekdayOf } from './zone-time.js';

const DAYS = 7;

const SHORT_MONTHS: ReadonlyMap<string, number> = new Map(
  [
    'jan feb mar apr may jun jul aug sep oct nov dec',
    'jan feb mrz apr mai jun jul aug sep okt nov dez',
    'janv fevr mars avr mai juin juil aout sept oct nov dec',
    'ene feb mar abr may jun jul ago sep oct nov dic',
    'gen feb mar apr mag giu lug ago set ott nov dic',
    'jan fev mar abr mai jun jul ago set out nov dez',
    'jan feb mrt apr mei jun jul aug sep okt nov dec',
  ].flatMap((names) => names.split(' ').map((name, i) => [name, i + 1] as const)),
);

/** "31 de diciembre", "the 31st of December". */
const LINKS: ReadonlySet<string> = new Set(['of', 'the', 'de', 'del', 'do', 'di']);

type Part = 'day' | 'month' | 'month-name' | 'year' | '年' | '月' | '日';
/** What stands between two parts of a form: nothing or a space in Chinese, Japanese and Korean, else these signs. */
type Between = 'words' | 'numbers' | 'cjk';

const FORMS: ReadonlyArray<readonly [Between, readonly Part[]]> = [
  ['words', ['day', 'month-name']],
  ['words', ['day', 'month-name', 'year']],
  ['words', ['month-name', 'day']],
  ['words', ['month-name', 'day', 'year']],
  ['words', ['month-name', 'year']],
  ['numbers', ['year', 'month', 'day']],
  ['numbers', ['day', 'month', 'year']],
  ['numbers', ['month', 'day', 'year']],
  ['numbers', ['day', 'month']],
  ['numbers', ['month', 'day']],
  ['cjk', ['year', '年', 'month', '月', 'day', '日']],
  ['cjk', ['year', '年', 'month', '月']],
  ['cjk', ['month', '月', 'day', '日']],
];

interface Day {
  weekday: number;
  /** The forms of each part. */
  day: ReadonlySet<string>;
  month: ReadonlySet<string>;
  monthNumber: number;
  year: string;
}

/** The text with spaces in the place of each such date. The text must be in NFKC form. `today`: `2026-12-30`. */
export function withoutNearDates(text: string, today: string): string {
  const days = Array.from({ length: DAYS + 1 }, (_day, i) => formsOf(addDays(today, i)));
  const words = wordsOf(text);
  let out = text;
  for (let at = 0; at < words.length;) {
    const end = Math.max(...days.flatMap((day) => FORMS.map((form) => endOf(text, words, at, form, day))));
    if (end > at) {
      const [from, to] = [words[at].start, words[end - 1].end];
      out = out.slice(0, from) + ' '.repeat(to - from) + out.slice(to);
    }
    at = Math.max(at + 1, end);
  }
  return out;
}

function formsOf(date: string): Day {
  const { year, month, day } = partsOf(date);
  const forms = (value: number): string[] => [String(value), String(value).padStart(2, '0')];
  return {
    weekday: weekdayOf(date),
    day: new Set([...forms(day), `${day}${ordinal(day)}`, ...(day === 1 ? ['1er', '1o'] : [])]),
    month: new Set(forms(month)),
    monthNumber: month,
    year: String(year),
  };
}

function ordinal(day: number): string {
  if (day > 10 && day < 14) return 'th';
  return ['th', 'st', 'nd', 'rd'][day % 10] ?? 'th';
}

/** The place after the form that begins at a word; 0 when none does. */
function endOf(
  text: string,
  words: readonly Word[],
  start: number,
  [between, parts]: (typeof FORMS)[number],
  day: Day,
): number {
  let at = start;
  // "Thursday, December 31": of another day it is no date.
  if (between === 'words' && WEEKDAYS.get(plain(words[at].text)) === day.weekday) at = next(text, words, at, between);
  for (const [i, part] of parts.entries()) {
    if (i > 0) at = next(text, words, at, between);
    if (words[at] === undefined || !isPart(words[at].text, part, day)) return 0;
  }
  return at + 1;
}

/** The next part's place; one that no word has when something else stands between them. */
function next(text: string, words: readonly Word[], at: number, between: Between): number {
  const none = words.length;
  const isGap = (from: number): boolean =>
    from + 1 < words.length && fits(text.slice(words[from].end, words[from + 1].start), between);
  if (!isGap(at)) return none;
  if (between !== 'words' || !LINKS.has(words[at + 1].text)) return at + 1;
  if (!isGap(at + 1)) return none;
  return LINKS.has(words[at + 2].text) ? none : at + 2;
}

function fits(gap: string, between: Between): boolean {
  if (between === 'cjk') return gap === '' || gap === ' ';
  if (between === 'numbers') return gap === '-' || gap === '/' || gap === '.';
  return gap.length >= 1 && gap.length <= 2 && Array.from(gap).every((ch) => ch === ' ' || ch === '.' || ch === ',');
}

function isPart(word: string, part: Part, day: Day): boolean {
  switch (part) {
    case 'day':
      return day.day.has(word);
    case 'month':
      return day.month.has(word);
    case 'month-name':
      return (MONTHS.get(plain(word)) ?? SHORT_MONTHS.get(plain(word))) === day.monthNumber;
    case 'year':
      return word === day.year;
    case '年':
      return word === '年' || word === '년';
    case '月':
      return word === '月' || word === '월';
    case '日':
      return ['日', '号', '號', '일'].includes(word);
  }
}
