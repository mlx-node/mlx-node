/**
 * A page's text as the paragraphs a look compares. A long paragraph is split into sentences, so a change of one
 * sentence is one change, and a paragraph's numbers are read apart from its words.
 */

import { capChars, oneLineField } from '../../chat/web/normalize.js';

/** Past this a page is compared up to here only. */
export const MAX_UNITS = 4_000;
const LONG_UNIT = 400;
const MIN_SENTENCE = 40;
const MAX_UNIT = 1_000;

const SENTENCE_ENDS = '.!?';
/** They end a sentence with no space after them. */
const WIDE_ENDS = '。！？';

export function pageUnits(text: string): string[] {
  const units: string[] = [];
  for (const row of rowsOf(text)) {
    const flat = oneLineField(row).replace(/\s+/gu, ' ').trim();
    if (flat === '') continue;
    for (const unit of flat.length > LONG_UNIT ? sentences(flat) : [flat]) {
      units.push(unit);
      if (units.length === MAX_UNITS) return units;
    }
  }
  return units;
}

function* rowsOf(text: string): Generator<string> {
  let from = 0;
  for (;;) {
    const end = text.indexOf('\n', from);
    if (end === -1) break;
    yield text.slice(from, end);
    from = end + 1;
  }
  yield text.slice(from);
}

function sentences(text: string): string[] {
  const out: string[] = [];
  let from = 0;
  const cut = (to: number): void => {
    const part = text.slice(from, to).trim();
    if (part !== '') out.push(part);
    from = to;
  };
  for (let at = 0; at < text.length; at++) {
    if (at + 1 - from >= MAX_UNIT) {
      cut(from + capChars(text.slice(from, from + MAX_UNIT), MAX_UNIT).length);
    } else if (at + 1 - from >= MIN_SENTENCE) {
      const wide = WIDE_ENDS.includes(text[at]);
      if (wide || (SENTENCE_ENDS.includes(text[at]) && text[at + 1] === ' ')) cut(at + 1);
    }
  }
  cut(text.length);
  return out;
}

/** Without the mark of a heading or a list item. */
export function plainUnit(unit: string): string {
  let at = 0;
  while (at < 6 && unit[at] === '#') at++;
  if (at === 0 && unit[0] === '-') at = 1;
  return at > 0 && unit[at] === ' ' ? unit.slice(at + 1) : unit;
}

// ---- Numbers -----------------------------------------------------------------------------------------------------

export interface Shape {
  /** The text with `#` for each number. */
  mask: string;
  numbers: string[];
}

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

/** The marks inside one number, clock or date: `1,599.00`, `12:31`, `2026-12-22`. */
const NUMBER_MARKS = ".,:/-'’";

export function shapeOf(text: string): Shape {
  let mask = '';
  const numbers: string[] = [];
  let at = 0;
  while (at < text.length) {
    if (!isDigit(text.charCodeAt(at))) {
      mask += text[at++];
      continue;
    }
    const end = numberEnd(text, at);
    numbers.push(text.slice(at, end));
    mask += '#';
    at = end;
  }
  return { mask, numbers };
}

function numberEnd(text: string, start: number): number {
  let at = start;
  // Digits since the last mark: `1 599` is one number only while it counts in groups of three.
  let group = 0;
  let grouped = true;
  for (;;) {
    while (isDigit(text.charCodeAt(at))) {
      at++;
      group++;
    }
    const next = text[at];
    if (next === undefined || !isDigit(text.charCodeAt(at + 1))) return at;
    if (NUMBER_MARKS.includes(next)) grouped = false;
    else if (next !== ' ' || !grouped || group > 3 || !isThousandGroup(text, at + 1)) return at;
    at++;
    group = 0;
  }
}

function isThousandGroup(text: string, at: number): boolean {
  return (
    isDigit(text.charCodeAt(at)) &&
    isDigit(text.charCodeAt(at + 1)) &&
    isDigit(text.charCodeAt(at + 2)) &&
    !isDigit(text.charCodeAt(at + 3))
  );
}

/** A time of day or a date: `12:31`, `08:00:05`, `2026-12-22`, `22.12.26`. A score such as `2:1` is none. */
export function isClock(value: string): boolean {
  if (/^\d{1,2}(?::\d{2}){1,2}$/.test(value)) return true;
  return /^(?:\d{4}([-./])\d{1,2}\1\d{1,2}|\d{1,2}([-./])\d{1,2}\2(?:\d{2}|\d{4}))$/.test(value);
}

/** "3 hours ago" in the languages that say it with one word: the number moves though nothing happened. */
const AGO = [' ago', 'vor #', 'il y a #', 'hace #', 'há #', ' geleden', '前', ' 전', ' назад', ' sedan', ' siden'];

export function isAgo(text: string): boolean {
  if (text.length > 80) return false;
  const words = shapeOf(text.toLowerCase()).mask;
  return AGO.some((ago) => words.includes(ago)) || words.endsWith(' fa');
}

// ---- The words to look for ---------------------------------------------------------------------------------------

function folded(text: string): string {
  return text.normalize('NFKC').toLowerCase();
}

export function isWordChar(char: string | undefined): boolean {
  return char !== undefined && /[\p{L}\p{N}]/u.test(char);
}

/** The words a person gave, as alternatives: "tickets, sold out" is `[["tickets"], ["sold", "out"]]`. */
export function lookForTerms(lookFor: string | null): string[][] {
  const text = folded(lookFor ?? '');
  const terms: string[] = [];
  let from = 0;
  for (let i = 0; i <= text.length; i++) {
    const char = text[i];
    // A comma inside a number is part of it.
    const splits =
      char === undefined ||
      char === ';' ||
      char === '\n' ||
      (char === ',' && !(isDigit(text.charCodeAt(i - 1)) && isDigit(text.charCodeAt(i + 1))));
    if (!splits) continue;
    terms.push(text.slice(from, i));
    from = i + 1;
  }
  return terms
    .map((term) =>
      term
        .split(/\s+/u)
        .map((word) => trimmedWord(word))
        .filter((word) => word !== ''),
    )
    .filter((words) => words.length > 0);
}

/** Without quote marks and the like around it. */
function trimmedWord(word: string): string {
  let from = 0;
  let to = word.length;
  while (from < to && '"“”„‘’\'«»()'.includes(word[from])) from++;
  while (to > from && '"“”„‘’\'«»()'.includes(word[to - 1])) to--;
  return word.slice(from, to);
}

/** A short word such as "in" must stand alone; a longer one may be part of a word. */
function holdsWord(text: string, word: string): boolean {
  for (let at = text.indexOf(word); at !== -1; at = text.indexOf(word, at + 1)) {
    if (word.length > 3 || !/^[a-z0-9]+$/.test(word)) return true;
    if (!isWordChar(text[at - 1]) && !isWordChar(text[at + word.length])) return true;
  }
  return false;
}

/** The paragraphs that hold all words of one alternative, each with the one before and the one after it. */
export function unitsAround(units: readonly string[], terms: readonly (readonly string[])[]): string[] {
  if (terms.length === 0) return [...units];
  const picked = new Set<number>();
  for (const [i, unit] of units.entries()) {
    const text = folded(unit);
    if (!terms.some((words) => words.every((word) => holdsWord(text, word)))) continue;
    for (const near of [i - 1, i, i + 1]) if (near >= 0 && near < units.length) picked.add(near);
  }
  return units.filter((_, i) => picked.has(i));
}
