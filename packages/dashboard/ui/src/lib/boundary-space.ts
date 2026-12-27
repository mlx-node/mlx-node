/** Where words end, and whether words put beside other text need a space between them. */

import { isWhitespace } from './text-scan';

/** One code point of a script written without spaces between words, or the punctuation those scripts share. */
const UNSPACED =
  /^[\p{Script_Extensions=Han}\p{Script_Extensions=Hiragana}\p{Script_Extensions=Katakana}\p{Script_Extensions=Thai}\p{Script_Extensions=Lao}\p{Script_Extensions=Khmer}\p{Script_Extensions=Myanmar}]$/u;

/** With the marks that are vowels in Hindi or Thai. */
const LETTER_OR_DIGIT = /^[\p{L}\p{M}\p{N}]$/u;

const OPENING = '([{<«‹“‘„‚¿¡';
const CLOSING = ')]}>»›”’.,;:!?…%،؛؟।॥';
const STRAIGHT_QUOTES = '"\'`';

/** Fullwidth punctuation (`，！？：（`): no script claims it. */
function isFullwidthMark(point: string): boolean {
  const code = point.codePointAt(0) ?? 0;
  return (
    (code >= 0xff01 && code <= 0xff0f) ||
    (code >= 0xff1a && code <= 0xff20) ||
    (code >= 0xff3b && code <= 0xff40) ||
    (code >= 0xff5b && code <= 0xff65)
  );
}

function isUnspaced(point: string): boolean {
  return UNSPACED.test(point) || isFullwidthMark(point);
}

/**
 * What stands against `at` with no space between, after it or before it: "0" in "May 1|0", ",000" in "10|,000". Of a
 * script without spaces only the next letter: "大" in "北京|大学".
 */
export function attachedTo(text: string, at: number, side: 'before' | 'after'): string {
  const near = Array.from(side === 'after' ? text.slice(at, at + 64) : text.slice(Math.max(0, at - 64), at));
  if (side === 'before') near.reverse();
  const end = near.findIndex((point) => isWhitespace(point) || isUnspaced(point));
  if (end === 0 && hasLetterOrDigit(near[0]!)) return near[0]!;
  return (end < 0 ? near : near.slice(0, end)).join('');
}

export function hasLetterOrDigit(text: string): boolean {
  return Array.from(text).some((point) => LETTER_OR_DIGIT.test(point));
}

/** A straight quote opens after white space, an opening mark or nothing. */
function endsOpen(points: readonly string[]): boolean {
  const last = points.at(-1) ?? '';
  if (OPENING.includes(last)) return true;
  if (!STRAIGHT_QUOTES.includes(last)) return false;
  const before = points.at(-2);
  return before === undefined || isWhitespace(before) || OPENING.includes(before);
}

/** A straight quote closes before white space, a closing mark or nothing. */
function startsClosed(points: readonly string[]): boolean {
  const first = points[0] ?? '';
  if (CLOSING.includes(first)) return true;
  if (!STRAIGHT_QUOTES.includes(first)) return false;
  const after = points[1];
  return after === undefined || isWhitespace(after) || CLOSING.includes(after);
}

/** The space to put between `left` and `right`, or ''. */
export function boundarySpace(left: string, right: string): '' | ' ' {
  if (left === '' || right === '') return '';
  // Four UTF-16 units hold the two code points each side is judged by.
  const before = Array.from(left.slice(-4));
  const after = Array.from(right.slice(0, 4));
  const last = before.at(-1) ?? '';
  const first = after[0] ?? '';
  if (isWhitespace(last) || isWhitespace(first)) return '';
  if (isUnspaced(last) || isUnspaced(first)) return '';
  return endsOpen(before) || startsClosed(after) ? '' : ' ';
}
