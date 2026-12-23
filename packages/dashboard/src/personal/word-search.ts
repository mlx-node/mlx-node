/**
 * A plain word search, with no index and no model. A text is kept as its words in one form: lower case, no accents, no
 * punctuation. Text that is written without spaces is compared by pairs of characters.
 */

import { realWords } from './words.js';

// ---- Words -------------------------------------------------------------------------------------------------------

/** Scripts whose words have no spaces between them, or carry endings that a reader does not type. */
const SOLID = String.raw`\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}\u30fc`;
const WORDS = new RegExp(String.raw`[${SOLID}]+|(?:(?![${SOLID}])[\p{L}\p{N}\p{M}])+`, 'gu');
const SOLID_START = new RegExp(`^[${SOLID}]`, 'u');

function plain(text: string): string {
  return text
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]+/g, '')
    .normalize('NFC')
    .toLowerCase()
    .replaceAll('ß', 'ss');
}

/** The words of a text with a space before, between and after them; '' for a text without words. */
export function foldWords(text: string): string {
  const words = plain(text).match(WORDS);
  return words === null ? '' : ` ${words.join(' ')} `;
}

function isSolid(word: string): boolean {
  return SOLID_START.test(word);
}

const SPACE = 32;

/** Each place where a word of `words` starts with `part`; solid text starts anywhere. The first `true` ends it. */
function someStart(words: string, part: string, solid: boolean, test: (at: number) => boolean): boolean {
  let at = words.indexOf(part);
  while (at !== -1) {
    if ((solid || words.charCodeAt(at - 1) === SPACE) && test(at)) return true;
    at = words.indexOf(part, at + 1);
  }
  return false;
}

const anywhere = (): boolean => true;

// ---- Every word of a query ---------------------------------------------------------------------------------------

/** What a person types into a search box: every word has to be there, and the last one may be half typed. */
export interface Wanted {
  part: string;
  solid: boolean;
}

export function wantedOf(query: string): Wanted[] {
  const parts = new Set(
    foldWords(query)
      .split(' ')
      .filter((part) => part !== ''),
  );
  // The longest one refuses most texts, so it goes first.
  return [...parts].sort((a, b) => b.length - a.length).map((part) => ({ part, solid: isSolid(part) }));
}

/** No word at all fits nothing. */
export function hasAll(words: string, wanted: readonly Wanted[]): boolean {
  return wanted.length > 0 && wanted.every(({ part, solid }) => someStart(words, part, solid, anywhere));
}

// ---- The best texts for a query ----------------------------------------------------------------------------------

interface Term {
  word: string;
  /** The start that a word of the same family has too: "allergi" of "allergies". */
  stem: string;
  solid: boolean;
  /** The same word written another way: "nut" for "nuts", "muller" for "mueller". */
  others?: readonly string[];
}

/** A question of a model can be a whole paragraph. */
const MAX_TERMS = 16;

/** `real`: the words that say what is asked. `rest`: words like "the" and "my", which only choose between two hits. */
interface Terms {
  real: Term[];
  rest: Term[];
}

/** A user has a handful of notes at first, too few to tell from them alone that "the" is a common word. */
function termsOf(query: string): Terms {
  const all = new Map<string, Term>();
  const real = new Map<string, Term>();
  for (const typed of query.normalize('NFKC').match(WORDS) ?? []) {
    const solid = isSolid(typed);
    for (const part of solid ? pairsOf(typed) : [typed]) {
      const word = foldWords(part).trim();
      if (word === '') continue;
      const term = { word, stem: solid ? word : stemOf(word), solid, others: solid ? [] : othersOf(part, word) };
      all.set(word, term);
      if (realWords(part).size > 0) real.set(word, term);
    }
  }
  if (real.size === 0) return { real: [...all.values()].slice(0, MAX_TERMS), rest: [] };
  const rest = [...all.values()].filter((term) => !real.has(term.word));
  return { real: [...real.values()].slice(0, MAX_TERMS), rest: rest.slice(0, MAX_TERMS) };
}

/** One thing for many of it, and the letters that German writes in two ways. */
function othersOf(typed: string, word: string): string[] {
  const umlauts = typed
    .toLowerCase()
    .replace(/[äöü]/g, (letter) => `${plain(letter)}e`)
    .normalize('NFC');
  const others = [...singularsOf(word), foldWords(umlauts).trim(), word.replace(/([aou])e/g, '$1')];
  return [...new Set(others)].filter((other) => other !== word && other.length >= 3);
}

/** "nuts" → "nut", "boxes" → "box", "babies" → "baby", "Kinder" → "Kind". Too many are no harm: a text has to have it. */
function singularsOf(word: string): string[] {
  const cuts = ['s', 'es', 'e', 'en', 'er'].filter((end) => word.endsWith(end));
  const shorter = cuts.map((end) => word.slice(0, -end.length));
  return (word.endsWith('ies') ? [...shorter, `${word.slice(0, -3)}y`] : shorter).filter((other) => other.length >= 3);
}

function stemOf(word: string): string {
  if (word.length >= 7) return word.slice(0, -2);
  return word.length >= 5 ? word.slice(0, -1) : word;
}

function pairsOf(run: string): string[] {
  const chars = Array.from(run);
  return chars.length < 2 ? chars : chars.slice(1).map((char, i) => `${chars[i]}${char}`);
}

const SAME_WORD = 1;
const LONGER_WORD = 0.7;
const SAME_FAMILY = 0.4;
/** "art" says little about "article". */
const CHANCE = 0.3;

/** How well the best word of a text fits; 0 when none does. */
function strengthOf(words: string, term: Term): number {
  let best = 0;
  someStart(words, term.stem, term.solid, (at) => {
    best = Math.max(best, term.solid ? SAME_WORD : fitAt(words, term.word, at));
    return best === SAME_WORD;
  });
  if (best >= SAME_FAMILY || term.others === undefined) return best;
  return term.others.some((other) => words.includes(` ${other} `)) ? SAME_FAMILY : best;
}

function fitAt(words: string, word: string, at: number): number {
  if (!words.startsWith(word, at)) return SAME_FAMILY;
  const rest = words.indexOf(' ', at) - at - word.length;
  if (rest === 0) return SAME_WORD;
  return word.length > 3 || rest === 1 ? LONGER_WORD : CHANCE;
}

/** The part of its weight that a word like "my" has. */
const SMALL_WORD = 0.1;

/** What is far below the best text shares only words like "the" with the query. */
const WORTH = 0.3;

/**
 * The places of the best texts, best first. `texts` are folded and go from old to new: of two that fit as well the
 * newer one wins. A rare word counts more than one that is in most texts.
 */
export function rankTexts(query: string, texts: readonly string[], max: number): number[] {
  const { real, rest } = termsOf(query);
  if (real.length === 0 || texts.length === 0) return [];
  const scores = new Float64Array(texts.length);
  const add = (term: Term, share: number, isAsked: (i: number) => boolean): void => {
    const found: Array<[number, number]> = [];
    texts.forEach((words, i) => {
      const strength = isAsked(i) ? strengthOf(words, term) : 0;
      if (strength > 0) found.push([i, strength]);
    });
    const weight = share * Math.log(1 + texts.length / Math.max(1, found.length));
    for (const [i, strength] of found) scores[i] += weight * strength;
  };
  for (const term of real) add(term, 1, () => true);
  const hit = scores.map((score) => (score > 0 ? 1 : 0));
  for (const term of rest) add(term, SMALL_WORD, (i) => hit[i] === 1);
  const mean = texts.reduce((sum, words) => sum + words.length, 0) / texts.length;
  const hits: Array<{ i: number; score: number }> = [];
  let best = 0;
  scores.forEach((sum, i) => {
    if (sum === 0) return;
    // A text far longer than the others has many words by chance.
    const score = sum / Math.max(1, 0.6 + (0.2 * texts[i].length) / mean);
    best = Math.max(best, score);
    hits.push({ i, score });
  });
  return hits
    .filter((hit) => hit.score >= best * WORTH)
    .sort((a, b) => b.score - a.score || b.i - a.i)
    .slice(0, Math.max(0, max))
    .map((hit) => hit.i);
}

// ---- A row of words ----------------------------------------------------------------------------------------------

/** Words that stand in a row. */
export interface Phrase {
  /** As {@link foldWords} gives them. */
  words: string;
  /** What a text has to hold. A telling phrase may end inside a word: a long quote is kept cut. */
  part: string;
  /** Long enough to mean the same thing wherever it stands: "yes" is not, "allergic to nuts" is. */
  telling: boolean;
}

const TELLING_LETTERS = 12;

export function phraseOf(text: string): Phrase | null {
  const words = foldWords(text);
  if (words === '') return null;
  const inner = words.slice(1, -1);
  const telling = weightOf(inner) >= TELLING_LETTERS;
  const start = isSolid(inner) ? '' : ' ';
  const end = telling || isSolid(inner.slice(inner.lastIndexOf(' ') + 1)) ? '' : ' ';
  return { words, part: `${start}${inner}${end}`, telling };
}

/** One sign of Chinese, Japanese or Korean says about as much as three letters. */
function weightOf(words: string): number {
  return words.split(' ').reduce((sum, word) => sum + (isSolid(word) ? 3 : 1) * Array.from(word).length, 0);
}

/** `words` are folded. */
export function holdsPhrase(words: string, phrase: Phrase): boolean {
  return words.includes(phrase.part);
}

// ---- What a sentence is about ------------------------------------------------------------------------------------

/** The words of a sentence that say what it is about, in any order: "allergic" and "nuts", in a text of any length. */
export interface Gist {
  terms: Term[];
  /** With that many words a text that has them all is about the same thing, wherever it stands. */
  telling: boolean;
}

const TELLING_WORDS = 3;

export function gistOf(text: string): Gist | null {
  const terms = [...realWords(text)].map((part): Term => {
    const word = foldWords(part).trim();
    return { word, stem: word, solid: isSolid(word), others: singularsOf(word) };
  });
  return terms.length === 0 ? null : { terms, telling: terms.length >= TELLING_WORDS };
}

/** `words` are folded. "cat" is in "cats", and "nuts" in "nut allergy", but not "cat" in "category". */
export function holdsGist(words: string, gist: Gist): boolean {
  return gist.terms.every((term) => strengthOf(words, term) >= SAME_FAMILY || isInside(words, term));
}

/** From so many letters on a word is hardly inside another one by chance, or at its start. */
const LONG_WORD = 6;
const SHORT_WORD = 4;

/** German joins words: "Nussallergie" has "Nüsse" and "allergisch" in it. */
function isInside(words: string, term: Term): boolean {
  if (term.solid) return false;
  if (term.word.length >= LONG_WORD && words.includes(term.word)) return true;
  return singularsOf(term.word).some((word) => word.length >= SHORT_WORD && words.includes(` ${word}`));
}

/** At least one word of the same family: "your nut allergy" touches "Allergic to nuts". */
export function touchesGist(words: string, gist: Gist): boolean {
  return gist.terms.some((term) => strengthOf(words, term.solid ? term : { ...term, stem: stemOf(term.word) }) > 0);
}

// ---- The words around a match --------------------------------------------------------------------------------------

/** One line of at most `max` characters around the first place of `text` that fits, with a mark where it was cut. */
export function snippetOf(text: string, wanted: readonly Wanted[], max: number): string {
  const line = text.replace(/\s+/gu, ' ').trim();
  if (line.length <= max) return line;
  const from = Math.max(0, Math.min(firstPlace(line, wanted) - Math.floor(max / 3), line.length - max));
  const start = from === 0 ? 0 : wordStart(line, from);
  const cut = start + max >= line.length ? line.slice(start) : line.slice(start, wordEnd(line, start + max));
  return `${start > 0 ? '…' : ''}${cut.trim()}${start + cut.length < line.length ? '…' : ''}`;
}

function firstPlace(line: string, wanted: readonly Wanted[]): number {
  if (wanted.length === 0) return 0;
  // The parts are letters, digits and marks alone. Most texts have one as it was typed, and that is found at once.
  const starts = wanted.map(({ part, solid }) => (solid ? part : String.raw`(?<![\p{L}\p{N}\p{M}])${part}`));
  const typed = line.search(new RegExp(starts.join('|'), 'iu'));
  return typed === -1 ? firstFolded(line, wanted) : typed;
}

/** "cafe" for "Café". */
function firstFolded(line: string, wanted: readonly Wanted[]): number {
  for (const match of line.matchAll(WORDS)) {
    const word = foldWords(match[0]).trim();
    for (const { part, solid } of wanted) {
      const at = word.indexOf(part);
      if (at === 0 || (solid && at > 0)) return match.index + at;
    }
  }
  return 0;
}

/** How far a cut looks for a space. Text without spaces is cut where it is. */
const NEAR = 20;

function wordStart(line: string, at: number): number {
  const space = line.indexOf(' ', at);
  if (space !== -1 && space - at <= NEAR) return space + 1;
  return isLowHalf(line, at) ? at + 1 : at;
}

function wordEnd(line: string, at: number): number {
  const space = line.lastIndexOf(' ', at);
  if (space !== -1 && at - space <= NEAR) return space;
  return isLowHalf(line, at) ? at - 1 : at;
}

/** Between the two halves of one character. */
function isLowHalf(line: string, at: number): boolean {
  const code = line.charCodeAt(at);
  return code >= 0xdc00 && code <= 0xdfff;
}
