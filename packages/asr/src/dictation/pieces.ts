// Adapted from Voxt internal/compose/pieces.go (Apache-2.0, see ../../NOTICE).
import { isCjk, isSpace, isUnspaced, isWordCharacter, share } from './characters.js';

export interface Piece {
  text: string;
  /** The white space that followed it. */
  after: string;
}

const SENTENCE_MARKS = '。！？!?；;…';
const CLAUSE_MARKS = '，,、：:';
const CLOSERS = '”’"\'」』）)]';
/** Where a text may be cut, best first: after a sentence or a line, after a clause, at a space. */
const LEVELS = 3;

const skipWhile = (text: string, at: number, test: (ch: string) => boolean) => {
  while (at < text.length && test(text[at])) at++;
  return at;
};

/** Where the boundary that starts at `at` ends, its white space included; -1 when none starts there. */
function boundaryEnd(text: string, at: number, level: number): number {
  const ch = text[at];
  if (level === 2) return isSpace(ch) ? skipWhile(text, at, isSpace) : -1;
  let end = at + 1;
  if (level === 1) {
    if (!CLAUSE_MARKS.includes(ch)) return -1;
  } else if (SENTENCE_MARKS.includes(ch) || ch === '.') {
    if (ch !== '.') end = skipWhile(text, end, (c) => SENTENCE_MARKS.includes(c));
    end = skipWhile(text, end, (c) => CLOSERS.includes(c));
    // "3.5" and "mlx.dev" are not sentence ends.
    if (ch === '.' && end < text.length && !isSpace(text[end])) return -1;
  } else if (ch !== '\n') return -1;
  return skipWhile(text, end, isSpace);
}

function units(text: string, level: number): Piece[] {
  const pieces: Piece[] = [];
  let start = 0;
  for (let at = 0; at < text.length;) {
    const end = boundaryEnd(text, at, level);
    if (end < 0) {
      at++;
      continue;
    }
    const body = text.slice(start, end).trimEnd();
    if (body) pieces.push({ text: body, after: text.slice(start + body.length, end) });
    start = at = end;
  }
  if (start < text.length) pieces.push({ text: text.slice(start), after: '' });
  return pieces;
}

/**
 * One character of a script written without spaces, full-width punctuation too, or one run of letters and digits
 * ("don't" is one).
 */
function countWords(text: string): number {
  let words = 0;
  let inWord = false;
  for (const ch of text) {
    if (isUnspaced(ch)) {
      words++;
      inWord = false;
    } else if (isWordCharacter(ch)) {
      if (!inWord) words++;
      inWord = true;
    } else if (ch !== "'" && ch !== '’') inWord = false;
  }
  return words;
}

function pack(pieces: Piece[], limit: number, level: number): Piece[] {
  const sizes = pieces.map((piece) => countWords(piece.text));
  const total = sizes.reduce((sum, n) => sum + n, 0);
  const target = Math.floor(total / Math.max(1, Math.ceil(total / limit)));
  const result: Piece[] = [];
  let group: Piece | undefined;
  let size = 0;
  function flush() {
    if (group) result.push(group);
    group = undefined;
    size = 0;
  }
  for (const [i, piece] of pieces.entries()) {
    if (size + sizes[i] > limit) flush();
    if (sizes[i] > limit) {
      if (level + 1 < LEVELS) {
        result.push(...pack(units(piece.text, level + 1), limit, level + 1));
      } else {
        const chars = Array.from(piece.text);
        const width = Math.ceil(chars.length / Math.ceil(chars.length / limit));
        for (let j = 0; j < chars.length; j += width)
          result.push({ text: chars.slice(j, j + width).join(''), after: '' });
      }
      result[result.length - 1].after = piece.after;
      continue;
    }
    group = { text: group ? group.text + group.after + piece.text : piece.text, after: piece.after };
    size += sizes[i];
    if (size >= target || (piece.after.includes('\n\n') && size >= Math.floor(target / 2))) flush();
  }
  flush();
  return result;
}

/**
 * Cut a text into requests: where whole sentences switch between CJK and other scripts, then wherever a run is
 * longer than `limit` words.
 */
export function splitDictation(text: string, limit = 300): Piece[] {
  if (!Number.isSafeInteger(limit) || limit <= 0) throw new Error('pieceWords must be a positive integer');
  const runs: { whole: Piece; sentences: Piece[]; cjk?: boolean }[] = [];
  for (const sentence of units(text.trim(), 0)) {
    const { part, words } = share(sentence.text, isCjk);
    const cjk = words ? part >= 0.5 : undefined;
    const run = runs.at(-1);
    if (!run || (cjk !== undefined && run.cjk !== undefined && cjk !== run.cjk)) {
      runs.push({ whole: sentence, sentences: [sentence], cjk });
      continue;
    }
    run.whole = { text: run.whole.text + run.whole.after + sentence.text, after: sentence.after };
    run.sentences.push(sentence);
    run.cjk ??= cjk;
  }
  return runs.flatMap(({ whole, sentences }) =>
    countWords(whole.text) <= limit ? [whole] : pack(sentences, limit, 0),
  );
}

/** How much a gap separates: a paragraph, a line, a space or nothing. */
const strength = (gap: string) => (gap.includes('\n\n') ? 3 : gap.includes('\n') ? 2 : gap ? 1 : 0);

/**
 * Join cleaned pieces with the white space their source had there, around a piece that is empty now the stronger one.
 * A piece that got lines of its own, such as a list, also stands on its own lines.
 */
export function joinDictation(pieces: readonly (Piece & { newLines?: boolean })[]): string {
  let result = '';
  let gap = '';
  let apart = false;
  for (const { text, after, newLines = false } of pieces) {
    if (text) {
      if (result) result += (apart || newLines) && strength(gap) < 2 ? '\n' : gap;
      result += text;
      gap = '';
      apart = newLines;
    }
    if (strength(after) >= strength(gap)) gap = after;
  }
  return result;
}
