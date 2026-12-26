// Adapted from Voxt internal/compose/pieces.go (Apache-2.0, see ../../NOTICE).
interface Piece {
  text: string;
  after: string;
}

const boundaries = [
  /(?:[。！？!?；;…]+[”’"'」』）)\]]*|\.[”’"'」』）)\]]*(?=\s|$))\s*|\n\s*/gu,
  /[，,、：:]\s*/gu,
  /\s+/gu,
];

function units(text: string, boundary: RegExp): Piece[] {
  const pieces: Piece[] = [];
  let start = 0;
  for (const match of text.matchAll(boundary)) {
    const end = match.index + match[0].length;
    const body = text.slice(start, end).trimEnd();
    if (body) pieces.push({ text: body, after: text.slice(start + body.length, end) });
    start = end;
  }
  if (start < text.length) pieces.push({ text: text.slice(start), after: '' });
  return pieces;
}

const cjk = /[\p{Script=Han}\p{Script=Hangul}\p{Script=Hiragana}\p{Script=Katakana}]/u;
const unspaced = /[\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}\u3000-\u303f\uff00-\uffef]/u;

function measure(text: string) {
  let words = 0,
    ideographs = 0,
    other = 0;
  let inWord = false;
  for (const ch of text) {
    if (cjk.test(ch) || unspaced.test(ch)) {
      words++;
      if (cjk.test(ch)) ideographs++;
      inWord = false;
    } else if (/[\p{L}\p{N}\p{M}]/u.test(ch)) {
      if (!inWord) {
        words++;
        if (/\p{L}/u.test(ch)) other++;
      }
      inWord = true;
    } else if (ch !== "'" && ch !== '’') inWord = false;
  }
  return { words, mostlyCjk: ideographs + other ? ideographs >= other : undefined };
}

function pack(pieces: Piece[], limit: number, level: number): Piece[] {
  const sizes = pieces.map((p) => measure(p.text).words);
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
      if (level + 1 < boundaries.length) {
        result.push(...pack(units(piece.text, boundaries[level + 1]), limit, level + 1));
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
    if (size >= target || (piece.after.includes('\n\n') && size >= target / 2)) flush();
  }
  flush();
  return result;
}

/** Separate whole sentences that switch between CJK and other scripts before sizing each run. */
export function splitDictation(text: string, limit = 300): Piece[] {
  if (!Number.isSafeInteger(limit) || limit <= 0) throw new Error('pieceWords must be a positive integer');
  const runs: Piece[][] = [];
  let previous: boolean | undefined;
  for (const sentence of units(text.trim(), boundaries[0])) {
    const { mostlyCjk } = measure(sentence.text);
    if (!runs.length || (mostlyCjk !== undefined && previous !== undefined && mostlyCjk !== previous)) runs.push([]);
    runs[runs.length - 1].push(sentence);
    previous = mostlyCjk ?? previous;
  }
  return runs.flatMap((run) => pack(run, limit, 0));
}

export function joinDictation(pieces: Piece[]): string {
  let result = '';
  let previous: Piece | undefined;
  for (const piece of pieces) {
    if (!piece.text) continue;
    if (previous) {
      if (previous.after.includes('\n\n')) result += '\n\n';
      else if (previous.after.includes('\n') || previous.text.includes('\n') || piece.text.includes('\n'))
        result += '\n';
      else if (previous.text.charCodeAt(previous.text.length - 1) < 128) result += ' ';
    }
    result += piece.text;
    previous = piece;
  }
  return result;
}
