/**
 * The words of a piece of code and which of them stay from one version to the next. The iPhone app runs the same steps
 * and has the same cases (`gen-ui-code.test.ts`): a change here changes there too.
 */

export interface CodeWord {
  text: string;
  line: number;
  /** UTF-16 units from the start of the line. */
  start: number;
}

/** Lines that changed: the first one and how many. */
export type CodeBand = readonly [line: number, count: number];

/** Cells of the largest table; past it only the nearest equal words pair. */
const TABLE_MAX = 4_000_000;

/** `0-9 A-Z a-z _ $`, and everything past ASCII that is not a space. */
function isWord(char: string): boolean {
  const code = char.charCodeAt(0);
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95 ||
    code === 36 ||
    (code >= 0x80 && char.trim() !== '')
  );
}

export function wordsOf(code: string): CodeWord[] {
  const out: CodeWord[] = [];
  code.split('\n').forEach((text, line) => {
    let at = 0;
    while (at < text.length) {
      if (text[at].trim() === '') {
        at += 1;
        continue;
      }
      let end = at + 1;
      if (isWord(text[at])) while (end < text.length && isWord(text[end])) end += 1;
      out.push({ text: text.slice(at, end), line, start: at });
      at = end;
    }
  });
  return out;
}

/** The longest common subsequence: for each item of `b` its index in `a`, or -1. On a tie `a` steps. */
function common(a: readonly string[], b: readonly string[]): number[] {
  const n = a.length;
  const m = b.length;
  const wide = m + 1;
  const out = Array.from({ length: m }, () => -1);
  if (n * m > TABLE_MAX) return out;
  const table = new Uint16Array((n + 1) * wide);
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      table[i * wide + j] =
        a[i] === b[j]
          ? table[(i + 1) * wide + j + 1] + 1
          : Math.max(table[(i + 1) * wide + j], table[i * wide + j + 1]);
    }
  }
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      out[j] = i;
      i += 1;
      j += 1;
    } else if (table[(i + 1) * wide + j] >= table[i * wide + j + 1]) i += 1;
    else j += 1;
  }
  return out;
}

/** What `common` left: each item of `b` in order takes the equal, free item of `a` that costs least, the first on a tie. */
function nearest(
  a: readonly string[],
  b: readonly string[],
  out: number[],
  may: (k: number) => boolean,
  cost: (q: number, k: number) => number,
): void {
  const used = new Set(out);
  const places = new Map<string, number[]>();
  a.forEach((key, q) => {
    const list = places.get(key);
    if (list === undefined) places.set(key, [q]);
    else list.push(q);
  });
  b.forEach((key, k) => {
    if (out[k] >= 0 || !may(k)) return;
    let best = -1;
    let least = Number.POSITIVE_INFINITY;
    for (const q of places.get(key) ?? []) {
      if (used.has(q)) continue;
      const price = cost(q, k);
      if (price < least) {
        least = price;
        best = q;
      }
    }
    if (best >= 0) {
      out[k] = best;
      used.add(best);
    }
  });
}

interface Row {
  line: number;
  indent: number;
  words: number[];
  key: string;
  used: boolean;
}

function rowsOf(list: readonly CodeWord[]): Row[] {
  const rows: Row[] = [];
  list.forEach((word, index) => {
    const last = rows.at(-1);
    if (last?.line === word.line) last.words.push(index);
    else rows.push({ line: word.line, indent: word.start, words: [index], key: '', used: false });
  });
  for (const row of rows) row.key = row.words.map((index) => list[index].text).join('\u0000');
  return rows;
}

/** For each word of `b` the index of the same word in `a`, or -1 for a new one. */
export function pairWords(a: readonly CodeWord[], b: readonly CodeWord[]): number[] {
  const out = Array.from({ length: b.length }, () => -1);
  const whole = new Set<number>();
  const rowsA = rowsOf(a);
  const rowsB = rowsOf(b);
  // Equal lines move as one: first those with the same indent, then the others that have more than one word.
  const join = (fits: (row: Row) => boolean, same: (row: Row) => string): void => {
    const freeA = rowsA.filter((row) => !row.used && fits(row));
    const freeB = rowsB.filter((row) => !row.used && fits(row));
    const keysA = freeA.map(same);
    const keysB = freeB.map(same);
    const found = common(keysA, keysB);
    nearest(
      keysA,
      keysB,
      found,
      () => true,
      (q, k) => Math.abs(freeA[q].line - freeB[k].line),
    );
    found.forEach((q, k) => {
      if (q < 0) return;
      freeA[q].used = true;
      freeB[k].used = true;
      freeB[k].words.forEach((word, at) => {
        out[word] = freeA[q].words[at];
        whole.add(word);
      });
    });
  };
  join(
    () => true,
    (row) => `${row.indent} ${row.key}`,
  );
  join(
    (row) => row.words.length > 1,
    (row) => row.key,
  );

  const taken = new Set(out);
  const restA = a.map((_, i) => i).filter((i) => !taken.has(i));
  const restB = b.map((_, i) => i).filter((i) => out[i] < 0);
  const textsA = restA.map((i) => a[i].text);
  const textsB = restB.map((i) => b[i].text);
  const rest = common(textsA, textsB);
  nearest(
    textsA,
    textsB,
    rest,
    (k) => textsB[k].length > 1,
    (q, k) => Math.abs(a[restA[q]].line - b[restB[k]].line) * 4 + Math.abs(a[restA[q]].start - b[restB[k]].start) * 0.1,
  );
  rest.forEach((q, k) => {
    if (q >= 0) out[restB[k]] = restA[q];
  });

  // A lone sign glides only with the word beside it.
  const beside = (i: number, by: number): boolean => {
    const from = out[i];
    const j = i + by;
    const q = from + by;
    return (
      j >= 0 &&
      j < b.length &&
      b[j].line === b[i].line &&
      q >= 0 &&
      q < a.length &&
      a[q].line === a[from].line &&
      out[j] === q
    );
  };
  return out.map((from, i) =>
    from < 0 || whole.has(i) || isWord(b[i].text[0]) || beside(i, -1) || beside(i, 1) ? from : -1,
  );
}

/** The lines of `b` with a new word. */
export function changedBands(b: readonly CodeWord[], pairs: readonly number[]): CodeBand[] {
  const out: [number, number][] = [];
  b.forEach((word, i) => {
    if (pairs[i] >= 0) return;
    const last = out.at(-1);
    if (last !== undefined && word.line < last[0] + last[1]) return;
    if (last !== undefined && word.line === last[0] + last[1]) last[1] += 1;
    else out.push([word.line, 1]);
  });
  return out;
}

export interface LineCounts {
  added: number;
  removed: number;
}

/** Lines added and removed, by their text without the spaces around it: a line that only moved in is no change. */
export function changedLines(before: string, after: string): LineCounts {
  const rows = (code: string): string[] =>
    code
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line !== '');
  const pool = new Map<string, number>();
  for (const line of rows(before)) pool.set(line, (pool.get(line) ?? 0) + 1);
  let added = 0;
  for (const line of rows(after)) {
    const left = pool.get(line) ?? 0;
    if (left > 0) pool.set(line, left - 1);
    else added += 1;
  }
  let removed = 0;
  for (const left of pool.values()) removed += left;
  return { added, removed };
}
