/**
 * What differs between two looks at a page: paragraphs that are new or gone, a paragraph in the place of another, and
 * numbers that changed. The work grows with the length of the two pages, however different they are.
 *
 * A paragraph that only moved is no change. A short one, such as "In stock", gets its meaning from the one before it:
 * when "In stock" and "Sold out" change places, both are changes.
 */

import { isAgo, isClock, plainUnit, shapeOf } from './page-units.js';
import { shortHash } from './text.js';

/** One look: a key of each paragraph, and its text while it was kept. */
export interface PageSide {
  ids: readonly string[];
  /** As long as `ids` or shorter: the rest was too long to keep. */
  texts: readonly string[];
}

export interface NumberChange {
  /** Its place among the numbers of the paragraph. */
  slot: number;
  from: string;
  to: string;
}

/** `old` and `now` are places in the two looks. */
export type PageChange =
  | { type: 'number'; old: number; now: number; numbers: NumberChange[] }
  /** Another paragraph in the same place. */
  | { type: 'other'; old: number; now: number }
  | { type: 'new'; now: number }
  | { type: 'gone'; old: number };

/** A paragraph this short is read together with the one before it. */
const SHORT_UNIT = 40;
/** The place before the first paragraph. */
const START = '^';
/** More paragraphs than this in the place of others are new text, not changed paragraphs. */
const MAX_REPLACED = 8;
/** Changed numbers of one paragraph; a row with more is a table of its own. */
const MAX_NUMBERS = 20;

/** At the end of a cut page this many paragraphs, or a quarter of them, can come and go without a change. */
const CUT_EDGE = 20;

/** The key of each paragraph: its text, with the text before it for a short one. */
export function unitIds(units: readonly string[]): string[] {
  return units.map((unit, i) =>
    shortHash(unit.length > SHORT_UNIT ? unit : `${i === 0 ? START : units[i - 1]}\n${unit}`),
  );
}

export function pageSide(units: readonly string[]): PageSide {
  return { ids: unitIds(units), texts: units };
}

export function pageChanges(old: PageSide, now: PageSide): PageChange[] {
  const gone = surplus(old, now);
  const fresh = surplus(now, old);
  if (gone.size === 0 && fresh.size === 0) return [];
  const changes: PageChange[] = [];
  const left: Gap = { gone: [], fresh: [] };
  for (const gap of gapsOf(old, gone, now, fresh)) {
    const parts = splitAtSame(gap, old, now).map((part) => pairNumbers(part, old, now, changes));
    const isReplaced = parts.reduce((count, part) => count + part.fresh.length, 0) <= MAX_REPLACED;
    for (const part of parts) {
      const pairs = isReplaced ? Math.min(part.gone.length, part.fresh.length) : 0;
      for (let i = 0; i < pairs; i++) changes.push({ type: 'other', old: part.gone[i], now: part.fresh[i] });
      left.gone.push(...part.gone.slice(pairs));
      left.fresh.push(...part.fresh.slice(pairs));
    }
  }
  // What is left in both looks with the same text stands in another place now.
  const rest = pairMovedNumbers(withoutSame(left, old, now), old, now, changes);
  for (const at of rest.fresh) changes.push({ type: 'new', now: at });
  for (const at of rest.gone) changes.push({ type: 'gone', old: at });
  return changes.sort((a, b) => placeOf(a) - placeOf(b));
}

/**
 * Without what only moved over the end of a page that is cut: text that goes in further up pushes the last paragraphs
 * out, and text that goes away there brings more of them in.
 */
export function withoutCutEnd(
  changes: readonly PageChange[],
  old: { side: PageSide; isCut: boolean },
  now: { side: PageSide; isCut: boolean },
): PageChange[] {
  const gone = new Set(changes.flatMap((change) => (change.type === 'gone' ? [change.old] : [])));
  const fresh = new Set(changes.flatMap((change) => (change.type === 'new' ? [change.now] : [])));
  const goneTo = now.isCut ? edgeOf(old.side, gone) : old.side.ids.length;
  const freshTo = old.isCut ? edgeOf(now.side, fresh) : now.side.ids.length;
  return changes.filter((change) => {
    if (change.type === 'gone') return change.old < goneTo;
    return change.type !== 'new' || change.now < freshTo;
  });
}

/** The place after the last paragraph that is in both looks, as far as the edge goes. */
function edgeOf(side: PageSide, changed: ReadonlySet<number>): number {
  const count = side.ids.length;
  const least = count - Math.min(CUT_EDGE, Math.floor(count / 4));
  let end = count;
  while (end > least && changed.has(end - 1)) end--;
  return end;
}

/** Changes read in the order of the new page; what is gone comes last. */
function placeOf(change: PageChange): number {
  return change.type === 'gone' ? Number.MAX_SAFE_INTEGER : change.now;
}

/** The places of `side` whose paragraph `other` does not have, or has less often. */
function surplus(side: PageSide, other: PageSide): Set<number> {
  const counts = new Map<string, number>();
  for (const id of other.ids) counts.set(id, (counts.get(id) ?? 0) + 1);
  const places = new Set<number>();
  for (const [at, id] of side.ids.entries()) {
    const count = counts.get(id) ?? 0;
    if (count === 0) places.add(at);
    else counts.set(id, count - 1);
  }
  return places;
}

// ---- What belongs together ---------------------------------------------------------------------------------------

interface Gap {
  gone: number[];
  fresh: number[];
}

/** The changed paragraphs of both looks, by the kept paragraph before them. */
function gapsOf(old: PageSide, gone: ReadonlySet<number>, now: PageSide, fresh: ReadonlySet<number>): Gap[] {
  const gaps = new Map<string, Gap>();
  const collect = (side: PageSide, changed: ReadonlySet<number>, into: keyof Gap): void => {
    const counts = new Map<string, number>();
    let anchor = START;
    for (const [at, id] of side.ids.entries()) {
      if (changed.has(at)) {
        const gap = gaps.get(anchor) ?? { gone: [], fresh: [] };
        gap[into].push(at);
        gaps.set(anchor, gap);
        continue;
      }
      // The same paragraph can be there many times: the third one kept is the third one in both looks.
      const count = (counts.get(id) ?? 0) + 1;
      counts.set(id, count);
      anchor = `${id}#${count}`;
    }
  };
  collect(now, fresh, 'fresh');
  collect(old, gone, 'gone');
  return [...gaps.values()];
}

/** Past this many pairs to compare, a gap is new text and its order says nothing. */
const MAX_GRID = 10_000;
/** More than a paragraph in its old place can add up to in a gap of {@link MAX_GRID}. */
const SAME_SCORE = 1_000;

/**
 * The parts of a gap between the paragraphs that are in both looks in the same order. Of two orders that fit equally
 * well, the one with more paragraphs in their old place wins: a label stays, and the words under it changed.
 */
function splitAtSame(gap: Gap, old: PageSide, now: PageSide): Gap[] {
  const { gone, fresh } = gap;
  if (gone.length === 0 || fresh.length === 0) return [gap];
  if (gone.length * fresh.length > MAX_GRID) return [withoutSame(gap, old, now)];
  const isSame = (i: number, j: number): boolean =>
    old.texts[gone[i]] !== undefined && old.texts[gone[i]] === now.texts[fresh[j]];
  const width = fresh.length + 1;
  // The best score of the rest of both lists, from the end to the start.
  const best = new Int32Array((gone.length + 1) * width);
  const matched = (i: number, j: number): number => best[(i + 1) * width + j + 1] + SAME_SCORE + (i === j ? 1 : 0);
  for (let i = gone.length - 1; i >= 0; i--) {
    for (let j = fresh.length - 1; j >= 0; j--) {
      const skipped = Math.max(best[(i + 1) * width + j], best[i * width + j + 1]);
      best[i * width + j] = isSame(i, j) ? Math.max(skipped, matched(i, j)) : skipped;
    }
  }
  const parts: Gap[] = [{ gone: [], fresh: [] }];
  let i = 0;
  let j = 0;
  while (i < gone.length && j < fresh.length) {
    const part = parts[parts.length - 1];
    if (isSame(i, j) && best[i * width + j] === matched(i, j)) {
      parts.push({ gone: [], fresh: [] });
      i++;
      j++;
    } else if (best[(i + 1) * width + j] >= best[i * width + j + 1]) part.gone.push(gone[i++]);
    else part.fresh.push(fresh[j++]);
  }
  parts[parts.length - 1].gone.push(...gone.slice(i));
  parts[parts.length - 1].fresh.push(...fresh.slice(j));
  return parts;
}

/** The gap without the pairs that `key` finds on both sides; `pair` hears of each. A null key never pairs. */
function withoutPairs(
  gap: Gap,
  keys: { gone(at: number): string | null; fresh(at: number): string | null },
  pair: (old: number, now: number) => void,
): Gap {
  const waiting = new Map<string, number[]>();
  // Backwards, so that `pop` gives the first one.
  for (let i = gap.gone.length - 1; i >= 0; i--) {
    const key = keys.gone(gap.gone[i]);
    if (key === null) continue;
    const places = waiting.get(key);
    if (places === undefined) waiting.set(key, [gap.gone[i]]);
    else places.push(gap.gone[i]);
  }
  const paired = new Set<number>();
  const fresh = gap.fresh.filter((at) => {
    const key = keys.fresh(at);
    const old = key === null ? undefined : waiting.get(key)?.pop();
    if (old === undefined) return true;
    paired.add(old);
    pair(old, at);
    return false;
  });
  return { gone: gap.gone.filter((at) => !paired.has(at)), fresh };
}

function withoutSame(gap: Gap, old: PageSide, now: PageSide): Gap {
  const text = (side: PageSide) => (at: number) => side.texts[at] ?? null;
  return withoutPairs(gap, { gone: text(old), fresh: text(now) }, () => {});
}

/** The words of a paragraph with a number in it, `#` for each number; null for any other one. */
function numberMask(side: PageSide, at: number): string | null {
  const text = side.texts[at];
  if (text === undefined) return null;
  const { mask, numbers } = shapeOf(text);
  return numbers.length === 0 ? null : mask;
}

/** Takes the paragraphs of one place that differ in their numbers only. */
function pairNumbers(gap: Gap, old: PageSide, now: PageSide, changes: PageChange[]): Gap {
  const keys = { gone: (at: number) => numberMask(old, at), fresh: (at: number) => numberMask(now, at) };
  return withoutPairs(gap, keys, (from, to) => changes.push(numberChange(old, from, now, to)));
}

/** The same for a paragraph that moved too, when its words are there once on each side. */
function pairMovedNumbers(gap: Gap, old: PageSide, now: PageSide, changes: PageChange[]): Gap {
  const once = (side: PageSide, places: readonly number[]): ((at: number) => string | null) => {
    const counts = new Map<string, number>();
    for (const at of places) {
      const mask = numberMask(side, at);
      if (mask !== null) counts.set(mask, (counts.get(mask) ?? 0) + 1);
    }
    return (at) => {
      const mask = numberMask(side, at);
      return mask !== null && counts.get(mask) === 1 && /\p{L}/u.test(mask) ? mask : null;
    };
  };
  const keys = { gone: once(old, gap.gone), fresh: once(now, gap.fresh) };
  return withoutPairs(gap, keys, (from, to) => changes.push(numberChange(old, from, now, to)));
}

function numberChange(old: PageSide, from: number, now: PageSide, to: number): PageChange {
  const before = shapeOf(old.texts[from]).numbers;
  const numbers = shapeOf(now.texts[to]).numbers.flatMap((value, slot) =>
    before[slot] === value ? [] : [{ slot, from: before[slot], to: value }],
  );
  return { type: 'number', old: from, now: to, numbers: numbers.slice(0, MAX_NUMBERS) };
}

// ---- Noise -------------------------------------------------------------------------------------------------------

/** How many looks in a row each place changed, by a key of the place. */
export type Streaks = Readonly<Record<string, number>>;

/** From this many looks in a row on a place is noise. */
export const NOISE_LOOKS = 3;
const MAX_STREAKS = 300;
/** So few paragraphs are a part the person picked, or a page with one thing on it. */
const FEW_UNITS = 12;

/** One place of a page that changed. `number` is null when the whole paragraph is another one. */
interface Part {
  change: PageChange;
  number: NumberChange | null;
  streak: number;
}

export interface Sifted {
  /** The changes that count, a number change with its counting numbers only. */
  changes: PageChange[];
  streaks: Streaks;
  /** What is left out; `fresh`: this look is the first that does. */
  ignored: Array<{ change: PageChange; value: string | null; fresh: boolean }>;
}

/**
 * Leaves out what changed in each of the last {@link NOISE_LOOKS} looks: a clock, a counter, an ad. When that is a
 * quarter of the few paragraphs that are compared, it is what the person watches, such as the price of a coin: then
 * only clocks, dates and ages go.
 */
export function siftNoise(changes: readonly PageChange[], old: PageSide, now: PageSide, before: Streaks): Sifted {
  const keyOf = placeKeys(changes, old, now);
  const streaks = new Map<string, number>();
  const parts = changes.map((change) =>
    (change.type === 'number' ? change.numbers : [null]).map((number): Part => {
      const key = keyOf(change, number);
      const streak = Math.min(1_000, (before[key] ?? 0) + 1);
      if (streaks.size < MAX_STREAKS) streaks.set(key, streak);
      return { change, number, streak };
    }),
  );
  const watched = parts.filter((of) => of.some((part) => part.streak >= NOISE_LOOKS && !isTime(part, now)));
  const keepsWatched = now.ids.length <= FEW_UNITS && watched.length * 4 >= now.ids.length;
  const isNoise = (part: Part): boolean => part.streak >= NOISE_LOOKS && (!keepsWatched || isTime(part, now));
  return {
    changes: parts.flatMap((of): PageChange[] => {
      const kept = of.filter((part) => !isNoise(part));
      if (kept.length === 0) return [];
      const change = kept[0].change;
      return change.type === 'number' ? [{ ...change, numbers: kept.map((part) => part.number!) }] : [change];
    }),
    streaks: Object.fromEntries(streaks),
    ignored: parts
      .flat()
      .filter(isNoise)
      .map(({ change, number, streak }) => ({
        change,
        value: number?.to ?? null,
        fresh: streak === NOISE_LOOKS,
      })),
  };
}

/** A time of day, a date, or "3 hours ago". */
function isTime(part: Part, now: PageSide): boolean {
  if (part.number === null || part.change.type !== 'number') return false;
  if (isClock(part.number.from) && isClock(part.number.to)) return true;
  return isAgo(now.texts[part.change.now] ?? '');
}

/** Keys that name the same place of a page in each look, though its text changes. */
function placeKeys(
  changes: readonly PageChange[],
  old: PageSide,
  now: PageSide,
): (change: PageChange, number: NumberChange | null) => string {
  const others = new Set(changes.flatMap((change) => (change.type === 'other' ? [change.now] : [])));
  const places: string[] = [];
  const counts = new Map<string, number>();
  let before = START;
  let inPlace = 0;
  for (const [at, id] of now.ids.entries()) {
    if (others.has(at)) {
      places.push(`p:${shortHash(before)}+${inPlace++}`);
      continue;
    }
    const text = now.texts[at];
    const words = text === undefined ? id : shapeOf(plainUnit(text)).mask;
    const key = shortHash(words.length > SHORT_UNIT ? words : `${before}\n${words}`);
    // Rows of a table can have the same words: each has its own number.
    const count = (counts.get(key) ?? 0) + 1;
    counts.set(key, count);
    places.push(`n:${key}#${count}`);
    before = words;
    inPlace = 0;
  }
  return (change, number) => {
    // A paragraph that comes and goes is known by its text, so a list that grows is never noise.
    if (change.type === 'new') return `t:${now.ids[change.now]}`;
    if (change.type === 'gone') return `t:${old.ids[change.old]}`;
    return number === null ? places[change.now] : `${places[change.now]}:${number.slot}`;
  };
}

/** The paragraph before a short one, for a reader who does not see the page. */
export function labelOf(side: PageSide, at: number): string | null {
  const text = side.texts[at];
  const before = at === 0 ? undefined : side.texts[at - 1];
  return text === undefined || before === undefined || text.length > SHORT_UNIT ? null : plainUnit(before);
}
