/**
 * Where the lines, the names and the marks of a map stand. The iPhone app has the same steps and the same numbers: a change
 * here is a change there too, and both have the cases of `gen-ui-route`.
 */

export interface Point {
  x: number;
  y: number;
}

export interface Size {
  w: number;
  h: number;
}

export interface Box extends Point, Size {}

/** A curve from `a` over the control point `c` to `b`. */
export interface Leg {
  a: Point;
  b: Point;
  c: Point;
}

export interface Mark {
  box: Box;
  /** False: only the icon has room. */
  words: boolean;
}

/** The radius of a place. */
export const DOT = 11;
/** Between a dot and its name. */
const GAP = 5;
/** Free at the edge of the map. */
const EDGE = 6;
/** How far two legs between the same places stand apart, each from the middle. */
const BOW = 14;

/** `stops` are indexes into `points`: one leg to each stop after the first. */
export function legs(points: readonly Point[], stops: readonly number[]): Leg[] {
  const pairs = new Map<string, number>();
  const list = stops.slice(1).map((b, i) => {
    const a = stops[i];
    const key = `${Math.min(a, b)}-${Math.max(a, b)}`;
    const nth = pairs.get(key) ?? 0;
    pairs.set(key, nth + 1);
    return { a, b, key, nth };
  });
  return list.map(({ a, b, key, nth }) => {
    const count = pairs.get(key) ?? 1;
    const p = points[a];
    const q = points[b];
    const [low, high] = a < b ? [p, q] : [q, p];
    const far = Math.hypot(high.x - low.x, high.y - low.y) || 1;
    const bow = count > 1 ? (nth - (count - 1) / 2) * 2 * BOW : 0;
    // A curve goes half as far as its control point.
    const c = {
      x: (p.x + q.x) / 2 - ((high.y - low.y) / far) * bow * 2,
      y: (p.y + q.y) / 2 + ((high.x - low.x) / far) * bow * 2,
    };
    return { a: p, b: q, c };
  });
}

/** The point at a share of a leg. */
export function on({ a, b, c }: Leg, t: number): Point {
  const u = 1 - t;
  return {
    x: u * u * a.x + 2 * u * t * c.x + t * t * b.x,
    y: u * u * a.y + 2 * u * t * c.y + t * t * b.y,
  };
}

/** Two boxes with less than 3 between them. */
const meets = (r: Box, s: Box): boolean =>
  r.x < s.x + s.w + 3 && s.x < r.x + r.w + 3 && r.y < s.y + s.h + 3 && s.y < r.y + r.h + 3;

const inside = (r: Box, map: Size): boolean =>
  r.x >= EDGE && r.y >= EDGE && r.x + r.w <= map.w - EDGE && r.y + r.h <= map.h - EDGE;

function covers(r: Box, dot: Point, more: number): boolean {
  const x = Math.max(r.x, Math.min(dot.x, r.x + r.w));
  const y = Math.max(r.y, Math.min(dot.y, r.y + r.h));
  return Math.hypot(dot.x - x, dot.y - y) < DOT + more;
}

/** The eight places of a name around its dot, the best first: right, left, below, above, then the corners. */
function spots(p: Point, s: Size): Box[] {
  const far = DOT + GAP;
  const near = DOT * 0.7 + GAP * 0.5;
  return [
    [p.x + far, p.y - s.h / 2],
    [p.x - far - s.w, p.y - s.h / 2],
    [p.x - s.w / 2, p.y + far],
    [p.x - s.w / 2, p.y - far - s.h],
    [p.x + near, p.y + near],
    [p.x + near, p.y - near - s.h],
    [p.x - near - s.w, p.y + near],
    [p.x - near - s.w, p.y - near - s.h],
  ].map(([x, y]) => ({ x, y, w: s.w, h: s.h }));
}

/** How many of the points between the `parts` of each leg a box covers. */
function crossed(r: Box, lines: readonly Leg[], parts = 24): number {
  let n = 0;
  for (const leg of lines) {
    for (let i = 1; i < parts; i += 1) {
      const p = on(leg, i / parts);
      if (p.x > r.x && p.x < r.x + r.w && p.y > r.y && p.y < r.y + r.h) n += 1;
    }
  }
  return n;
}

/** The box of each name, or null when none of its places is free. */
export function names(
  map: Size,
  points: readonly Point[],
  sizes: readonly Size[],
  lines: readonly Leg[],
): (Box | null)[] {
  const out: (Box | null)[] = points.map(() => null);
  const left = new Set(points.keys());
  const free = points.map((p, i) =>
    spots(p, sizes[i])
      .map((box, spot) => ({ box, cost: spot + 4 * crossed(box, lines) }))
      .filter(({ box }) => inside(box, map) && !points.some((q, j) => j !== i && covers(box, q, 2)))
      .sort((a, b) => a.cost - b.cost),
  );
  while (left.size > 0) {
    // The one with the fewest free places goes first.
    let next = -1;
    for (const i of left) if (next < 0 || free[i].length < free[next].length) next = i;
    left.delete(next);
    const box = free[next][0]?.box ?? null;
    out[next] = box;
    if (box !== null) for (const i of left) free[i] = free[i].filter((spot) => !meets(spot.box, box));
  }
  return out;
}

/** This much of a leg stays in sight beside its mark. */
const SEEN = 16;

/** How much of a leg is neither under a box nor under the dots at its ends. */
function seen(leg: Leg, r: Box): number {
  let sum = 0;
  for (let i = 0; i < 48; i += 1) {
    const p = on(leg, i / 48);
    const q = on(leg, (i + 1) / 48);
    const x = (p.x + q.x) / 2;
    const y = (p.y + q.y) / 2;
    const hidden =
      (x > r.x && x < r.x + r.w && y > r.y && y < r.y + r.h) ||
      Math.hypot(x - leg.a.x, y - leg.a.y) < DOT ||
      Math.hypot(x - leg.b.x, y - leg.b.y) < DOT;
    if (!hidden) sum += Math.hypot(q.x - p.x, q.y - p.y);
  }
  return sum;
}

/**
 * `sizes`: each mark with its words, null for a leg with none; `icon`: the side of one without words. A mark stands on its
 * own leg only, and that leg is still to be seen.
 */
export function marks(
  map: Size,
  points: readonly Point[],
  sizes: readonly (Size | null)[],
  icon: number,
  lines: readonly Leg[],
  taken: readonly (Box | null)[],
): (Mark | null)[] {
  const boxes = taken.filter((box) => box !== null);
  return lines.map((leg, i) => {
    const full = sizes[i];
    if (full === null) return null;
    const others = lines.filter((other) => other !== leg);
    // In the middle of the words, else on their icon or their end, so that they stand beside the leg; else the icon alone.
    const tries = [
      { ...full, words: true, at: full.w / 2 },
      { ...full, words: true, at: icon / 2 },
      { ...full, words: true, at: full.w - icon / 2 },
      { w: icon, h: icon, words: false, at: icon / 2 },
    ];
    for (const { w, h, words, at } of tries) {
      for (const t of [0.5, 0.42, 0.58, 0.34, 0.66]) {
        const p = on(leg, t);
        const box = { x: p.x - at, y: p.y - h / 2, w, h };
        const ok =
          inside(box, map) &&
          !points.some((q) => covers(box, q, 1)) &&
          !boxes.some((other) => meets(other, box)) &&
          seen(leg, box) >= SEEN &&
          crossed(box, others, 96) === 0;
        if (!ok) continue;
        boxes.push(box);
        return { box, words };
      }
    }
    return null;
  });
}

/** Whether a closed shape with straight sides holds a point. */
export function holds(shape: readonly Point[], { x, y }: Point): boolean {
  let held = false;
  shape.forEach((p, i) => {
    const q = shape[(i + 1) % shape.length];
    if (p.y > y !== q.y > y && x < ((q.x - p.x) * (y - p.y)) / (q.y - p.y) + p.x) held = !held;
  });
  return held;
}

/** Between two tries for the name of an area. */
const STEP = 8;

/**
 * The box of the name of each area: free, all of it over the area, as near as it can be to the middle of the part of the
 * area that is on the map. Null when there is no such place.
 */
export function areaNames(
  map: Size,
  areas: readonly (readonly Point[])[],
  sizes: readonly (Size | null)[],
  points: readonly Point[],
  lines: readonly Leg[],
  taken: readonly (Box | null)[],
): (Box | null)[] {
  const boxes = taken.filter((box) => box !== null);
  return areas.map((shape, i) => {
    const size = sizes[i];
    if (size === null) return null;
    const held: Point[] = [];
    for (let y = STEP / 2; y < map.h; y += STEP) {
      for (let x = STEP / 2; x < map.w; x += STEP) if (holds(shape, { x, y })) held.push({ x, y });
    }
    const middle = {
      x: held.reduce((sum, p) => sum + p.x, 0) / held.length,
      y: held.reduce((sum, p) => sum + p.y, 0) / held.length,
    };
    let best: { box: Box; cost: number } | null = null;
    for (const p of held) {
      const box = { x: p.x - size.w / 2, y: p.y - size.h / 2, w: size.w, h: size.h };
      const corners = [
        { x: box.x, y: box.y },
        { x: box.x + box.w, y: box.y },
        { x: box.x, y: box.y + box.h },
        { x: box.x + box.w, y: box.y + box.h },
      ];
      const ok =
        inside(box, map) &&
        corners.every((corner) => holds(shape, corner)) &&
        !points.some((q) => covers(box, q, 4)) &&
        !boxes.some((other) => meets(other, box));
      if (!ok) continue;
      const wider = { x: box.x - 4, y: box.y - 4, w: box.w + 8, h: box.h + 8 };
      const cost =
        Math.hypot(p.x - middle.x, p.y - middle.y) + 15 * crossed(box, lines, 96) + 5 * crossed(wider, lines, 96);
      if (best === null || cost < best.cost) best = { box, cost };
    }
    if (best === null) return null;
    boxes.push(best.box);
    return best.box;
  });
}

export type Corner = 'bottom-end' | 'bottom-start' | 'top-end' | 'top-start';

/** The corner for the word "Sketch": the first one where it covers nothing, else the one where it covers least. */
export function freeCorner(
  map: Size,
  size: Size,
  points: readonly Point[],
  lines: readonly Leg[],
  taken: readonly (Box | null)[],
): Corner {
  const [left, top] = [EDGE + 2, EDGE + 2];
  const [right, bottom] = [map.w - left - size.w, map.h - top - size.h];
  const corners: [Corner, Point][] = [
    ['bottom-end', { x: right, y: bottom }],
    ['bottom-start', { x: left, y: bottom }],
    ['top-end', { x: right, y: top }],
    ['top-start', { x: left, y: top }],
  ];
  let best: { corner: Corner; cost: number } | null = null;
  for (const [corner, at] of corners) {
    const box = { ...at, ...size };
    const cost =
      crossed(box, lines) +
      100 * points.filter((p) => covers(box, p, 2)).length +
      100 * taken.filter((other) => other !== null && meets(other, box)).length;
    if (best === null || cost < best.cost) best = { corner, cost };
  }
  return best?.corner ?? 'bottom-end';
}
