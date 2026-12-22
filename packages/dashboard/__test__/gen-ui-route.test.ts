import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vite-plus/test';

import { mapsUrl } from '../ui/src/components/arc-x/gen-ui/open-maps.js';
import {
  areaNames,
  freeCorner,
  holds,
  legs,
  marks,
  names,
  on,
  type Box,
  type Leg,
  type Mark,
  type Point,
  type Size,
} from '../ui/src/components/arc-x/route-map/labels.js';
import { legPath, softPath } from '../ui/src/components/arc-x/route-map/shapes.js';

interface LabelCase {
  name: string;
  map: Size;
  points: Point[];
  stops: number[];
  nameSizes: Size[];
  markSizes: (Size | null)[];
  legs: Leg[];
  names: (Box | null)[];
  marks: (Mark | null)[];
}

interface AreaCase {
  name: string;
  map: Size;
  points: Point[];
  stops: number[];
  taken: (Box | null)[];
  areas: Point[][];
  areaSizes: (Size | null)[];
  areaNames: (Box | null)[];
  sketch: Size;
  corner: string;
}

/** The iPhone app reads the same files: both must put everything in the same place. */
function casesOf<T>(file: string): T[] {
  return JSON.parse(readFileSync(new URL(`./fixtures/${file}`, import.meta.url), 'utf8')) as T[];
}

/** `got`, with the numbers of `want` where they are as near as the two decimals of the files. */
function near(got: unknown, want: unknown): unknown {
  if (typeof got === 'number') return typeof want === 'number' && Math.abs(got - want) < 0.02 ? want : got;
  if (Array.isArray(got)) return got.map((item, i) => near(item, Array.isArray(want) ? want[i] : undefined));
  if (got === null || typeof got !== 'object') return got;
  const other = new Map(want !== null && typeof want === 'object' ? Object.entries(want) : []);
  return Object.fromEntries(Object.entries(got).map(([key, item]) => [key, near(item, other.get(key))]));
}

/** The square with this corner and side. */
const square = (x: number, y: number, side: number): Point[] => [
  { x, y },
  { x: x + side, y },
  { x: x + side, y: y + side },
  { x, y: y + side },
];

describe('the labels of a route map', () => {
  const cases = casesOf<LabelCase>('route-labels.json');

  it('has all cases', () => {
    expect(cases).toHaveLength(12);
  });

  it.each(cases)('$name', (one) => {
    const lines = legs(one.points, one.stops);
    expect(near(lines, one.legs)).toEqual(one.legs);
    const boxes = names(one.map, one.points, one.nameSizes, lines);
    expect(near(boxes, one.names)).toEqual(one.names);
    const ways = marks(one.map, one.points, one.markSizes, 20, lines, boxes);
    expect(near(ways, one.marks)).toEqual(one.marks);
  });

  it('bows the legs between the same two places to both sides', () => {
    const [there, back] = legs(
      [
        { x: 0, y: 0 },
        { x: 100, y: 0 },
      ],
      [0, 1, 0],
    );
    expect(on(there, 0.5)).toEqual({ x: 50, y: -14 });
    expect(on(back, 0.5)).toEqual({ x: 50, y: 14 });
  });
});

describe('the names of areas and the word in the corner', () => {
  const cases = casesOf<AreaCase>('route-areas.json');

  it('has all cases', () => {
    expect(cases).toHaveLength(8);
  });

  it.each(cases)('$name', (one) => {
    const lines = legs(one.points, one.stops);
    const boxes = areaNames(one.map, one.areas, one.areaSizes, one.points, lines, one.taken);
    expect(near(boxes, one.areaNames)).toEqual(one.areaNames);
    expect(freeCorner(one.map, one.sketch, one.points, lines, [...one.taken, ...boxes])).toBe(one.corner);
  });

  it('puts a name in the middle of what is on the map', () => {
    const map = { w: 400, h: 200 };
    const [box] = areaNames(map, [square(200, -200, 400)], [{ w: 40, h: 16 }], [], [], []);
    expect(box).toEqual({ x: 280, y: 92, w: 40, h: 16 });
  });

  it('leaves a name out that is wider than its area', () => {
    const map = { w: 400, h: 200 };
    expect(areaNames(map, [square(100, 50, 60), square(200, 50, 60)], [{ w: 90, h: 16 }, null], [], [], [])).toEqual([
      null,
      null,
    ]);
  });

  it('goes to the first corner with nothing in it', () => {
    const map = { w: 300, h: 200 };
    const word = { w: 34, h: 16 };
    const [low, left] = [
      { x: 280, y: 180 },
      { x: 20, y: 180 },
    ];
    expect(freeCorner(map, word, [], [], [])).toBe('bottom-end');
    expect(freeCorner(map, word, [low], [], [])).toBe('bottom-start');
    expect(freeCorner(map, word, [low, left], [], [])).toBe('top-end');
    expect(freeCorner(map, word, [low, left], [], [{ x: 250, y: 6, w: 40, h: 16 }])).toBe('top-start');
  });

  it('knows what is in a shape', () => {
    const shape = square(10, 10, 20);
    expect(holds(shape, { x: 20, y: 20 })).toBe(true);
    expect(holds(shape, { x: 40, y: 20 })).toBe(false);
    expect(holds(shape, { x: 20, y: 5 })).toBe(false);
  });
});

describe('the lines of a route map', () => {
  const leg: Leg = { a: { x: 0, y: 0 }, b: { x: 100, y: 0 }, c: { x: 50, y: 40 } };

  it('draws the first part of a leg on the same curve', () => {
    expect(legPath(leg)).toBe('M0.00 0.00Q50.00 40.00 100.00 0.00');
    expect(legPath(leg, 0.5)).toBe('M0.00 0.00Q25.00 20.00 50.00 20.00');
    expect(legPath(leg, 0)).toBe('');
  });

  it('goes round through every point of an area and closes', () => {
    const path = softPath(square(0, 0, 100));
    expect(path.startsWith('M0.00 0.00C')).toBe(true);
    expect(path.endsWith(' 0.00 0.00Z')).toBe(true);
    for (const corner of ['100.00 0.00C', '100.00 100.00C', '0.00 100.00C']) expect(path).toContain(corner);
  });

  it('draws points on one place without a number that is none', () => {
    const one = { x: 5, y: 5 };
    expect(softPath([one, one, one])).not.toContain('NaN');
  });
});

describe('the address of a map', () => {
  it('keeps any name whole', () => {
    expect(mapsUrl('Café & Bar #2, 東京')).toBe(
      `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent('Café & Bar #2, 東京')}`,
    );
    expect(new URL(mapsUrl('a&query=b')).searchParams.getAll('query')).toEqual(['a&query=b']);
  });
});
