import { on, type Leg, type Point } from './labels';

const n = (value: number): string => value.toFixed(2);

/** The first `share` of a leg, as a path of its own: the dashes stay where they are while it grows. */
export function legPath(leg: Leg, share = 1): string {
  if (share <= 0) return '';
  const { a, b, c } = leg;
  if (share >= 1) return `M${n(a.x)} ${n(a.y)}Q${n(c.x)} ${n(c.y)} ${n(b.x)} ${n(b.y)}`;
  const turn = { x: a.x + (c.x - a.x) * share, y: a.y + (c.y - a.y) * share };
  const end = on(leg, share);
  return `M${n(a.x)} ${n(a.y)}Q${n(turn.x)} ${n(turn.y)} ${n(end.x)} ${n(end.y)}`;
}

/** The share of a side that the handles of the curve at its ends are long. */
const SOFT = 0.3;

/**
 * A closed curve through all points: at each one it goes in the direction of the line between its neighbors. The handles
 * follow the length of their side, so sides of very different length make no loops.
 */
export function softPath(points: readonly Point[]): string {
  const count = points.length;
  const ways = points.map((_, i) => {
    const before = points[(i + count - 1) % count];
    const after = points[(i + 1) % count];
    const far = Math.hypot(after.x - before.x, after.y - before.y) || 1;
    return { x: (after.x - before.x) / far, y: (after.y - before.y) / far };
  });
  let path = `M${n(points[0].x)} ${n(points[0].y)}`;
  points.forEach((p, i) => {
    const next = (i + 1) % count;
    const q = points[next];
    const reach = Math.hypot(q.x - p.x, q.y - p.y) * SOFT;
    path += `C${n(p.x + ways[i].x * reach)} ${n(p.y + ways[i].y * reach)}`;
    path += ` ${n(q.x - ways[next].x * reach)} ${n(q.y - ways[next].y * reach)} ${n(q.x)} ${n(q.y)}`;
  });
  return `${path}Z`;
}
