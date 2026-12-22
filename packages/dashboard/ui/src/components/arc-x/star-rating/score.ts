/** Scores in stars. The phone uses the same rules. */

/** The most stars a row has room for. */
const MOST = 10;

/** How many stars a rating has: whole, 1 to 10; 5 for no number. */
export function starCount(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 5;
  return Math.min(MOST, Math.max(1, Math.round(value)));
}

/** The nearest half star of a value, 0 to `max`: 4.3 shows as 4.5. */
export function halfStars(value: number, max: number): number {
  return Math.min(max, Math.max(0, Math.round(value * 2) / 2));
}

/** The whole score of a bound value, 0 to `max`; 0 is no rating. */
export function wholeStars(value: number, max: number): number {
  return Math.min(max, Math.max(0, Math.round(value)));
}

/** The score at `x` in a row of `max` equal cells, `width` wide in all: 0 before the first cell, `max` past the last. */
export function scoreAt(x: number, width: number, max: number): number {
  if (!(width > 0) || x < 0) return 0;
  return Math.min(max, Math.floor((x / width) * max) + 1);
}
