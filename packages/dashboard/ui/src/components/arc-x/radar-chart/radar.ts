export interface Point {
  x: number;
  y: number;
}

/** Where the label of an axis stands: centered over or under the web, or beside it, toward the edge. */
export type LabelSide = 'middle' | 'start' | 'end';

const WIDEST = 240;
const NARROWEST = 140;
/** The label past the end of its axis: sideways, and up or down. */
const LABEL_X = 10;
const LABEL_Y = 12;
/** Room over the top point and under the lowest point: two lines of a label and its distance. */
const BAND = 40;

/** Where an axis goes from the center: the first one up, then clockwise. */
export function axisWay(axis: number, count: number): Point {
  const angle = (axis / Math.max(1, count)) * Math.PI * 2;
  return { x: Math.sin(angle), y: -Math.cos(angle) };
}

export function labelSide(axis: number, count: number): LabelSide {
  const { x } = axisWay(axis, count);
  return Math.abs(x) < 0.2 ? 'middle' : x > 0 ? 'start' : 'end';
}

/** The room beside the web for the longest word of the side labels. */
export function labelRoom(longestWord: number): number {
  return Math.min(84, Math.max(46, longestWord + LABEL_X));
}

/** The diameter of the web in a plot of `width`. */
export function webSize(width: number, room: number): number {
  return Math.min(WIDEST, Math.max(NARROWEST, width - room * 2));
}

/** The point of an axis where its label starts, from the center: `x` is the near edge of a side label. */
export function labelPoint(axis: number, count: number, radius: number): Point {
  const way = axisWay(axis, count);
  return { x: way.x * (radius + LABEL_X), y: way.y * (radius + LABEL_Y) };
}

/** The top of a label of `height`, from the center of the web. */
export function labelTop(axis: number, count: number, radius: number, height: number): number {
  const { y } = labelPoint(axis, count, radius);
  const way = axisWay(axis, count).y;
  return way < -0.8 ? y - height : way > 0.8 ? y : y - height / 2;
}

/** The center and the height of the plot, for labels of these heights. */
export function radarBox(radius: number, heights: readonly number[]): { center: number; height: number } {
  const count = heights.length;
  let over = radius + BAND;
  let under = Math.max(0, ...heights.map((_, axis) => axisWay(axis, count).y)) * radius + BAND;
  heights.forEach((height, axis) => {
    const top = labelTop(axis, count, radius, height);
    over = Math.max(over, -top);
    under = Math.max(under, top + height);
  });
  return { center: Math.ceil(over), height: Math.ceil(over) + Math.ceil(under) };
}

/** The value of each axis as a share of the way to the edge, held in 0 to 1. */
export function radarShares(values: readonly (number | null)[], max: number): number[] {
  return values.map((value) => (value === null || !(max > 0) ? 0 : Math.min(1, Math.max(0, value / max))));
}

/** The axis nearest to the angle of a point from the center; null within 12% of the radius, where no axis is near. */
export function nearestAxis(x: number, y: number, count: number, radius: number): number | null {
  if (Math.hypot(x, y) < radius * 0.12) return null;
  const turn = (Math.atan2(x, -y) + Math.PI * 2) % (Math.PI * 2);
  return Math.round(turn / ((Math.PI * 2) / count)) % count;
}
