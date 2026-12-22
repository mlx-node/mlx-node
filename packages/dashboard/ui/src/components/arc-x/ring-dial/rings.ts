/** The dial is drawn in a square of this many units. */
export const DIAL = 220;
export const DIAL_CENTER = DIAL / 2;
const OUTER = 106;

export interface RingBand {
  outer: number;
  inner: number;
  /** The radius of the middle of the band. */
  middle: number;
  /** A multiple of 4, so a tick stands at the top, the right, the bottom and the left. */
  ticks: number;
}

/** The bands of 1 to 4 rings, from the outside in. Four are thinner, so a number still fits in the middle. */
export function ringBands(count: number): RingBand[] {
  const band = count > 3 ? 11 : 13;
  const gap = count > 3 ? 6 : 7;
  return Array.from({ length: count }, (_, i) => {
    const outer = OUTER - i * (band + gap);
    const middle = outer - band / 2;
    return { outer, inner: outer - band, middle, ticks: 4 * Math.round((2 * Math.PI * middle) / 44) };
  });
}

/** The value of a ring as a share of its goal. Null, less than 0 and a goal of 0 have none. */
export function ringShare(value: number | null, max: number): number {
  return value !== null && value > 0 && max > 0 ? value / max : 0;
}

/** What a share draws: the arc, the second lap over 100%, the turn of the marker in degrees, and whether it shows. */
export function ringArc(share: number): { arc: number; lap: number; turn: number; marked: boolean } {
  return {
    arc: Math.min(1, Math.max(0, share)),
    lap: Math.min(1, Math.max(0, share - 1)),
    turn: (Math.max(0, share) * 360) % 360,
    marked: share > 0.005,
  };
}
