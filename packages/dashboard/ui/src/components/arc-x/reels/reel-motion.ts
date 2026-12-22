// Adapted from the Arc Pro component date-reel (not MIT); see components/arc/PROVENANCE.md.
import { motionX } from '../motion/motion';

/** The physics of one reel: `at` is the row in the lens, in rows, and `speed` is in rows a second. */
export interface Reel {
  at: number;
  speed: number;
  mode: 'idle' | 'drag' | 'decay' | 'spring' | 'wheel';
  target: number;
  /** How fast a flick runs out, per second. */
  rate: number;
  /** The pull toward `target`, and what slows the reel. */
  k: number;
  c: number;
  wheelAt: number;
  samples: { time: number; at: number }[];
}

export interface ReelSize {
  count: number;
  /** The rows go around without an end. */
  loop: boolean;
}

/** Rows drawn, and the turn from one to the next. */
export const SLOTS = 11;
export const HALF = (SLOTS - 1) / 2;
export const TURN = (20 * Math.PI) / 180;
/** The drum's radius in rows. */
export const RADIUS = 1 / (2 * Math.sin(TURN / 2));

/** ms after the last turn of the mouse wheel before the reel lands. */
export const WHEEL_REST = 100;
/** Rows a second: a flick is not faster, and a slower one only lands. */
const FASTEST = 60;
const SLOWEST = 0.5;

export const mod = (value: number, size: number): number => ((value % size) + size) % size;
export const clamp = (value: number, min: number, max: number): number => Math.min(max, Math.max(min, value));

export function restingReel(at: number): Reel {
  return {
    at,
    speed: 0,
    mode: 'idle',
    target: at,
    rate: 0,
    k: 0,
    c: 0,
    wheelAt: 0,
    samples: [],
  };
}

/** The row a reel can stop on. */
export function snap(at: number, size: ReelSize): number {
  const row = Math.round(at);
  return size.loop ? row : clamp(row, 0, size.count - 1);
}

/** The entry on a row. */
export function entryOf(row: number, size: ReelSize): number {
  return size.loop ? mod(row, size.count) : clamp(row, 0, size.count - 1);
}

/** The row of `entry` that is the shortest way from `from`. */
export function rowOf(entry: number, from: number, size: ReelSize): number {
  if (!size.loop) return clamp(entry, 0, size.count - 1);
  const half = size.count / 2;
  return from + mod(entry - from + half, size.count) - half;
}

/** Past an end the reel follows the finger less and less. */
export function held(at: number, size: ReelSize): number {
  if (size.loop) return at;
  const give = (over: number): number => (over * 0.55 * 2.4) / (2.4 + 0.55 * over);
  if (at < 0) return -give(-at);
  const last = size.count - 1;
  return at > last ? last + give(at - last) : at;
}

/** Critically damped: the reel never passes its row. */
export function springTo(reel: Reel, target: number, k: number = motionX.reel.land): void {
  reel.mode = 'spring';
  reel.target = target;
  reel.k = k;
  reel.c = 2 * Math.sqrt(k);
}

export function land(reel: Reel, at: number): void {
  Object.assign(reel, restingReel(at));
}

/** The speed of the last 100 ms of a drag; none when the finger stood still before it left. */
export function speedOf(reel: Reel, now: number): number {
  const first = reel.samples[0];
  const last = reel.samples[reel.samples.length - 1];
  if (first === undefined || last === undefined || last.time - first.time <= 8 || now - last.time >= 90) return 0;
  return clamp((last.at - first.at) / ((last.time - first.time) / 1000), -FASTEST, FASTEST);
}

/** Lets go of a reel: a flick keeps its speed and runs out on a row, anything else lands on the nearest one. */
export function release(reel: Reel, speed: number, size: ReelSize): void {
  reel.speed = speed;
  const outside = !size.loop && (reel.at < 0 || reel.at > size.count - 1);
  if (outside || Math.abs(speed) < SLOWEST) {
    springTo(reel, snap(reel.at, size));
    return;
  }
  const far = reel.at + speed * 0.32;
  const target = snap(far, size);
  const rate = speed / (target - reel.at);
  if (target === Math.round(far) && rate > 2.2 && rate < 14) {
    reel.mode = 'decay';
    reel.target = target;
    reel.rate = rate;
    return;
  }
  springTo(reel, target, 170);
}

/** It stands on its row, or is so near that the rest of its way does not show. */
export function settled(reel: Reel): boolean {
  return reel.mode === 'idle' || (reel.mode === 'spring' && Math.abs(reel.at - reel.target) < 0.04);
}

/** One frame of `seconds`. */
export function advance(reel: Reel, seconds: number, now: number, size: ReelSize): void {
  if (reel.mode === 'idle' || reel.mode === 'drag') return;
  if (reel.mode === 'wheel') {
    const before = reel.at;
    reel.at += (reel.target - reel.at) * (1 - Math.exp(-22 * seconds));
    reel.speed = seconds > 0 ? (reel.at - before) / seconds : 0;
    if (now - reel.wheelAt > WHEEL_REST) springTo(reel, snap(reel.target, size));
    return;
  }
  if (reel.mode === 'decay') {
    const gap = (reel.target - reel.at) * Math.exp(-reel.rate * seconds);
    reel.at = reel.target - gap;
    reel.speed = reel.rate * gap;
    if (Math.abs(gap) < 0.45) {
      // A rate over twice the flick's speeds the reel up again. 8 is a little over it, so the reel does not creep to its
      // row; the rate of a click (16) would show as a jerk.
      const rate = Math.max(reel.rate, 8);
      springTo(reel, reel.target, rate * rate);
    }
    return;
  }
  const slice = 1 / 240;
  for (let time = 0; time < seconds; time += slice) {
    const step = Math.min(slice, seconds - time);
    reel.speed += (-reel.k * (reel.at - reel.target) - reel.c * reel.speed) * step;
    reel.at += reel.speed * step;
  }
  if (Math.abs(reel.at - reel.target) < 0.0015 && Math.abs(reel.speed) < 0.02) land(reel, reel.target);
}
