import { percentOf, percentText } from '../chart/percent';

/** The share of the way to the next stage that a stage stays flat for, at each end. */
const FLAT = 0.26;
/** The thinnest band in px: a stage of 0 keeps a line. */
const THINNEST = 2;
/** Free px on both sides of the thickest stage. */
const FREE = 8;

function eased(t: number): number {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

/** A level band needs this much width, and this much for each stage; else it is upright. */
export function isLevel(width: number, stages: number): boolean {
  return width >= 420 && width >= stages * 96;
}

/** The width of the band area of the upright form. */
export function uprightArea(width: number): number {
  return Math.min(220, Math.max(120, width * 0.44));
}

/** The stages as shares of the thickest one. */
export function funnelShares(values: readonly number[]): number[] {
  const most = Math.max(0, ...values);
  return values.map((value) => (most > 0 ? Math.max(0, value) / most : 0));
}

/** The share at `s` px of a band of `length`: flat across each stage, an eased step between two. */
export function shareAlong(shares: readonly number[], s: number, length: number): number {
  const last = shares.length - 1;
  if (last < 0) return 0;
  const at = s / (length / shares.length) - 0.5;
  if (at <= 0) return shares[0];
  if (at >= last) return shares[last];
  const stage = Math.floor(at);
  const t = at - stage;
  const step = t <= FLAT ? 0 : t >= 1 - FLAT ? 1 : eased((t - FLAT) / (1 - FLAT * 2));
  return shares[stage] + (shares[stage + 1] - shares[stage]) * step;
}

/** The thickness in px at `s` of a band of `length` in an area of `cross` px. */
export function thicknessAt(shares: readonly number[], s: number, length: number, cross: number): number {
  return Math.max(THINNEST, shareAlong(shares, s, length) * (cross - FREE * 2));
}

export interface FunnelStep {
  /** The share of the first stage; null when that is 0. */
  ofFirst: string | null;
  /** The share of the stage before; null for the first stage and after a stage of 0. */
  ofBefore: string | null;
  /** What was lost or gained since the stage before; null when nothing changed or there is nothing to compare with. */
  change: { text: string; up: boolean } | null;
}

export function funnelSteps(values: readonly number[]): FunnelStep[] {
  const first = values[0] ?? 0;
  return values.map((value, i) => {
    const before = i === 0 ? 0 : values[i - 1];
    return {
      ofFirst: first > 0 ? percentText(percentOf(value, first)) : null,
      ofBefore: before > 0 ? percentText(percentOf(value, before)) : null,
      change:
        before > 0 && value !== before
          ? { text: percentText(percentOf(Math.abs(value - before), before)), up: value > before }
          : null,
    };
  });
}
