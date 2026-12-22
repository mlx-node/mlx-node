import { PERCENT_NOISE, tenthsOf } from '../chart/percent';

/** The share of each value in the sum of the values over 0. A value that is null, 0 or less has none. */
export function sharesOf(values: readonly (number | null)[]): number[] {
  const parts = values.map((value) => (value !== null && value > 0 ? value : 0));
  const total = parts.reduce((sum, value) => sum + value, 0);
  return parts.map((value) => (total > 0 ? value / total : 0));
}

/**
 * The shares of one bar as text: whole percents when all of them are whole, else one decimal for all. A share over 0
 * that rounds to 0.0% is `<0.1%`; no share is `0%`.
 */
export function shareTexts(shares: readonly number[]): string[] {
  const percents = shares.map((share) => share * 100);
  const whole = percents.every((percent) => Math.abs(percent - Math.round(percent)) < PERCENT_NOISE);
  return percents.map((percent) => {
    if (percent <= 0) return '0%';
    if (whole) return `${String(Math.round(percent))}%`;
    const tenths = tenthsOf(percent);
    return tenths === 0 ? '<0.1%' : `${(tenths / 10).toFixed(1)}%`;
  });
}

/** A picked part gets this much of the bar wider. */
const GROW = 0.045;
/** A thin part that is picked opens for its name and share up to this much of the bar. */
const FIT_MOST = 0.42;
const WIDEST = 0.9;

/**
 * The widths of the parts, as shares of the bar. The picked part is wider, at least as wide as its label needs (`fit`, a
 * share of the bar too); the others give way in proportion.
 */
export function shareWidths(shares: readonly number[], picked: number | null, fit: number): number[] {
  const base = picked === null ? 0 : (shares[picked] ?? 0);
  if (base <= 0 || base >= 1) return [...shares];
  const grown = Math.min(Math.max(base + GROW, Math.min(fit, FIT_MOST)), WIDEST);
  if (grown <= base) return [...shares];
  const rest = (1 - grown) / (1 - base);
  return shares.map((share, i) => (i === picked ? grown : share * rest));
}

/** The start and the end of each part. */
export function shareEdges(widths: readonly number[]): [number, number][] {
  let at = 0;
  return widths.map((width) => {
    const start = at;
    at = Math.min(1, at + width);
    return [start, at];
  });
}

/** The part at `x`, a share of the bar from its start; null on no part. */
export function shareAt(shares: readonly number[], x: number): number | null {
  const at = shareEdges(shares).findIndex(([start, end], i) => shares[i] > 0 && x >= start && x < end);
  return at === -1 ? null : at;
}

/** What a part of `px` shows: its name and share, its share, or nothing. */
export function shareLabel(px: number, name: number, share: number): 'full' | 'short' | 'none' {
  if (px <= 0) return 'none';
  return px >= name + share + 30 ? 'full' : px >= share + 26 ? 'short' : 'none';
}
