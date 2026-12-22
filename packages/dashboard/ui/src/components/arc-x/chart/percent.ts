/** Shares come from divisions: one this close to a whole percent is that percent, so 0.3 of 0.1 + 0.2 is 100%. */
export const PERCENT_NOISE = 1e-6;

const WHOLE = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });

/** Tenths of a percent, so a half goes up on the page and on the phone. */
export function tenthsOf(percent: number): number {
  return Math.round(percent * 10);
}

/**
 * The percent of a flow, a ring or a funnel (`UiPercent.text` on the phone): 0 is `0%`, under 0.05 `<0.1%`, under 10 one
 * decimal without `.0`, from 10 whole, from 99.5 to just under 100 `>99%`, over 100 whole. Nothing reads as full before
 * it is.
 */
export function percentText(percent: number): string {
  if (!(percent > 0)) return '0%';
  if (percent < 0.05) return '<0.1%';
  const tenths = tenthsOf(percent);
  if (tenths < 100) return tenths % 10 === 0 ? `${String(tenths / 10)}%` : `${(tenths / 10).toFixed(1)}%`;
  if (percent >= 99.5 && percent < 100 - PERCENT_NOISE) return '>99%';
  return `${WHOLE.format(Math.round(percent))}%`;
}

/** `part` of `whole` as a percent, 0 when there is no whole. */
export function percentOf(part: number, whole: number): number {
  return whole > 0 ? (part / whole) * 100 : 0;
}
