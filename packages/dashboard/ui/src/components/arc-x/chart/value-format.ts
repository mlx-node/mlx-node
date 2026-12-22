const COMPACT = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 });
const TICK = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 2 });
const PRECISE = [
  new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 }),
  new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 }),
  new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }),
] as const;

/** The tick text of a chart whose values can be of any size: compact from 10,000, so the y gutter holds it. */
export function compactTick(value: number): string {
  return TICK.format(value);
}

/** The default value and tick text of an own chart: 2 decimals below 10, 1 below 100, compact from 10,000. */
export function defaultChartFormat(value: number): string {
  const size = Math.abs(value);
  if (size >= 10_000) return COMPACT.format(value);
  return PRECISE[size < 10 ? 0 : size < 100 ? 1 : 2].format(value);
}

/** Approximate rendered width of an 11 px tabular label, for sparse x labels. */
export function labelWidthPx(text: string): number {
  return text.length * 6.4 + 14;
}

const MONEY: ReadonlySet<string> = new Set(['$', '£', '¥', '€', '₹', '₩']);

export function isMoney(unit: string | undefined): boolean {
  return unit !== undefined && MONEY.has(unit);
}

/**
 * A formatted value with its unit: '' adds nothing, a currency sign goes before the number (-$250), '%' and '°C'
 * follow it with no space, any other unit after a space. The formatter of a chart prints the bare number; a formatter
 * that prints its own unit goes with unit ''.
 */
export function withUnit(text: string, unit: string | undefined): string {
  if (unit === undefined || unit === '') return text;
  if (isMoney(unit)) return text.startsWith('-') ? `-${unit}${text.slice(1)}` : `${unit}${text}`;
  return unit.startsWith('%') || unit.startsWith('°') ? `${text}${unit}` : `${text} ${unit}`;
}

/** A column head with its unit. "Done %" and "Weight (g)" name it already. */
export function headWithUnit(label: string, unit: string): string {
  if (unit === '' || label.includes(`(${unit})`)) return label;
  const isSign = isMoney(unit[0]) || unit.startsWith('%') || unit.startsWith('°');
  return isSign && label.includes(unit) ? label : `${label} (${unit})`;
}
