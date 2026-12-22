/**
 * Where a key moves the picked mark of a plot with one tab stop: arrows step, Home and End go to the ends, Escape lets go
 * (null). Undefined for any other key. The first arrow picks the first mark. `around` goes from the last mark to the first.
 */
export function stepKey(key: string, active: number | null, count: number, around = false): number | null | undefined {
  if (key === 'Escape') return active === null ? undefined : null;
  if (count === 0) return undefined;
  if (key === 'Home') return 0;
  if (key === 'End') return count - 1;
  const by = key === 'ArrowRight' || key === 'ArrowDown' ? 1 : key === 'ArrowLeft' || key === 'ArrowUp' ? -1 : 0;
  if (by === 0) return undefined;
  if (active === null) return 0;
  const next = active + by;
  return around ? (next + count) % count : Math.min(count - 1, Math.max(0, next));
}
