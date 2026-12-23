/** The temperatures of one day; null: not given. */
export interface DayRange {
  low: number | null;
  high: number | null;
}

/** The two ends of a bar, as shares of the scale all days have in common. */
export interface DaySpan {
  from: number;
  to: number;
}

/**
 * Where the bar of each day stands. One value gives a point. No bar for a day with no value, and none at all when every
 * value is the same: there is no scale then.
 */
export function daySpans(days: readonly DayRange[]): (DaySpan | null)[] {
  const values = days.flatMap(({ low, high }) => [low, high]).filter((value) => value !== null);
  const least = Math.min(...values);
  const size = Math.max(...values) - least;
  return days.map(({ low, high }) => {
    const one = low ?? high;
    if (one === null || size <= 0) return null;
    const ends = [(one - least) / size, ((high ?? one) - least) / size];
    return { from: Math.min(...ends), to: Math.max(...ends) };
  });
}
