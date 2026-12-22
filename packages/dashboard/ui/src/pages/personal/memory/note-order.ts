import { useLayoutEffect, useMemo, useRef } from 'react';

interface Item {
  id: string;
}

/**
 * The rows in the order they were seen, so a note that was changed or pinned stays under the pointer. A new one stands
 * after the row that the host has before it.
 */
export function keepOrder<Row extends Item>(seen: readonly string[], rows: readonly Row[]): readonly Row[] {
  if (seen.length === 0) return rows;
  const place = new Map(seen.map((id, index) => [id, index]));
  const kept = rows.filter((row) => place.has(row.id)).sort((a, b) => place.get(a.id)! - place.get(b.id)!);
  rows.forEach((row, index) => {
    if (place.has(row.id)) return;
    const before = rows[index - 1];
    kept.splice(before === undefined ? 0 : kept.indexOf(before) + 1, 0, row);
  });
  return kept;
}

/** {@link keepOrder} while the component is there; a new `key` (another search) starts from the host's order. */
export function useKeptOrder<Row extends Item>(
  key: string,
  /** `left`: rows that only stay where they were seen. */
  { rows, left }: { rows: readonly Row[]; left: readonly Row[] },
): readonly Row[] {
  const seen = useRef<{ key: string; ids: readonly string[] }>({ key, ids: [] });
  const shown = useMemo(() => {
    const ids = seen.current.key === key ? seen.current.ids : [];
    const there = new Set(rows.map((row) => row.id));
    return keepOrder(ids, [...rows, ...left.filter((row) => !there.has(row.id) && ids.includes(row.id))]);
  }, [key, rows, left]);
  useLayoutEffect(() => {
    seen.current = { key, ids: shown.map((row) => row.id) };
  }, [key, shown]);
  return shown;
}
