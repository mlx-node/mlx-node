import { useLayoutEffect, useRef, type ReactElement, type ReactNode } from 'react';

import styles from './chart.module.css';

export interface FloatTipProps {
  /** The place of a tip of this size in the box it stands in, in px from its top left corner. */
  place: (width: number, height: number) => { left: number; top: number };
  children: ReactNode;
}

/** Holds a `ChartTooltip` at a mark. It jumps from mark to mark and fades in only when it opens. */
export function FloatTip({ place, children }: FloatTipProps): ReactElement {
  const ref = useRef<HTMLDivElement | null>(null);
  useLayoutEffect(() => {
    const tip = ref.current;
    if (tip === null) return;
    const { left, top } = place(tip.offsetWidth, tip.offsetHeight);
    tip.style.transform = `translate(${String(Math.round(left))}px, ${String(Math.round(top))}px)`;
  });
  return (
    <div ref={ref} className={styles.floatTip} aria-hidden="true">
      {children}
    </div>
  );
}

/** `at` moved so that a box of `size` stays from 0 to `room`. */
export function inside(at: number, size: number, room: number): number {
  return Math.max(0, Math.min(at, room - size));
}
