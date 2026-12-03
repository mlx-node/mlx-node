import type { CSSProperties, ReactNode } from 'react';

import styles from './Fit.module.css';

/**
 * Container widths of the stepped scale (Fit.module.css has one rule per step). Between two steps the box is drawn at
 * the lower one, so it never grows past its container. 288, 324 and 358 are the phone widths of the checks.
 */
export const FIT_STEPS = [
  120, 140, 160, 180, 200, 240, 260, 279, 288, 300, 311, 324, 340, 358, 380, 400, 420, 440, 460, 480, 500, 520, 560,
  600, 640, 680, 720, 760, 800, 840, 880, 920, 960, 1000, 1040, 1080, 1120,
] as const;

/** The scale under the smallest step. */
const FLOOR = 100;

function scale(width: number, min: number): string {
  return String(Math.floor((width / min) * 10_000) / 10_000);
}

export interface FitProps {
  /** The smallest good width in CSS px, padding included: fluid from here up, scaled down below it. */
  min: number;
  /** The widest the component gets. Without it, it takes the container's width. */
  max?: number;
  /** The box takes its container's height too (a pane whose message box sits at the bottom of a taller cell). */
  fill?: boolean;
  children: ReactNode;
}

/**
 * A component at its own size where it fits, scaled down as a whole where it does not, never cut and never in a
 * sideways scroller. One CSS rule does it (`zoom` from a container query unit); the stepped rules are for a browser
 * without that rule. `zoom` shrinks the layout box too, so the page keeps the right height.
 */
export function Fit({ min, max, fill = false, children }: FitProps) {
  const vars: Record<string, string> = { '--fit-min': `${min}px`, '--fit-s0': scale(FLOOR, min) };
  if (max !== undefined) vars['--fit-max'] = `${max}px`;
  for (const step of FIT_STEPS) if (step < min) vars[`--fit-s${step}`] = scale(step, min);
  return (
    <div className={styles.fit} data-fill={fill ? '' : undefined}>
      <div className={styles.scale} style={vars as CSSProperties}>
        <div className={styles.box}>{children}</div>
      </div>
    </div>
  );
}
