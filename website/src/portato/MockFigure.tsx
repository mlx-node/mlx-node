import type { ReactNode } from 'react';

import { Fit } from './Fit';
import styles from './MockFigure.module.css';

/** The window's design width: at 1120 the app's parts leave the thread room for the widest code block. */
export const WINDOW_WIDTH = 1120;
/**
 * The landing pane's design width: the widest code row of the TypeScript reply (61 characters of 12 px Geist Mono,
 * 439.2 px) and its paddings make 519.2; Firefox wraps that row at 520, so 8 px are spare. A pane without that row
 * passes its own `paneMin`.
 */
export const PANE_MIN = 528;
export const PANE_MAX = 720;

export interface MockFigureProps {
  /** What a screen reader gets: one image with this sentence. No numbers. */
  label: string;
  /** Text under the picture; a name that must not break can sit in a nowrap span. */
  caption: ReactNode;
  /** The figure's widest width in CSS px. */
  max: number;
  /** The whole window, shown when the figure is 840 px wide or more. */
  wide: ReactNode;
  /** The pane (thread and message box), shown below that. */
  narrow: ReactNode;
  /** The pane's smallest good width in CSS px (its widest row holds on one line). Defaults to PANE_MIN. */
  paneMin?: number;
}

/**
 * A picture of Portato drawn with its own components: the whole window on a wide page, the chat pane on a narrow one,
 * each whole and scaled to fit (never cut). The hidden variant is `display: none`, out of layout and of the
 * accessibility tree. The label sits on a parent of the mock, which is inert (an inert element leaves the tree).
 */
export function MockFigure({ label, caption, max, wide, narrow, paneMin = PANE_MIN }: MockFigureProps) {
  return (
    <figure className={styles.figure} style={{ maxWidth: max }}>
      <div role="img" aria-label={label}>
        <div className={styles.wide}>
          <div className={styles.frame}>
            <Fit min={WINDOW_WIDTH} max={WINDOW_WIDTH}>
              {wide}
            </Fit>
          </div>
        </div>
        <div className={styles.narrow}>
          <div className={styles.frame}>
            <Fit min={paneMin} max={PANE_MAX}>
              {narrow}
            </Fit>
          </div>
        </div>
      </div>
      <figcaption className={styles.caption}>{caption}</figcaption>
    </figure>
  );
}
