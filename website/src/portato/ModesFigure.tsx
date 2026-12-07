import type { ReactNode } from 'react';

import { Fit } from './Fit';
import { PANE_MAX, PANE_MIN, WINDOW_WIDTH } from './MockFigure';
import mf from './MockFigure.module.css';
import {
  CAPTION_ATTRIBUTE,
  FIGURE_MODES,
  MODES_ATTRIBUTE,
  OFF_ATTRIBUTE,
  VIEW_ATTRIBUTE,
  type FigureMode,
} from './modes';
import styles from './ModesFigure.module.css';

export interface ModeView {
  /** What a screen reader gets for this window: one image with this sentence. No numbers. */
  label: string;
  caption: ReactNode;
  /** The whole window, shown when the figure is 840 px wide or more. */
  wide: ReactNode;
  /** The pane (thread and message box), shown below that. */
  narrow: ReactNode;
  /** The pane's smallest good width in CSS px. Defaults to PANE_MIN. */
  paneMin?: number;
}

/**
 * MockFigure with two windows, Chat and Work, in one place: the shown one on top, the other hidden but still in the
 * layout, so the figure has the height of the taller one and never moves the page when they switch. The server HTML
 * shows Chat; `control` (the island that switches them) is drawn over the window's own switch. Each pane takes the
 * cell's whole height, its message box at the bottom, as in the window.
 */
export function ModesFigure({
  views,
  control,
  max,
}: {
  views: Record<FigureMode, ModeView>;
  control: ReactNode;
  max: number;
}) {
  return (
    <figure className={mf.figure} style={{ maxWidth: max }} {...{ [MODES_ATTRIBUTE]: '' }}>
      <div className={styles.stage}>
        {control}
        <div className={styles.views}>
          {FIGURE_MODES.map((mode) => (
            <div
              key={mode}
              className={styles.view}
              role="img"
              aria-label={views[mode].label}
              {...{ [VIEW_ATTRIBUTE]: mode, [OFF_ATTRIBUTE]: mode === 'chat' ? undefined : '' }}
            >
              <div className={mf.wide}>
                <div className={mf.frame}>
                  <Fit min={WINDOW_WIDTH} max={WINDOW_WIDTH}>
                    {views[mode].wide}
                  </Fit>
                </div>
              </div>
              <div className={styles.narrow}>
                <div className={`${mf.frame} ${styles.paneFrame}`}>
                  <Fit min={views[mode].paneMin ?? PANE_MIN} max={PANE_MAX} fill>
                    {views[mode].narrow}
                  </Fit>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
      <figcaption className={`${mf.caption} ${styles.captions}`}>
        {FIGURE_MODES.map((mode) => (
          <span
            key={mode}
            className={styles.caption}
            {...{ [CAPTION_ATTRIBUTE]: mode, [OFF_ATTRIBUTE]: mode === 'chat' ? undefined : '' }}
          >
            {views[mode].caption}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}
