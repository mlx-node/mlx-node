import type { ReactNode } from 'react';

import styles from './Stage.module.css';

export interface StageProps {
  /** Which play of the bento island (BentoPlay.tsx) runs here. */
  name: string;
  /** Plain data the play reads: times and texts worked out at build time from the recorded run. */
  config?: unknown;
  /** The stage and its frames take the panel's height (a pane, Fit's `fill`). */
  fill?: boolean;
  /** Earlier states of the picture, each drawn by the app's own component. Not shown until the island plays them. */
  frames?: Record<string, ReactNode>;
  /** The picture as the page shows it without script, and as every play ends. */
  children: ReactNode;
}

/**
 * A bento picture that can play. The server HTML shows `children`, the final state; the earlier `frames` are in the
 * HTML with `hidden`. The island lays them over the final frame one at a time, so the stage always has the final
 * frame's size and nothing around it moves.
 */
export function Stage({ name, config, fill = false, frames, children }: StageProps) {
  return (
    <div
      className={styles.stage}
      data-bento-play={name}
      data-fill={fill ? '' : undefined}
      data-config={config === undefined ? undefined : JSON.stringify(config)}
    >
      {Object.entries(frames ?? {}).map(([key, frame]) => (
        <div key={key} className={styles.frame} data-frame={key} hidden>
          {frame}
        </div>
      ))}
      <div className={styles.frame} data-frame="final">
        {children}
      </div>
    </div>
  );
}
