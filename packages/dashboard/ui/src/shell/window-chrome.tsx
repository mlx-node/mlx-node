import type { ReactElement } from 'react';

import { hasInsetTrafficLights } from '../lib/platform';
import styles from './app-shell.module.css';

export interface WindowDragStripProps {
  /** Reserve the left inset for macOS traffic lights and drag region; defaults to the host platform. */
  insetTrafficLights?: boolean;
}

/**
 * The 40 px top strip of a full-window page with no shell (`/welcome`); on macOS it reserves 78 px for the traffic
 * lights and drags the window.
 */
export function WindowDragStrip({ insetTrafficLights = hasInsetTrafficLights() }: WindowDragStripProps): ReactElement {
  return (
    <div className={styles.dragStrip} data-inset-lights={insetTrafficLights ? '' : undefined} aria-hidden="true" />
  );
}
