import type { ReactElement, ReactNode } from 'react';

import styles from './route-line.module.css';

export interface RouteEnd {
  /** A 14 px mark before the name. */
  icon: ReactNode;
  label: string;
}

export interface RouteLineProps {
  from: RouteEnd;
  to: RouteEnd;
}

/**
 * Two places and the one line between them. When it mounts the line draws from `from` to `to`, then a mark goes there
 * and comes back. A picture only, hidden from assistive tech: the text beside it must say the same.
 */
export function RouteLine({ from, to }: RouteLineProps): ReactElement {
  return (
    <div className={styles.root} aria-hidden="true">
      <span className={styles.end}>
        {from.icon}
        <span>{from.label}</span>
      </span>
      <span className={styles.line}>
        <span className={styles.port} />
        <span className={styles.wire} />
        <span className={styles.port} data-far="" />
        <span className={styles.mark} />
      </span>
      <span className={styles.end}>
        {to.icon}
        <span>{to.label}</span>
      </span>
    </div>
  );
}
