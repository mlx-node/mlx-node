import type { ReactNode } from 'react';

import styles from './Approve.module.css';

/**
 * One device of the Work picture: the request that waits, then the run after the person allowed it. At rest it
 * shows the request. While the picture plays (data-portato-play, set by sections/portato/ModesSwitch), the phone's "Allow once"
 * is tapped and the finished run comes in over it.
 */
export function Approve({ waiting, done }: { waiting: ReactNode; done: ReactNode }) {
  return (
    <div className={styles.approve}>
      <div className={styles.before}>{waiting}</div>
      <div className={styles.after}>{done}</div>
    </div>
  );
}
