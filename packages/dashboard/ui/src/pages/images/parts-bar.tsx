import type { ReactElement } from 'react';

import styles from './parts-bar.module.css';

/** The progress of one picture model: its name, how much is here, and the bar. */
export function PartsBar({
  title,
  note,
  value,
  total,
}: {
  title: string;
  note: string;
  value: number;
  total: number;
}): ReactElement {
  const share = total <= 0 ? 0 : Math.min(1, value / total);
  return (
    <div className={styles.root}>
      <div className={styles.line}>
        <span className={styles.title}>{title}</span>
        <span className={styles.note}>{note}</span>
      </div>
      <div
        className={styles.track}
        role="progressbar"
        aria-label={title}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.floor(share * 100)}
        aria-valuetext={note}
      >
        <span className={styles.fill} style={{ scale: `${share} 1` }} />
      </div>
    </div>
  );
}
