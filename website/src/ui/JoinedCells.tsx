import type { ReactNode } from 'react';

import styles from './JoinedCells.module.css';

export interface JoinedCell {
  title: string;
  text: ReactNode;
  /** An anchor other pages link to, such as `work`. */
  id?: string;
}

/** Two or four text cells joined into one bordered group: two columns wide, one column on phones. */
export function JoinedCells({ cells }: { cells: JoinedCell[] }) {
  return (
    <div className={styles.root}>
      <div className={styles.group}>
        {cells.map((cell) => (
          <div key={cell.title} id={cell.id} className={styles.cell}>
            <h3 className={styles.title}>{cell.title}</h3>
            <p className={styles.text}>{cell.text}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
