import type { ReactNode } from 'react';

import styles from './JoinedCells.module.css';

export interface JoinedCell {
  title: string;
  text: ReactNode;
  /** An anchor other pages link to, such as `work`. */
  id?: string;
}

/**
 * Two or four text cells joined into one bordered group: two columns wide, one column on phones. With `row`, four
 * cells make one row from 1024 px.
 */
export function JoinedCells({ cells, row = false }: { cells: JoinedCell[]; row?: boolean }) {
  return (
    <div className={styles.root}>
      <div className={styles.group} data-row={row ? '' : undefined}>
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
