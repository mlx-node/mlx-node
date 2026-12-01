import type { ReactNode } from 'react';

import styles from './TermList.module.css';

export interface Term {
  term: string;
  detail: ReactNode;
}

/** Terms and their meaning in one bordered group with hairlines: term beside detail when wide, stacked on phones. */
export function TermList({ items }: { items: Term[] }) {
  return (
    <div className={styles.root}>
      <dl className={styles.list}>
        {items.map((item) => (
          <div key={item.term} className={styles.item}>
            <dt className={styles.term}>{item.term}</dt>
            <dd className={styles.detail}>{item.detail}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
