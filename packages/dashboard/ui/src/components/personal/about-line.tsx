import type { ReactElement, ReactNode } from 'react';

import { fill } from '../../lib/chat-strings';
import styles from './about-line.module.css';
import { THREAD } from './thread-strings';

/** "To: Which size?" above a message of the user, right over its bubble. */
export function AboutLine({ text, children }: { text: string; children: ReactNode }): ReactElement {
  const words = fill(THREAD.about, { what: text });
  return (
    <div className={styles.root}>
      <p className={styles.line} title={text}>
        {words}
      </p>
      {children}
    </div>
  );
}
