import type { ReactNode } from 'react';

import styles from './Desk.module.css';

/** The site's own picture of a mail draft: some app in which a person writes. Legato is not in it. */
export function Draft({ children, below }: { children: ReactNode; below?: ReactNode }) {
  return (
    <div className={styles.window}>
      <div className={styles.top} aria-hidden="true">
        <span />
        <span />
        <span />
        <b>New message</b>
      </div>
      <dl className={styles.fields}>
        <div>
          <dt>To</dt>
          <dd>Sam</dd>
        </div>
        <div>
          <dt>Subject</dt>
          <dd>The store on Harbor Street</dd>
        </div>
      </dl>
      <div className={styles.body}>
        <p className={styles.text}>{children}</p>
        <div className={styles.below}>{below}</div>
        <blockquote className={styles.quote}>
          <p>Sam wrote yesterday:</p>
          <p>The blankets are in the store on Harbor Street. Did you go there already?</p>
        </blockquote>
      </div>
    </div>
  );
}

/** The words the person selected. */
export function Selected({ children }: { children: ReactNode }) {
  return <span className={styles.selected}>{children}</span>;
}

/** The app window with the panel over its corner; on a narrow page the panel is under it. */
export function Desk({ window, panel }: { window: ReactNode; panel: ReactNode }) {
  return (
    <div className={styles.desk}>
      <div className={styles.scene}>
        {window}
        <div className={styles.over}>{panel}</div>
      </div>
    </div>
  );
}
