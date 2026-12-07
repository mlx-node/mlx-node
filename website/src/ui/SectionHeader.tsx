import type { ReactNode } from 'react';

import l from '../sections/landing.module.css';
import styles from './SectionHeader.module.css';

export interface SectionHeaderProps {
  /** The h2's id; the section is labelled by it. */
  id: string;
  title: ReactNode;
  lead?: ReactNode;
  /** A picture with the title: above it, or beside it with `inline`. */
  mark?: ReactNode;
  inline?: boolean;
  /** Lines after the lead: a requirement, a link or an action. */
  children?: ReactNode;
}

/**
 * The header of a custom section on /: from 960 px the h2 takes tracks 1-6 of a 12-track grid and the lead (with its
 * link) tracks 7-12, both resting on the row's last line; below that they stack.
 */
export function SectionHeader({ id, title, lead, mark, inline = false, children }: SectionHeaderProps) {
  return (
    <header className={styles.header}>
      <div className={inline ? `${styles.title} ${styles.inline}` : styles.title}>
        {mark}
        <h2 id={id} className={l.heading}>
          {title}
        </h2>
      </div>
      {lead === undefined && children === undefined ? null : (
        <div className={styles.aside}>
          {lead === undefined ? null : <p className={l.lead}>{lead}</p>}
          {children}
        </div>
      )}
    </header>
  );
}
