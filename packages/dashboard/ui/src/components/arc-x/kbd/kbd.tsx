// Adapted from the Arc item shortcut-recorder (uiarc.dev, MIT); see components/arc/PROVENANCE.md.
import type { ReactElement } from 'react';

import styles from './kbd.module.css';

export interface KbdProps {
  /** One key, as the keyboard prints it: ⌘, Ctrl, a comma. */
  children: string;
}

/** A keycap in running text. */
export function Kbd({ children }: KbdProps): ReactElement {
  return <kbd className={styles.root}>{children}</kbd>;
}

export interface KbdKeysProps {
  keys: readonly string[];
  /** What the keys are, read in place of the caps. */
  label: string;
}

/** Keys pressed together, as caps side by side. */
export function KbdKeys({ keys, label }: KbdKeysProps): ReactElement {
  return (
    <span className={styles.keys} role="img" aria-label={label}>
      {keys.map((key, index) => (
        <Kbd key={`${index}:${key}`}>{key}</Kbd>
      ))}
    </span>
  );
}
