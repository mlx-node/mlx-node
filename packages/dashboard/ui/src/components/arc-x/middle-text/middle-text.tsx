import type { ReactElement } from 'react';

import { cn } from '../../../lib/cn';
import styles from './middle-text.module.css';

/** Characters kept whole at the end of a cut name. */
export const MIDDLE_TAIL = 8;
/** A name this short is never cut in the middle. */
export const MIDDLE_MIN = 12;

/**
 * `text` in one line: whole when it fits, else cut in the middle by the width it gets; the last characters stay. The
 * head and tail are hidden from screen readers, which read the name whole: two flex items are read with a space between.
 */
export function MiddleText({
  text,
  className,
  title = text,
}: {
  text: string;
  className?: string;
  /** Hover text. Default `text`. */
  title?: string;
}): ReactElement {
  if (text.length <= MIDDLE_MIN) {
    return (
      <span className={cn(styles.single, className)} title={title}>
        {text}
      </span>
    );
  }
  // A space at the end of the head is not drawn, so the tail draws it.
  const cut = text.length - MIDDLE_TAIL;
  const space = text[cut - 1] === ' ';
  return (
    <span className={cn(styles.root, className)} title={title}>
      <span className={styles.head} aria-hidden="true">
        {text.slice(0, space ? cut - 1 : cut)}
      </span>
      <span className={styles.tail} aria-hidden="true">
        {space ? '\u00a0' : ''}
        {text.slice(cut)}
      </span>
      <span className={styles.spoken}>{text}</span>
    </span>
  );
}
