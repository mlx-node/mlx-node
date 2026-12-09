import { Globe } from 'lucide-react';
import type { ReactElement } from 'react';

import { cn } from '../../../lib/cn';
import styles from './site-mark.module.css';

interface SiteMarkBase {
  /** px. Default 16. 28 is the row tile of a list with two lines per row. */
  size?: 16 | 20 | 28;
  className?: string;
}

/** `host`: the tile shows the host's first letter. `letter`: the tile shows this letter as given (an item's title). */
export type SiteMarkProps = SiteMarkBase & ({ host: string; letter?: never } | { letter: string; host?: never });

function isLetter(ch: string): boolean {
  return ch.toLowerCase() !== ch.toUpperCase();
}

/** A local letter tile for a site: never a fetched favicon. A host that starts with a digit or a symbol gets a globe. */
export function SiteMark({ host, letter, size = 16, className }: SiteMarkProps): ReactElement {
  const first = host === undefined ? '' : host.charAt(0);
  return (
    <span className={cn(styles.root, className)} data-size={size} aria-hidden="true">
      {letter !== undefined ? (
        letter
      ) : first !== '' && isLetter(first) ? (
        first.toUpperCase()
      ) : (
        <Globe className={styles.globe} strokeWidth={1.75} />
      )}
    </span>
  );
}
