import { EmptyState } from '@/components/arc/empty-state/empty-state';
import { Compass } from 'lucide-react';

import l from './landing.module.css';
import styles from './NotFound.module.css';

/**
 * C''. Arc empty-state, centered. Its title is a fixed h3, so the page carries a visually hidden h1 above it: the one
 * page where a heading level is skipped.
 */
export default function NotFound() {
  return (
    <div className={styles.root}>
      <h1 className={styles.hidden}>Page not found</h1>
      <EmptyState
        icon={<Compass size={24} strokeWidth={1.75} aria-hidden="true" />}
        title="This page does not exist"
        description="The link may be old. The quickstart is a good place to start again."
        action={
          <>
            <a className={l.link} href="/docs">
              Open the quickstart
            </a>
            <a className={l.link} href="/">
              Go to the home page
            </a>
          </>
        }
        label="Page not found"
      />
    </div>
  );
}
