import type { HeroAction } from '@/components/arc/blocks/hero-section/hero-content';
import { STORE } from '@/data/links';

import styles from './StoreAction.module.css';

/** Four panes in the colors of the iPhone link. On hover of their link they move apart, one after the other. */
function StoreMark() {
  return (
    <svg className={styles.mark} viewBox="0 0 16 16" width={16} height={16} aria-hidden="true">
      <rect x="1" y="1" width="6.5" height="6.5" rx="1.25" />
      <rect x="8.5" y="1" width="6.5" height="6.5" rx="1.25" />
      <rect x="8.5" y="8.5" width="6.5" height="6.5" rx="1.25" />
      <rect x="1" y="8.5" width="6.5" height="6.5" rx="1.25" />
    </svg>
  );
}

/**
 * The Store button. For a visitor on Windows it is the main one and comes first: the head script in void.config.ts sets
 * `data-os`, and `direct` is the class of the action beside it that gives way.
 */
export const storeAction = {
  label: 'Get it from Microsoft Store',
  href: STORE,
  external: true,
  className: styles.store,
  icon: <StoreMark />,
} satisfies HeroAction;

export const direct = styles.direct;
