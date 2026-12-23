import type { UiTone } from '@mlx-node/genui/types';
import { useContext, useId, type ReactElement, type ReactNode } from 'react';

import { InPanel } from '../panel/panel';
import styles from './cover-panel.module.css';

export interface CoverPanelProps {
  title: string;
  subtitle?: string;
  tone: UiTone;
  /** A row under the words. */
  children?: ReactNode;
}

/** The head of a page: a title on a soft tone, with a quiet grid of dots at its end. */
export function CoverPanel({ title, subtitle, tone, children }: CoverPanelProps): ReactElement {
  const titleId = useId();
  const inPanel = useContext(InPanel);
  return (
    <section className={styles.root} data-tone={tone} data-inset={inPanel ? '' : undefined} aria-labelledby={titleId}>
      <h2 id={titleId} className={styles.title}>
        {title}
      </h2>
      {subtitle === undefined ? null : <p className={styles.subtitle}>{subtitle}</p>}
      {children === undefined ? null : (
        <div className={styles.more}>
          <InPanel.Provider value={true}>{children}</InPanel.Provider>
        </div>
      )}
    </section>
  );
}
