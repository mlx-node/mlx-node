import { createContext, useId, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import styles from './panel.module.css';

export interface PanelProps {
  /** h2/h3 14 px/500; omitted -> bare surface. */
  title?: string;
  /** Inline after the title, inside the heading: a live state word. */
  titleSuffix?: ReactNode;
  /** 13 px secondary text under the title. */
  description?: string;
  /** Right of the header. */
  actions?: ReactNode;
  /** The card inset | 0 (tables bring their own). Default 'default'. */
  padding?: 'default' | 'none';
  /** Default 2. */
  headingLevel?: 2 | 3;
  /** Accessible name when there is no title. */
  ariaLabel?: string;
  busy?: boolean;
  /** 'visible': a list that opens in it can stand over its edge. Default 'clip'. */
  overflow?: 'clip' | 'visible';
  /** The title wraps onto more lines instead of ending in an ellipsis. */
  wrap?: boolean;
  children: ReactNode;
  className?: string;
}

/** True inside a Panel: a component that would draw its own card draws none, so a card never holds a card. */
export const InPanel = createContext(false);

/** The card surface: border, surface radius, no shadow, clipped by default. Labelled by its title. */
export function Panel(props: PanelProps): ReactElement {
  const titleId = useId();
  const hasTitle = props.title !== undefined && props.title.length > 0;
  const Heading = props.headingLevel === 3 ? 'h3' : 'h2';
  const hasHeader = hasTitle || props.actions !== undefined;
  return (
    <section
      className={cn(styles.root, props.className)}
      data-padding={props.padding ?? 'default'}
      data-overflow={props.overflow === 'visible' ? 'visible' : undefined}
      aria-labelledby={hasTitle ? titleId : undefined}
      aria-label={hasTitle ? undefined : props.ariaLabel}
      aria-busy={props.busy === true ? true : undefined}
      data-wrap={props.wrap === true ? '' : undefined}
    >
      {hasHeader ? (
        <header className={styles.header}>
          <div className={styles.heading}>
            {hasTitle ? (
              <Heading id={titleId} className={styles.title}>
                {props.title}
                {props.titleSuffix}
              </Heading>
            ) : null}
            {props.description !== undefined ? <p className={styles.description}>{props.description}</p> : null}
          </div>
          {props.actions !== undefined ? <div className={styles.actions}>{props.actions}</div> : null}
        </header>
      ) : null}
      <InPanel.Provider value={true}>{props.children}</InPanel.Provider>
    </section>
  );
}
