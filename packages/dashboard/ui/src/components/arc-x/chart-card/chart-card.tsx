import { useId, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import { Button } from '../../arc/button/button';
import { ChartHeldContext } from '../chart/chart-frame';
import { Placeholder } from '../placeholder/placeholder';
import styles from './chart-card.module.css';

/** 'held': the last answer while a new question loads. */
export type ChartState = 'ready' | 'held' | 'loading' | 'empty' | 'error';

export interface ChartCardProps {
  /** An empty string draws no header: `label` names the chart. */
  title: string;
  /** The accessible name of a chart that draws no title. */
  label?: string;
  /**
   * States aggregation + unit: "Median per hour · tok/s". Required: a chart without a stated unit is not allowed. An
   * empty string draws no line, for a chart whose data has no unit.
   */
  subtitle: string;
  /** Segmented metric switch, menu. */
  actions?: ReactNode;
  state: ChartState;
  /** Plot box height in px, same in every state. Default 200. 'own': the chart keeps its own height from the first draw. */
  height?: number | 'own';
  empty?: { title: string; hint?: string; action?: ReactNode };
  error?: { message: string; retry?: () => void };
  /** Scope and sample note under the plot: "412 turns · this cache only". */
  footnote?: ReactNode;
  /** The chart; rendered only when state is 'ready' or 'held'. */
  children: ReactNode;
  /** No surface of its own: the chart sits in a card that holds other parts. */
  flat?: boolean;
  /** The title wraps onto more lines instead of ending in an ellipsis. */
  wrap?: boolean;
  className?: string;
}

/** Room the chart frame takes around its plot box: the unit row above, the x labels below. */
export const CHART_CHROME_PX = 44;

/** The card around one chart: a fixed-height body, so switching state never moves the page. */
export function ChartCard(props: ChartCardProps): ReactElement {
  const titleId = useId();
  const own = props.height === 'own';
  const box = props.height === 'own' ? 0 : (props.height ?? 200) + CHART_CHROME_PX;
  const held = props.state === 'held';
  const busy = props.state === 'loading' || held;

  let body: ReactNode;
  if (props.state === 'empty') {
    body = (
      <div className={styles.message} style={{ height: box }}>
        <span className={styles.messageTitle}>{props.empty?.title ?? 'No data'}</span>
        {props.empty?.hint !== undefined ? <span className={styles.messageHint}>{props.empty.hint}</span> : null}
        {props.empty?.action ?? null}
      </div>
    );
  } else if (props.state === 'error') {
    body = (
      <div className={styles.message} style={{ height: box }} role="alert">
        <span className={styles.messageTitle}>{props.error?.message ?? 'Could not load this chart'}</span>
        {props.error?.retry !== undefined ? (
          <Button variant="secondary" size="sm" onClick={props.error.retry}>
            Try again
          </Button>
        ) : null}
      </div>
    );
  } else {
    body = (
      <Placeholder loading={props.state === 'loading'} height={box} radius="control">
        <ChartHeldContext.Provider value={held}>
          <div className={styles.chart}>{props.children}</div>
        </ChartHeldContext.Provider>
      </Placeholder>
    );
  }

  return (
    <section
      className={cn(styles.root, props.className)}
      aria-labelledby={props.title === '' ? undefined : titleId}
      aria-label={props.title === '' ? props.label : undefined}
      aria-busy={busy ? true : undefined}
      data-state={props.state}
      data-held={held ? '' : undefined}
      data-flat={props.flat === true ? '' : undefined}
      data-own={own ? '' : undefined}
      data-wrap={props.wrap === true ? '' : undefined}
    >
      {props.title !== '' ? (
        <header className={styles.header}>
          <div className={styles.heading}>
            <h3 id={titleId} className={styles.title}>
              {props.title}
            </h3>
            {props.subtitle !== '' ? <p className={styles.subtitle}>{props.subtitle}</p> : null}
          </div>
          {props.actions !== undefined ? <div className={styles.actions}>{props.actions}</div> : null}
        </header>
      ) : null}
      <div className={styles.body} style={own ? undefined : { minHeight: box }}>
        {body}
      </div>
      {props.footnote !== undefined && props.footnote !== null ? (
        <div className={styles.footnote}>{props.footnote}</div>
      ) : null}
    </section>
  );
}
