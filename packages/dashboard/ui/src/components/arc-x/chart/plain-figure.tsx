import type { ReactElement, ReactNode, RefObject } from 'react';

import { ChartTable, type ChartTableSpec } from './chart-table';
import styles from './chart.module.css';

export interface PlainFigureProps {
  figureRef?: RefObject<HTMLElement | null>;
  label: string;
  legend?: ReactNode;
  /** The unit, or the scale, at the start of a line over the plot. An empty string draws no line. */
  unitLine: string;
  table: ChartTableSpec;
  children: ReactNode;
}

/** The figure of a chart with no axes: legend, unit line, the plot, the hidden data table. */
export function PlainFigure(props: PlainFigureProps): ReactElement {
  return (
    <figure ref={props.figureRef} className={styles.root} aria-label={props.label}>
      {props.legend}
      {props.unitLine !== '' ? (
        <span className={styles.unitLine} aria-hidden="true">
          {props.unitLine}
        </span>
      ) : null}
      {props.children}
      <ChartTable caption={props.label} table={props.table} />
    </figure>
  );
}
