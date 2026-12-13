import { Check, X } from 'lucide-react';
import type { ReactElement } from 'react';

import { NumberValue } from '../../components/arc-x/number-value/number-value';
import { type BarSegment, SplitBar } from '../../components/arc-x/split-bar/split-bar';
import { formatDurationParts, formatPercent, NO_VALUE } from '../../lib/format';
import type { SystemOneMode } from '../../lib/system-one';
import styles from './batch-view.module.css';

export type CaseState = 'match' | 'differs' | 'error' | 'done' | 'running' | 'idle';

export interface CaseCell {
  id: string;
  number: number;
  state: CaseState;
}

export interface RoutingCounts {
  auto: number;
  review: number;
  missing: number;
  autoYes: number;
  autoNo: number;
}

export interface BatchSummaryProps {
  mode: SystemOneMode;
  matched: number;
  evaluated: number;
  routing: RoutingCounts;
  totalMs: number | null;
  meanMs: number | null;
  doneCount: number;
}

function durationText(ms: number | null): { value: string | null; unit: string | undefined } {
  if (ms === null) return { value: null, unit: undefined };
  const parts = formatDurationParts(ms);
  return { value: parts.value, unit: parts.unit };
}

/** Agreement with the expected values, where the answers route, and what the batch took. */
export function BatchSummary(props: BatchSummaryProps): ReactElement {
  const agreement = props.evaluated > 0 ? props.matched / props.evaluated : null;
  const total = durationText(props.totalMs);
  const mean = props.meanMs === null ? null : formatDurationParts(props.meanMs);
  const decideSegments: BarSegment[] = [
    { key: 'yes', label: 'Auto-Yes', value: props.routing.autoYes, color: 'var(--success)' },
    { key: 'route', label: 'Auto-route', value: props.routing.auto, color: 'var(--success)', pattern: 'hatch' },
    { key: 'review', label: 'Review', value: props.routing.review, color: 'var(--warning)' },
    { key: 'no', label: 'Auto-No', value: props.routing.autoNo, color: 'var(--danger)' },
  ];
  const extractSegments: BarSegment[] = [
    { key: 'auto', label: 'Auto', value: props.routing.auto, color: 'var(--success)' },
    { key: 'review', label: 'Review', value: props.routing.review, color: 'var(--warning)' },
    { key: 'missing', label: 'Missing', value: props.routing.missing, color: 'var(--text-muted)' },
  ];
  const segments =
    props.mode === 'decide'
      ? decideSegments.filter((segment) => segment.key !== 'route' || segment.value > 0)
      : extractSegments;
  const routed = segments.reduce((sum, segment) => sum + segment.value, 0);

  return (
    <section className={styles.summary} aria-label="Batch summary">
      <div className={styles.summaryCell}>
        <span className={styles.summaryLabel}>Agreement</span>
        <span className={styles.summaryValue}>
          <NumberValue text={agreement === null ? NO_VALUE : formatPercent(agreement)} />
        </span>
        <span className={styles.summaryHint}>
          {props.evaluated > 0
            ? `${String(props.matched)} of ${String(props.evaluated)} match expected`
            : 'Add expected values to score agreement'}
        </span>
      </div>
      <div className={styles.summaryCell}>
        <span className={styles.summaryLabel}>Routing</span>
        {routed > 0 ? (
          <SplitBar label="Answers by route" segments={segments} size="thin" />
        ) : (
          <>
            <span className={styles.summaryValue}>{NO_VALUE}</span>
            <span className={styles.summaryHint}>No answers yet</span>
          </>
        )}
      </div>
      <div className={styles.summaryCell}>
        <span className={styles.summaryLabel}>Time</span>
        <span className={styles.summaryValue}>
          <NumberValue text={total.value ?? NO_VALUE} unit={total.unit} />
          {total.value !== null && total.unit !== undefined ? (
            <span className={styles.summaryUnit}>{total.unit}</span>
          ) : null}
        </span>
        <span className={styles.summaryHint}>
          {mean === null ? 'No case done yet' : `${mean.value} ${mean.unit} mean over ${String(props.doneCount)}`}
        </span>
      </div>
    </section>
  );
}

const STATE_WORDS: Record<CaseState, string> = {
  match: 'matches expected',
  differs: 'differs from expected',
  error: 'failed',
  done: 'done',
  running: 'running',
  idle: 'not run',
};

/** One cell per case, in batch order: its state at a glance, and a way to jump to its row. */
export function CaseStrip({
  cases,
  focusedId,
  onSelect,
}: {
  cases: readonly CaseCell[];
  focusedId: string | null;
  onSelect: (id: string) => void;
}): ReactElement {
  return (
    <div className={styles.caseStrip} role="group" aria-label="Cases">
      {cases.map((cell) => (
        <button
          key={cell.id}
          type="button"
          className={styles.caseCellButton}
          data-state={cell.state}
          data-focused={focusedId === cell.id ? '' : undefined}
          aria-label={`Case ${String(cell.number)}, ${STATE_WORDS[cell.state]}`}
          title={`Case ${String(cell.number)}, ${STATE_WORDS[cell.state]}`}
          onClick={() => onSelect(cell.id)}
        >
          <span key={cell.state} className={styles.caseGlyph} aria-hidden="true">
            {cell.state === 'match' ? (
              <Check size={10} strokeWidth={2.5} />
            ) : cell.state === 'differs' ? (
              <X size={10} strokeWidth={2.5} />
            ) : cell.state === 'error' ? (
              '!'
            ) : null}
          </span>
        </button>
      ))}
    </div>
  );
}
