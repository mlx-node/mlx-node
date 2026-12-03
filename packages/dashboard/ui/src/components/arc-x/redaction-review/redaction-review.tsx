import { Lock } from 'lucide-react';
import { useId, type ReactElement } from 'react';

import styles from './redaction-review.module.css';

/** The colour family of a kind: app secrets, keys, people, places, code. */
export type ReviewTone = 'danger' | 'amber' | 'violet' | 'sky' | 'teal';

export interface ReviewRow {
  id: string;
  /** `Message 3`, `Command 2`, a file. */
  where: string;
  /** The text around it with the value between U+0001 and U+0002 (already masked). */
  preview: string;
  /** Places it is in; shown when more than one. */
  count?: number;
  /** Always redacted: no choice. */
  locked: boolean;
  redacted: boolean;
}

export interface ReviewGroup {
  kind: string;
  label: string;
  tone: ReviewTone;
  rows: readonly ReviewRow[];
}

export interface RedactionReviewLabels {
  list: string;
  redacted: string;
  keep: string;
  locked: string;
  keepAll: string;
  redactAll: string;
  /** `{n} places`. */
  count: (n: number) => string;
  /** `{n} redacted` of a kind, for its summary cell. */
  summary: (redacted: number, total: number) => string;
}

export interface RedactionReviewProps {
  groups: readonly ReviewGroup[];
  labels: RedactionReviewLabels;
  onChange: (id: string, redacted: boolean) => void;
  /** Every unlocked row of a kind at once. */
  onGroup: (kind: string, redacted: boolean) => void;
}

function Preview({ text }: { text: string }): ReactElement {
  const open = text.indexOf('\u0001');
  const close = text.indexOf('\u0002', open + 1);
  if (open === -1 || close === -1) return <span className={styles.preview}>{text}</span>;
  return (
    <span className={styles.preview}>
      {text.slice(0, open)}
      <mark className={styles.mark}>{text.slice(open + 1, close)}</mark>
      {text.slice(close + 1)}
    </span>
  );
}

function Choice(props: {
  row: ReviewRow;
  labels: RedactionReviewLabels;
  onChange: (id: string, redacted: boolean) => void;
  name: string;
}): ReactElement {
  const { row, labels } = props;
  if (row.locked) {
    return (
      <span className={styles.locked}>
        <Lock size={12} strokeWidth={1.75} aria-hidden="true" />
        {labels.locked}
      </span>
    );
  }
  return (
    <span className={styles.choice} role="radiogroup" aria-label={props.name} data-redacted={row.redacted || undefined}>
      <span className={styles.thumb} aria-hidden="true" />
      <button
        type="button"
        role="radio"
        aria-checked={row.redacted}
        className={styles.option}
        onClick={() => props.onChange(row.id, true)}
      >
        {labels.redacted}
      </button>
      <button
        type="button"
        role="radio"
        aria-checked={!row.redacted}
        className={styles.option}
        onClick={() => props.onChange(row.id, false)}
      >
        {labels.keep}
      </button>
    </span>
  );
}

/**
 * The findings of a scan before text leaves the computer: one summary cell per kind, then each kind's rows with where
 * it was found, the text around it with the value masked, and a Redacted or Keep choice (or no choice for a value that
 * always goes). Adapted from Arc Pro `pii-redaction`.
 */
export function RedactionReview(props: RedactionReviewProps): ReactElement {
  const { groups, labels } = props;
  const id = useId();
  return (
    <div className={styles.root}>
      <ul className={styles.kinds} aria-label={labels.list}>
        {groups.map((group) => {
          const redacted = group.rows.filter((r) => r.redacted || r.locked).length;
          return (
            <li key={group.kind} className={styles.kind} data-tone={group.tone}>
              <span className={styles.kindLabel}>{group.label}</span>
              <span className={styles.kindDetail}>{labels.summary(redacted, group.rows.length)}</span>
            </li>
          );
        })}
      </ul>
      <div className={styles.list} role="group" aria-label={labels.list}>
        {groups.map((group) => {
          const open = group.rows.filter((r) => !r.locked);
          const allRedacted = open.every((r) => r.redacted);
          return (
            <section
              key={group.kind}
              className={styles.group}
              data-tone={group.tone}
              aria-labelledby={`${id}-${group.kind}`}
            >
              <div className={styles.groupHead}>
                <span id={`${id}-${group.kind}`} className={styles.token}>
                  {group.label}
                </span>
                <span className={styles.groupCount}>{group.rows.length}</span>
                {open.length > 1 ? (
                  <button type="button" className={styles.bulk} onClick={() => props.onGroup(group.kind, !allRedacted)}>
                    {allRedacted ? labels.keepAll : labels.redactAll}
                  </button>
                ) : null}
              </div>
              <ul className={styles.rows}>
                {group.rows.map((row) => (
                  <li key={row.id} className={styles.row} data-kept={!row.redacted && !row.locked ? '' : undefined}>
                    <span className={styles.where}>
                      {row.where}
                      {row.count !== undefined && row.count > 1 ? (
                        <span className={styles.places}>{labels.count(row.count)}</span>
                      ) : null}
                    </span>
                    <Preview text={row.preview} />
                    <Choice row={row} labels={labels} onChange={props.onChange} name={`${group.label}, ${row.where}`} />
                  </li>
                ))}
              </ul>
            </section>
          );
        })}
      </div>
    </div>
  );
}
