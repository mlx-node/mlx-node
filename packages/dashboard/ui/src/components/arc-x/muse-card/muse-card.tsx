import { Check } from 'lucide-react';
import type { CSSProperties, ReactElement, ReactNode } from 'react';

import { MetaDots } from './meta-dots';
import styles from './muse-card.module.css';

export interface MuseCardFigure {
  value: string;
  label: string;
  /** The figure stands in the way of the download. */
  warning?: boolean;
}

export interface MuseCardScore {
  model: string;
  name: string;
  /** Percent. */
  score: number;
}

export interface MuseCardProps {
  /** Of the radio group the card is part of. */
  name: string;
  value: string;
  checked: boolean;
  disabled?: boolean;
  onChange(value: string): void;
  title: string;
  description: string;
  descriptionId: string;
  badge: ReactNode;
  /** How much of the mark is lit, 0-1. */
  fill: number;
  figures: readonly MuseCardFigure[];
  scores: readonly MuseCardScore[];
  scoresNote: string;
  /** The model the page has selected: its row stands out beside the card's own. */
  selected?: string;
}

/** The wide card of Muse Glimmer 1.5: a radio with Meta's mark in dots, three figures and its coding score. */
export function MuseCard(props: MuseCardProps): ReactElement {
  const disabled = props.disabled === true;
  return (
    <label
      className={styles.root}
      data-selected={props.checked ? '' : undefined}
      data-blocked={disabled ? '' : undefined}
    >
      <input
        className={styles.input}
        type="radio"
        name={props.name}
        value={props.value}
        checked={props.checked}
        disabled={disabled}
        aria-label={props.value}
        aria-describedby={props.descriptionId}
        onChange={() => props.onChange(props.value)}
      />
      <MetaDots fill={props.fill} />
      <div className={styles.body}>
        <div className={styles.main}>
          <div className={styles.words}>
            <span className={styles.badge}>{props.badge}</span>
            <span className={styles.title}>{props.title}</span>
            <p id={props.descriptionId} className={styles.description}>
              {props.description}
            </p>
          </div>
          <dl className={styles.figures}>
            {props.figures.map((figure, index) => (
              <div key={index} className={styles.figure} data-warning={figure.warning === true ? '' : undefined}>
                <dt>{figure.label}</dt>
                <dd>{figure.value}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div className={styles.scores}>
          <span className={styles.heading}>Coding score</span>
          <ul className={styles.rows}>
            {props.scores.map((row) => (
              <li
                key={row.model}
                className={styles.row}
                data-own={row.model === props.value ? '' : undefined}
                data-selected={row.model === props.selected ? '' : undefined}
              >
                <span className={styles.name}>{row.name}</span>
                <span className={styles.track} style={{ '--score': row.score } as CSSProperties} aria-hidden="true" />
                <span className={styles.score}>{row.score.toFixed(1)}</span>
              </li>
            ))}
          </ul>
          <p className={styles.note}>{props.scoresNote}</p>
        </div>
        <span className={styles.mark} aria-hidden="true">
          {props.checked ? <Check className={styles.check} size={11} strokeWidth={2.5} /> : null}
        </span>
      </div>
    </label>
  );
}
