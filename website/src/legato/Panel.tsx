import {
  ArrowLeftRight,
  ChevronDown,
  Cloud,
  Columns2,
  Copy,
  Ellipsis,
  History,
  Monitor,
  Pin,
  RotateCw,
  Volume2,
  X,
} from 'lucide-react';
import type { ReactNode } from 'react';

import { ACTIONS, type ActionId } from './actions';
import styles from './Panel.module.css';
import { LOCAL, PIECES, REASONS, type Piece } from './sample';

const small = { size: 15, strokeWidth: 1.6, 'aria-hidden': true } as const;

export function ActionIcon({ action, size = 17 }: { action: ActionId; size?: number }) {
  const { icon: Icon, tone } = ACTIONS[action];
  return <Icon className={styles.tone} data-tone={tone} size={size} strokeWidth={1.75} aria-hidden="true" />;
}

/** The text with what goes out and what comes in, as Check shows it. */
export function Diff({ pieces }: { pieces: readonly Piece[] }) {
  return pieces.map((piece, index) =>
    typeof piece === 'string' ? (
      piece
    ) : (
      <span key={index}>
        <del className={styles.was}>{piece.was}</del> <ins className={styles.now}>{piece.now}</ins>
      </span>
    ),
  );
}

/** One line under the diff for each corrected sentence. */
export function Reasons({ reasons = REASONS }: { reasons?: readonly string[] }) {
  return (
    <ul className={styles.reasons}>
      {reasons.map((reason) => (
        <li key={reason}>
          <span>
            <span className={styles.kind}>Mistake</span> {reason}
          </span>
        </li>
      ))}
    </ul>
  );
}

export interface AnswerProps {
  children: ReactNode;
  /** Under the text, before the line of the model. */
  more?: ReactNode;
  model?: string;
  /** The model is at a company, not on the person's own computer. */
  cloud?: boolean;
  /** Its own Replace, for the answers after the first one. */
  replace?: boolean;
}

/** An answer on its card, with the model that wrote it. */
export function Answer({ children, more, model = LOCAL, cloud = false, replace = false }: AnswerProps) {
  return (
    <div className={styles.answer}>
      <div className={styles.text}>{children}</div>
      {more}
      <div className={styles.by}>
        <span className={styles.tools} aria-hidden="true">
          <Volume2 {...small} />
          <Copy {...small} />
          <RotateCw {...small} />
        </span>
        {replace ? <span className={styles.also}>Replace</span> : null}
        <span className={styles.model}>
          {cloud ? <Cloud {...small} /> : <Monitor {...small} />}
          {model}
        </span>
      </div>
    </div>
  );
}

export interface PanelProps {
  action: ActionId;
  /** The text the person selected: one line, faded at its end as in the app. */
  source: string;
  /** From which language into which one. */
  languages?: ReactNode;
  children: ReactNode;
  /** The buttons at the right. Without them the panel draws Copy and Replace. */
  buttons?: ReactNode;
  compare?: boolean;
  /** The answer cannot go back into its place, so it has only Copy. */
  copy?: boolean;
  close?: ReactNode;
}

/** The panel of Legato for Mac, at the app's own sizes (LegatoMac/Panel). It fills its parent up to 440 px. */
export function Panel({
  action,
  source,
  languages,
  children,
  buttons,
  compare = false,
  copy = false,
  close,
}: PanelProps) {
  return (
    <div className={styles.panel}>
      <div className={styles.bar}>
        <span className={styles.name}>
          <ActionIcon action={action} />
          {ACTIONS[action].name}
          <ChevronDown size={14} strokeWidth={1.75} aria-hidden="true" />
        </span>
        <span className={styles.tools} aria-hidden="true">
          <History {...small} />
          <Pin {...small} />
        </span>
        {close ?? <X {...small} />}
      </div>
      <p className={styles.source}>{source}</p>
      {languages === undefined ? null : <div className={styles.languages}>{languages}</div>}
      {children}
      <div className={styles.foot}>
        <span className={styles.compare} data-on={compare ? '' : undefined} aria-hidden="true">
          <Columns2 {...small} />
          Compare
        </span>
        {buttons ?? (
          <>
            <span className={copy ? `${styles.button} ${styles.main}` : styles.button}>Copy</span>
            {copy ? null : <span className={`${styles.button} ${styles.main}`}>Replace</span>}
          </>
        )}
      </div>
    </div>
  );
}

export function Languages({ from, children }: { from: string; children: ReactNode }) {
  return (
    <>
      <span>Detected {from}</span>
      <ArrowLeftRight {...small} />
      {children}
    </>
  );
}

/** The bar beside a selection. `item` draws one of its buttons, so that a live one can take a press. */
export function Pill({ item }: { item?: (action: ActionId | 'more', content: ReactNode) => ReactNode }) {
  const draw =
    item ??
    ((action: ActionId | 'more', content: ReactNode) => (
      <span key={action} className={styles.item}>
        {content}
      </span>
    ));
  return (
    <div className={styles.pillRoom}>
      <div className={styles.pill}>
        {(['translate', 'explain', 'improve'] as const).map((action) =>
          draw(
            action,
            <>
              <ActionIcon action={action} size={16} />
              <span className={styles.label}>{ACTIONS[action].name}</span>
            </>,
          ),
        )}
        {draw('more', <Ellipsis size={16} strokeWidth={2} aria-hidden="true" />)}
      </div>
    </div>
  );
}

/** What Check shows of the sample text. */
export function CheckAnswer() {
  return (
    <Answer more={<Reasons />}>
      <Diff pieces={PIECES} />
    </Answer>
  );
}
