import type { CSSProperties, ReactNode, Ref } from 'react';

import { ACTIONS, type ActionId } from './actions';
import {
  Again,
  Changes,
  Chevron,
  Close,
  Cloud,
  Compare,
  Computer,
  Copy,
  Done,
  History,
  More,
  Pin,
  Speak,
  Stop,
  Swap,
  type Icon,
} from './icons';
import styles from './Panel.module.css';
import { LOCAL, PIECES, REASONS, type Piece } from './sample';

export function ActionIcon({ action, size = 16 }: { action: ActionId; size?: number }) {
  const { icon: Icon, tone } = ACTIONS[action];
  return <Icon className={styles.tone} data-tone={tone} size={size} />;
}

/** The text with what goes out and what comes in, as Check shows it. */
export function Diff({ pieces }: { pieces: readonly Piece[] }) {
  return pieces.map((piece, index) =>
    typeof piece === 'string' ? (
      piece
    ) : (
      <span key={index}>
        <del className={styles.was}>{piece.was}</del>
        {'\u2009'}
        <ins className={styles.now}>{piece.now}</ins>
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
          <span className={styles.skip} aria-hidden="true">
            Skip
          </span>
        </li>
      ))}
    </ul>
  );
}

/** Three lines where the first words will stand. When these come, the lines fill the box of the text and fade. */
export function WaitLines({ gone = false }: { gone?: boolean }) {
  return (
    <span className={styles.wait} data-gone={gone ? '' : undefined} aria-hidden="true">
      <i />
      <i />
      <i />
    </span>
  );
}

/** rewrite: it can also show what changed. check: it has no voice. */
type AnswerKind = 'text' | 'rewrite' | 'check';

const TOOLS: Record<AnswerKind, readonly Icon[]> = {
  text: [Speak, Copy, Again],
  rewrite: [Speak, Copy, Again, Changes],
  check: [Copy, Again],
};

export interface AnswerProps {
  children: ReactNode;
  kind?: AnswerKind;
  /** Under the text, before the line of the model. */
  more?: ReactNode;
  model?: string;
  /** The model is at a company, not on the person's own computer. */
  cloud?: boolean;
  /** Its own Replace, for the answers after the first one. */
  replace?: boolean;
  /** Whether the model works, for an answer that can. */
  busy?: boolean;
  copied?: boolean;
}

/** An answer on the ground of the panel, with a line over it and the model that wrote it. */
export function Answer({
  children,
  kind = 'text',
  more,
  model = LOCAL,
  cloud = false,
  replace = false,
  busy,
  copied = false,
}: AnswerProps) {
  return (
    <div className={styles.answer}>
      <div className={styles.text}>{children}</div>
      {more}
      <div className={styles.by}>
        <span className={styles.swap} data-busy={busy === true ? '' : undefined} aria-hidden="true">
          <span className={styles.tools}>
            {TOOLS[kind].map((Tool, index) => (
              <span key={index} className={styles.tool}>
                {copied && Tool === Copy ? <Done className={styles.done} /> : <Tool />}
              </span>
            ))}
            {replace ? <span className={styles.also}>Replace</span> : null}
          </span>
          {busy === undefined ? null : (
            <span className={styles.tools}>
              <span className={styles.tool}>
                <Stop />
              </span>
              <span className={styles.writing}>{kind === 'check' ? 'Checking' : 'Writing'}</span>
            </span>
          )}
        </span>
        <span className={styles.model}>
          {cloud ? <Cloud size={14} /> : <Computer size={14} />}
          <span>{model}</span>
        </span>
      </div>
    </div>
  );
}

/** Where the pill was, for a panel that grows out of it: seen from the panel, in px. `room` is the width it had. */
export interface PillPlace {
  x: number;
  y: number;
  width: number;
  height: number;
  room: number;
  picked: ActionId | 'more';
  /** From the icon of the action in the head to the same icon in the pill. */
  icon?: { x: number; y: number };
}

export interface PanelProps {
  action: ActionId;
  /** The text the person selected: one line, faded at its end as in the app. */
  source: string;
  children: ReactNode;
  /** The buttons at the right. Without them the panel draws Copy and Replace. */
  buttons?: ReactNode;
  compare?: boolean;
  /** The answer cannot go back into its place, so it has only Copy. */
  copy?: boolean;
  close?: ReactNode;
  /** grow: out of the pill. open: near what opened it. change: another action came into the open panel. */
  motion?: 'grow' | 'open' | 'change';
  pill?: PillPlace;
  ref?: Ref<HTMLDivElement>;
}

/** The panel of Legato for Mac, at the app's own sizes (LegatoMac/Panel). It fills its parent up to 440 px. */
export function Panel({
  action,
  source,
  children,
  buttons,
  compare = false,
  copy = false,
  close,
  motion,
  pill,
  ref,
}: PanelProps) {
  const way =
    motion !== 'grow' || pill === undefined
      ? undefined
      : ({
          '--x': `${pill.x}px`,
          '--y': `${pill.y}px`,
          '--w': `${pill.width}px`,
          '--h': `${pill.height}px`,
          '--icon-x': `${pill.icon?.x ?? 0}px`,
          '--icon-y': `${pill.icon?.y ?? 0}px`,
        } as CSSProperties);
  return (
    <div ref={ref} className={styles.panel} data-motion={motion} style={way}>
      <div className={styles.page}>
        <div className={styles.head}>
          <span className={styles.name} data-picked={pill?.icon === undefined ? undefined : ''}>
            <span key={action} className={styles.label}>
              <ActionIcon action={action} size={17} />
              <span>{ACTIONS[action].name}</span>
            </span>
            <Chevron size={13} className={styles.chevron} />
          </span>
          <span className={styles.tools}>
            <span className={styles.tool} aria-hidden="true">
              <History />
            </span>
            <span className={styles.tool} aria-hidden="true">
              <Pin />
            </span>
            {close ?? (
              <span className={styles.tool} aria-hidden="true">
                <Close />
              </span>
            )}
          </span>
        </div>
        <div className={styles.source}>
          <p>{source}</p>
          <span className={styles.tool} aria-hidden="true">
            <Speak />
          </span>
        </div>
        {children}
        <div className={styles.foot}>
          {action === 'check' ? null : (
            <span className={styles.compare} data-on={compare ? '' : undefined} aria-hidden="true">
              <Compare />
              <span>Compare</span>
            </span>
          )}
          <span className={styles.buttons}>
            {buttons ?? (
              <>
                <span className={copy ? `${styles.button} ${styles.main}` : styles.button}>Copy</span>
                {copy ? null : <span className={`${styles.button} ${styles.main}`}>Replace</span>}
              </>
            )}
          </span>
        </div>
      </div>
      {motion === 'grow' && pill !== undefined ? (
        <div className={styles.rest} style={{ width: pill.room }} aria-hidden="true">
          <Pill
            item={(item, content) => (
              <span key={item} className={styles.item} data-gone={item === pill.picked && pill.icon ? '' : undefined}>
                {content}
              </span>
            )}
          />
        </div>
      ) : null}
    </div>
  );
}

/** The other models, after their answers. */
export function MoreModels() {
  return (
    <p className={styles.models}>
      <span>Choose the models</span>
    </p>
  );
}

/** A name that opens a menu in the app. */
export function Language({ children }: { children: ReactNode }) {
  return (
    <span className={styles.language}>
      {children}
      <Chevron size={13} className={styles.chevron} />
    </span>
  );
}

/** The language of the text and the one of the answer. */
export function Languages({ from, children }: { from: string; children: ReactNode }) {
  return (
    <div className={styles.languages}>
      <Language>Detected {from}</Language>
      <span className={styles.tool}>
        <Swap size={15} />
      </span>
      {children}
    </div>
  );
}

/** The bar beside a selection. `item` draws one of its buttons, so that a live one can take a press. */
export function Pill({
  item,
  ref,
}: {
  item?: (action: ActionId | 'more', content: ReactNode) => ReactNode;
  ref?: Ref<HTMLDivElement>;
}) {
  const draw =
    item ??
    ((action: ActionId | 'more', content: ReactNode) => (
      <span key={action} className={styles.item}>
        {content}
      </span>
    ));
  return (
    <div ref={ref} className={styles.pillRoom}>
      <div className={styles.pill}>
        {(['translate', 'explain', 'improve'] as const).map((action) =>
          draw(
            action,
            <>
              <ActionIcon action={action} />
              <span className={styles.words}>{ACTIONS[action].name}</span>
            </>,
          ),
        )}
        <i className={styles.line} />
        {draw('more', <More />)}
      </div>
    </div>
  );
}

/** What Check shows of the sample text. */
export function CheckAnswer() {
  return (
    <Answer kind="check" more={<Reasons />}>
      <Diff pieces={PIECES} />
    </Answer>
  );
}
