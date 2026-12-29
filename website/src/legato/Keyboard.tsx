import {
  ArrowBigUp,
  ArrowRight,
  ChevronLeft,
  Delete,
  Globe,
  Keyboard as Keys,
  Mic,
  RotateCw,
  Sparkles,
} from 'lucide-react';
import type { ReactNode } from 'react';

import styles from './Keyboard.module.css';
import { LegatoMark } from './Mark';
import { Diff } from './Panel';
import type { Piece } from './sample';

const ROWS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'].map((row) => [...row]);

/** The keyboard: the bar with the mark, then the keys or a panel of the same height (LegatoKeyboard/Views). */
export function Keyboard({
  count,
  bar,
  end,
  children,
}: {
  count?: number;
  bar: ReactNode;
  end?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className={styles.keyboard}>
      <div className={styles.bar}>
        <span className={styles.mark}>
          <LegatoMark size={24} />
          {count === undefined ? null : <span className={styles.count}>{count}</span>}
        </span>
        <span className={styles.middle}>{bar}</span>
        <span className={styles.end}>{end ?? <Keys size={20} strokeWidth={1.6} />}</span>
      </div>
      <div className={styles.keys}>{children ?? <KeyRows />}</div>
      <div className={styles.system}>
        <Globe size={24} strokeWidth={1.5} />
        <Mic size={24} strokeWidth={1.5} />
      </div>
    </div>
  );
}

function KeyRows() {
  return (
    <>
      {ROWS.map((row, index) => (
        <div key={index} className={styles.row} data-row={index}>
          {index === 2 ? (
            <span className={styles.wide}>
              <ArrowBigUp size={22} strokeWidth={1.6} />
            </span>
          ) : null}
          {row.map((key) => (
            <span key={key} className={styles.key}>
              {key}
            </span>
          ))}
          {index === 2 ? (
            <span className={styles.wide}>
              <Delete size={22} strokeWidth={1.6} />
            </span>
          ) : null}
        </div>
      ))}
      <div className={styles.row}>
        <span className={styles.side}>123</span>
        <span className={styles.space}>space</span>
        <span className={styles.side}>return</span>
      </div>
    </>
  );
}

/** The first correction, ready for a tap. */
export function Fix({ was, now }: { was: string; now: string }) {
  return (
    <span className={styles.fix}>
      <del>{was}</del>
      <ArrowRight size={13} strokeWidth={2.2} />
      <ins>{now}</ins>
    </span>
  );
}

export const actionsIcon = <Sparkles size={20} strokeWidth={1.6} />;

export function Suggestions({ pieces, reason }: { pieces: readonly Piece[]; reason: string }) {
  return (
    <div className={styles.card}>
      <p className={styles.sentence}>
        <Diff pieces={pieces} />
      </p>
      <p className={styles.reason}>
        <b>Mistake</b> {reason}
      </p>
      <span className={styles.buttons}>
        <span className={styles.button}>Skip</span>
        <span className={`${styles.button} ${styles.main}`}>Fix</span>
      </span>
    </div>
  );
}

export function Rewritten({ children }: { children: ReactNode }) {
  return (
    <div className={styles.result}>
      <p className={`${styles.card} ${styles.sentence}`}>{children}</p>
      <AnswerButtons />
    </div>
  );
}

export function AnswerButtons() {
  return (
    <span className={styles.line}>
      <span className={styles.button}>
        <RotateCw size={18} strokeWidth={1.7} />
      </span>
      <span className={styles.button}>Copy</span>
      <span className={`${styles.button} ${styles.main}`}>Replace</span>
    </span>
  );
}

export function BarTitle({ title, detail, button }: { title: string; detail?: string; button?: string }) {
  return (
    <span className={styles.titles}>
      {detail === undefined ? null : <ChevronLeft size={20} strokeWidth={1.8} />}
      <span className={styles.title}>
        {title}
        {detail === undefined ? null : <span>{detail}</span>}
      </span>
      {button === undefined ? null : <span className={styles.barButton}>{button}</span>}
    </span>
  );
}
