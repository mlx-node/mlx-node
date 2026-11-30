import { CircleAlert, Copy } from 'lucide-react';
import { useEffect, useRef, useState, type ReactElement } from 'react';

import { CHAT } from '../../../lib/chat-strings';
import styles from './copy-action.module.css';

/** Where one copy stands. `busy`: the write has taken longer than {@link COPY_BUSY_MS}. */
export type CopyState = 'idle' | 'busy' | 'copied' | 'failed';

/** A write slower than this shows Copy greyed until it ends. */
export const COPY_BUSY_MS = 150;
/** How long Copied or Failed stays. */
export const COPY_HOLD_MS = 1_900;

export interface CopyRun<At extends string> {
  state: CopyState;
  /** Where the copy that set `state` shows its feedback. */
  at: At | null;
  /** The last result, kept while its feedback fades back to idle. */
  last: 'copied' | 'failed' | null;
  /**
   * Starts a copy. `write` runs at once, inside the caller's event, so the clipboard write keeps the user gesture;
   * `settled` hears the result unless a newer copy or another scope took over.
   */
  start: (at: At, write: () => Promise<void>, settled: (ok: boolean) => void) => void;
}

interface Shown<At extends string> {
  state: CopyState;
  at: At | null;
  last: 'copied' | 'failed' | null;
  scope: string;
}

/**
 * Copy feedback of one picture: Busy after {@link COPY_BUSY_MS}, then Copied or Failed for {@link COPY_HOLD_MS}.
 * Feedback belongs to one `scope` (the picture and whether it can be copied): a new scope drops it and its timers.
 */
export function useCopyRun<At extends string>(scope: string): CopyRun<At> {
  const [shown, setShown] = useState<Shown<At>>({ state: 'idle', at: null, last: null, scope: '' });
  const run = useRef(0);
  const timers = useRef<number[]>([]);
  useEffect(
    () => () => {
      run.current += 1;
      for (const timer of timers.current) window.clearTimeout(timer);
      timers.current = [];
    },
    [scope],
  );
  const mine = shown.scope === scope;
  const start = (at: At, write: () => Promise<void>, settled: (ok: boolean) => void): void => {
    const id = ++run.current;
    const busy = window.setTimeout(() => {
      if (run.current === id) setShown((now) => ({ ...now, state: 'busy', at, scope }));
    }, COPY_BUSY_MS);
    timers.current.push(busy);
    const settle = (ok: boolean): void => {
      window.clearTimeout(busy);
      if (run.current !== id) return;
      const result = ok ? 'copied' : 'failed';
      setShown({ state: result, at, last: result, scope });
      settled(ok);
      const hold = window.setTimeout(() => {
        if (run.current === id) setShown((now) => ({ ...now, state: 'idle' }));
      }, COPY_HOLD_MS);
      timers.current.push(hold);
    };
    write().then(
      () => settle(true),
      () => settle(false),
    );
  };
  return {
    state: mine ? shown.state : 'idle',
    at: mine ? shown.at : null,
    last: mine ? shown.last : null,
    start,
  };
}

export interface CopyActionProps {
  state: CopyState;
  /** false: Off while the picture loads, or Cannot copy: greyed, `aria-disabled`, never the key. */
  enabled: boolean;
  /** The copy key beside Copy, only while the picture has keyboard focus; null shows none. */
  keys: string | null;
  onCopy: () => void;
}

/**
 * Copy in a hover card, for the pointer: Arc CopyButton's look with an async write. Out of the tab order and hidden
 * from screen readers (the card is a tooltip focus never enters); a press keeps focus where it was.
 */
export function CopyAction({ state, enabled, keys, onCopy }: CopyActionProps): ReactElement {
  const a = CHAT.attach;
  return (
    <button
      type="button"
      className={styles.copy}
      tabIndex={-1}
      aria-hidden="true"
      aria-disabled={enabled ? undefined : true}
      data-state={enabled ? state : 'off'}
      onPointerDown={(event) => event.preventDefault()}
      onClick={() => {
        if (enabled) onCopy();
      }}
    >
      <span className={styles.icon}>
        <Copy className={styles.iconCopy} size={16} strokeWidth={1.75} />
        <svg
          className={styles.iconOk}
          width={16}
          height={16}
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth={1.75}
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M4 12l5 5L20 6" pathLength={1} />
        </svg>
        <CircleAlert className={styles.iconFailed} size={16} strokeWidth={1.75} />
      </span>
      <span className={styles.words}>
        <span className={styles.wordIdle}>
          {a.copy}
          {enabled && keys !== null ? <kbd className={styles.keys}>{keys}</kbd> : null}
        </span>
        <span className={styles.wordCopied}>{a.copied}</span>
        <span className={styles.wordFailed}>{a.copyFailed}</span>
      </span>
    </button>
  );
}
