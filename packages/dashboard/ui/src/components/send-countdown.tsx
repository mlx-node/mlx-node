import { type ReactElement, useEffect, useRef, useState } from 'react';

import { fill } from '../lib/chat-strings';
import { GMAIL } from '../lib/gmail-strings';
import { secondsLeft, UNDO_MS } from '../lib/gmail-tools';
import { useStaticMotion } from './arc-x/motion/use-static-motion';
import { Button } from './arc/button/button';
import styles from './gmail-thread.module.css';

const TICK_MS = 200;

/**
 * The draft card's 5 s wait after Send: "Sending in n s", a bar that empties, and Undo (focused). A local clock only:
 * it reads nothing. `onDue` runs once the time is up, with the time; unmounted before then, it never runs.
 */
export function SendCountdown(props: {
  startedAt: number;
  onDue: (now: number) => void;
  onUndo: () => void;
  sendingText?: (seconds: number) => string;
  undoLabel?: string;
}): ReactElement {
  const { startedAt, onDue, sendingText, undoLabel } = props;
  const still = useStaticMotion();
  const [now, setNow] = useState(() => Date.now());
  const [moving, setMoving] = useState(false);
  const undoRef = useRef<HTMLButtonElement>(null);
  const due = useRef(onDue);
  useEffect(() => {
    due.current = onDue;
  });

  useEffect(() => {
    undoRef.current?.focus();
  }, []);

  useEffect(() => {
    const timer = setInterval(() => {
      const at = Date.now();
      setNow(at);
      if (at - startedAt >= UNDO_MS) {
        clearInterval(timer);
        due.current(at);
      }
    }, TICK_MS);
    return () => clearInterval(timer);
  }, [startedAt]);

  useEffect(() => {
    if (still) return;
    const frame = requestAnimationFrame(() => setMoving(true));
    return () => cancelAnimationFrame(frame);
  }, [still]);

  const left = secondsLeft({ kind: 'counting', startedAt }, now);
  const seconds = Math.max(left, 1);
  // Reduced motion: the bar steps by whole seconds with no transition.
  const scale = still ? left / (UNDO_MS / 1000) : moving ? 0 : 1;
  const remaining = Math.max(0, startedAt + UNDO_MS - Date.now());
  return (
    <>
      <span className={styles.countdown}>
        <span className="text-caption text-foreground">
          {sendingText !== undefined ? sendingText(seconds) : fill(GMAIL.sendingIn, { n: seconds })}
        </span>
        <span className={styles.track} aria-hidden="true">
          <span
            className={styles.fill}
            style={{
              transform: `scaleX(${scale})`,
              transition: still || !moving ? 'none' : `transform ${remaining}ms linear`,
            }}
          />
        </span>
      </span>
      <Button ref={undoRef} type="button" variant="secondary" size="sm" onClick={props.onUndo}>
        {undoLabel ?? GMAIL.undo}
      </Button>
    </>
  );
}
