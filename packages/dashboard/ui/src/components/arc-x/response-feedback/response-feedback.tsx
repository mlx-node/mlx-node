// Adapted from the Arc Pro component response-feedback (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Check, CircleAlert, X } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent } from 'motion/react';
import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
  type Ref,
} from 'react';

import { Button } from '../../arc/button/button';
import { AutoHeight } from '../agent-plan/auto-height';
import { DrawnCheck } from '../drawn-check/drawn-check';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './response-feedback.module.css';

/** idle: not answered. sending: on its way. failed: it did not arrive. done: it is saved. */
export type ResponseFeedbackState = 'idle' | 'sending' | 'failed' | 'done';

export interface ResponseFeedbackChoice {
  value: string;
  label: string;
}

export interface ResponseFeedbackWords {
  /** The button. */
  less: string;
  question: string;
  close: string;
  thanks: string;
  failed: string;
  tryAgain: string;
  undo: string;
}

export const RESPONSE_FEEDBACK_WORDS: ResponseFeedbackWords = {
  less: 'Less of this',
  question: 'What should change?',
  close: 'Close',
  thanks: 'Thanks',
  failed: "Couldn't save this",
  tryAgain: 'Try again',
  undo: 'Undo',
};

export interface ResponseFeedbackProps {
  /** What the user can pick. With one choice the button sends it at once and asks nothing. */
  choices: readonly ResponseFeedbackChoice[];
  state: ResponseFeedbackState;
  onSend: (value: string) => void;
  /** What happens now, after "Thanks": "These come with the brief from now on." */
  outcome: string;
  /** What stays in the row once it is saved: "Comes with the brief". */
  doneLabel: string;
  onUndo?: () => void;
  /** Buttons before it in the same row. */
  leading?: ReactNode;
  disabled?: boolean;
  /** ms the thank-you line stays before it folds away. */
  thanksHold?: number;
  words?: Partial<ResponseFeedbackWords>;
}

const THANKS_HOLD = 1600;

/** One face of the panel or of the row's end. The leaving one is out of reach at once. */
function Face({
  ref,
  className,
  children,
}: {
  ref?: Ref<HTMLDivElement>;
  className: string;
  children: ReactNode;
}): ReactElement {
  const still = useStaticMotion();
  const present = useIsPresent();
  return (
    <motion.div
      ref={ref}
      className={className}
      aria-hidden={present ? undefined : true}
      inert={!present}
      initial={still ? { opacity: 0 } : { opacity: 0, y: motionX.swap.rise }}
      animate={{ opacity: 1, y: 0, transition: still ? { duration: 0 } : motionX.swap.in }}
      exit={{ opacity: 0, transition: still ? { duration: 0 } : motionX.swap.out }}
    >
      {children}
    </motion.div>
  );
}

/**
 * "Less of this" on a message: a quiet button that opens its question under the row, one press on a choice, and a
 * thank-you line that folds back into the row.
 */
export function ResponseFeedback({
  choices,
  state,
  onSend,
  outcome,
  doneLabel,
  onUndo,
  leading,
  disabled = false,
  thanksHold = THANKS_HOLD,
  words: ownWords,
}: ResponseFeedbackProps): ReactElement {
  const words = { ...RESPONSE_FEEDBACK_WORDS, ...ownWords };
  const still = useStaticMotion();
  const id = useId();
  const panelId = `${id}-panel`;
  const questionId = `${id}-question`;
  const [open, setOpen] = useState(state === 'failed');
  const [picked, setPicked] = useState<string | null>(null);
  const [said, setSaid] = useState('');
  const buttonRef = useRef<HTMLButtonElement>(null);
  const doneRef = useRef<HTMLSpanElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const focusOnOpen = useRef(false);

  const [shown, setShown] = useState(state);
  if (shown !== state) {
    setShown(state);
    if (state === 'done') {
      setOpen(true);
      setSaid(`${words.thanks}. ${outcome}`);
    } else if (state === 'failed') {
      setOpen(true);
      setSaid(words.failed);
    } else if (state === 'idle') {
      setOpen(false);
      setPicked(null);
      setSaid('');
    }
  }

  const done = state === 'done';
  const sending = state === 'sending';

  // The pressed control leaves with its face: the focus stays in the panel while it says thanks, then goes to the row.
  const settled = useRef(state);
  useLayoutEffect(() => {
    if (settled.current === state) return;
    settled.current = state;
    const root = rootRef.current;
    if (root === null || !root.contains(document.activeElement)) return;
    if (state === 'done') doneRef.current?.focus({ preventScroll: true });
    else if (state === 'idle') buttonRef.current?.focus({ preventScroll: true });
  }, [state]);

  useEffect(() => {
    if (!open || !focusOnOpen.current) return;
    focusOnOpen.current = false;
    panelRef.current?.querySelector<HTMLElement>('[data-choice]')?.focus({ preventScroll: true });
  }, [open]);

  useEffect(() => {
    if (!done || !open) return;
    const timer = window.setTimeout(() => setOpen(false), thanksHold);
    return () => window.clearTimeout(timer);
  }, [done, open, thanksHold]);

  const send = (value: string): void => {
    if (sending) return;
    setPicked(value);
    setSaid('');
    onSend(value);
  };

  const close = (): void => {
    setOpen(false);
    buttonRef.current?.focus({ preventScroll: true });
  };

  const onPanelKey = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key !== 'Escape' || sending || done) return;
    event.stopPropagation();
    close();
  };

  const only = choices.length === 1 ? choices[0]! : null;
  const again = picked ?? only?.value ?? null;
  const showPanel = open && (choices.length > 0 || done);

  const question = (
    <Face key="question" className={styles.form}>
      {only !== null ? null : (
        <>
          <div className={styles.head}>
            <span id={questionId} className={styles.question}>
              {words.question}
            </span>
            <button type="button" className={styles.close} aria-label={words.close} disabled={sending} onClick={close}>
              <X size={16} strokeWidth={1.75} aria-hidden="true" />
            </button>
          </div>
          <div className={styles.chips} role="group" aria-labelledby={questionId}>
            {choices.map((choice) => (
              <button
                key={choice.value}
                type="button"
                className={styles.chip}
                data-choice=""
                data-picked={(state !== 'idle' && picked === choice.value) || undefined}
                aria-disabled={sending || undefined}
                onClick={() => send(choice.value)}
              >
                {choice.label}
              </button>
            ))}
          </div>
        </>
      )}
      {state === 'failed' ? (
        <div className={styles.failed}>
          <span className={styles.error}>
            <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
            {words.failed}
          </span>
          {again === null ? null : (
            <Button type="button" variant="secondary" size="sm" onClick={() => send(again)}>
              {words.tryAgain}
            </Button>
          )}
        </div>
      ) : null}
    </Face>
  );

  const thanks = (
    <Face key="thanks" className={styles.thanks}>
      <DrawnCheck size={16} className={styles.thanksIcon} />
      <span className={styles.thanksTitle}>{words.thanks}</span>
      <span className={styles.outcome}>{outcome}</span>
    </Face>
  );

  return (
    <div ref={rootRef} className={styles.root} data-state={state}>
      <div className={styles.row}>
        {leading}
        <div className={styles.slot}>
          <AnimatePresence initial={false} mode="popLayout">
            {done ? (
              <Face key="done" className={styles.done}>
                <span ref={doneRef} className={styles.doneLabel} tabIndex={-1}>
                  <Check size={14} strokeWidth={2} aria-hidden="true" />
                  {doneLabel}
                </span>
                {onUndo === undefined ? null : (
                  <Button type="button" variant="ghost" size="sm" onClick={onUndo}>
                    {words.undo}
                  </Button>
                )}
              </Face>
            ) : (
              <Face key="button" className={styles.done}>
                <Button
                  ref={buttonRef}
                  type="button"
                  variant="ghost"
                  size="sm"
                  disabled={disabled}
                  loading={sending && only !== null}
                  aria-expanded={only === null ? open : undefined}
                  aria-controls={only === null && open ? panelId : undefined}
                  onClick={(event) => {
                    if (only !== null) {
                      send(only.value);
                      return;
                    }
                    // A key press goes on to the choices; a pointer press leaves the focus on the button.
                    focusOnOpen.current = !open && event.detail === 0;
                    if (!sending) setOpen(!open);
                  }}
                >
                  {words.less}
                </Button>
              </Face>
            )}
          </AnimatePresence>
        </div>
      </div>
      <AnimatePresence initial={false}>
        {showPanel ? (
          <motion.div
            key="panel"
            id={panelId}
            ref={panelRef}
            className={styles.panelClip}
            onKeyDown={onPanelKey}
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={
              still
                ? { duration: 0 }
                : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } }
            }
          >
            <div className={styles.panelPad}>
              <div className={styles.panel}>
                <AutoHeight>
                  <div className={styles.panelInner}>
                    <AnimatePresence initial={false} mode="popLayout">
                      {done ? thanks : question}
                    </AnimatePresence>
                  </div>
                </AutoHeight>
              </div>
            </div>
          </motion.div>
        ) : null}
      </AnimatePresence>
      <span className={styles.srOnly} role="status" aria-live="polite">
        {said}
      </span>
    </div>
  );
}
