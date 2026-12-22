import { Check, Clock } from 'lucide-react';
import { type ReactElement, useContext, useLayoutEffect, useRef } from 'react';

import { fill } from '../../lib/chat-strings';
import { type TimeWords, useTimes } from '../../lib/personal/times';
import type { PersonalMessage } from '../../lib/personal/types';
import { jobAddress } from '../../pages/personal/addresses';
import { ButtonLink } from '../arc-x/button-link/button-link';
import { Button } from '../arc/button/button';
import { LaterButton } from './later-button';
import styles from './message-card.module.css';
import { THREAD } from './thread-strings';
import { type MessageAnswers, MessageHandlersContext } from './use-message-answer';

const WORDS = THREAD.card;

/** What became of a message that needs no answer any more; null while it is open. */
function settledWords(message: PersonalMessage, isQuieted: boolean, times: TimeWords): string | null {
  if (message.state === 'later') {
    return message.laterUntil === null ? WORDS.backSoon : fill(WORDS.back, { when: times.moment(message.laterUntil) });
  }
  if (message.state === 'open') return null;
  if (message.reply !== null) return fill(WORDS.replied, { text: message.reply });
  return isQuieted ? WORDS.quieted : WORDS.closed;
}

/** Done, Later and what else a message offers. Once it is answered: how it stands. */
export function MessageButtons({
  message,
  answers,
}: {
  message: PersonalMessage;
  answers: MessageAnswers;
}): ReactElement | null {
  const handlers = useContext(MessageHandlersContext);
  const times = useTimes();
  const { busy } = answers;
  const settled = settledWords(message, handlers?.quieted.has(message.id) === true, times);
  const rowRef = useRef<HTMLDivElement>(null);
  const settledRef = useRef<HTMLParagraphElement>(null);

  // The pressed button leaves with the others: the keyboard goes on from the line that takes their place.
  const wasSettled = useRef(settled !== null);
  const heldFocus = useRef(false);
  useLayoutEffect(() => {
    const isSettled = settled !== null;
    if (isSettled !== wasSettled.current) {
      wasSettled.current = isSettled;
      if (isSettled && heldFocus.current) settledRef.current?.focus({ preventScroll: true });
      heldFocus.current = false;
    }
  }, [settled]);

  if (message.kind === 'hello') return null;
  const isRepeating = message.jobId !== null && (message.kind === 'routine' || message.kind === 'monitor');
  const hasAnswer = message.question !== null && handlers !== null;
  return (
    <div
      ref={rowRef}
      className={styles.buttons}
      onFocusCapture={() => {
        heldFocus.current = true;
      }}
      onBlurCapture={(event) => {
        // A button that is taken away blurs to nothing; a user who goes on blurs to something.
        if (event.relatedTarget !== null && !rowRef.current?.contains(event.relatedTarget)) heldFocus.current = false;
      }}
    >
      {settled !== null ? (
        <p ref={settledRef} tabIndex={-1} className={styles.settled}>
          {message.state === 'later' ? (
            <Clock size={14} strokeWidth={1.75} aria-hidden="true" />
          ) : (
            <Check size={14} strokeWidth={2} aria-hidden="true" />
          )}
          <span>{settled}</span>
        </p>
      ) : null}
      {settled === null && isRepeating && handlers !== null ? (
        <Button
          type="button"
          size="sm"
          variant="ghost"
          loading={busy === 'less'}
          disabled={busy !== null && busy !== 'less'}
          onClick={answers.less}
        >
          {WORDS.less}
        </Button>
      ) : null}
      {settled === null ? <LaterButton message={message} isOff={busy !== null} onPick={answers.later} /> : null}
      {message.state !== 'done' ? (
        <Button
          type="button"
          size="sm"
          variant="secondary"
          loading={busy === 'done'}
          disabled={busy !== null && busy !== 'done'}
          onClick={answers.done}
        >
          {WORDS.done}
        </Button>
      ) : null}
      {settled === null && message.kind === 'problem' && message.jobId !== null ? (
        <ButtonLink to={jobAddress(message.jobId)} size="sm" variant="secondary">
          {WORDS.openJob}
        </ButtonLink>
      ) : null}
      {settled === null && hasAnswer ? (
        <Button type="button" size="sm" disabled={busy !== null} onClick={() => handlers.onAnswer(message)}>
          {WORDS.answer}
        </Button>
      ) : null}
    </div>
  );
}
