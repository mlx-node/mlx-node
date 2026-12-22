import { createContext, useContext, useState } from 'react';

import { fill } from '../../lib/chat-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { useTimes } from '../../lib/personal/times';
import type { PersonalMessage, When } from '../../lib/personal/types';
import { answerMessage, markDone } from '../../lib/personal/writes';
import { THREAD } from './thread-strings';

/** What the page does with a card of Personal. */
export interface MessageHandlers {
  /** Puts the cursor in the message box; what is sent next answers this message. */
  onAnswer: (message: PersonalMessage) => void;
  /** The job of this message tells in the brief from now on. */
  onQuieted: (message: PersonalMessage) => void;
  /** Messages of this window that sent their job to the brief. */
  quieted: ReadonlySet<string>;
  /** Said in the page's polite region. */
  announce: (sentence: string) => void;
}

export const MessageHandlersContext = createContext<MessageHandlers | null>(null);

type Busy = 'done' | 'later' | 'less' | null;

export interface MessageAnswers {
  busy: Busy;
  /** Why the last press did nothing, in one sentence. */
  error: string | null;
  done: () => void;
  later: (when: When) => void;
  less: () => void;
}

/** The buttons of one message. After Later `shown` is the message as the host answered it, until the lists have it. */
export function useMessageAnswer(message: PersonalMessage): { shown: PersonalMessage; answers: MessageAnswers } {
  const handlers = useContext(MessageHandlersContext);
  const times = useTimes();
  const [busy, setBusy] = useState<Busy>(null);
  const [error, setError] = useState<string | null>(null);
  const [put, setPut] = useState<PersonalMessage | null>(null);
  // It moves to the time it comes back, so an old answer never hides one that is back.
  const isPutAway = message.state === 'open' && put?.state === 'later' && put.at === message.at;

  const send = (what: Exclude<Busy, null>, call: () => Promise<unknown>, after: () => void): void => {
    if (busy !== null) return;
    setBusy(what);
    setError(null);
    call()
      .then(after, (reason: unknown) => setError(problemWords(reason)))
      .finally(() => setBusy(null));
  };

  return {
    shown: isPutAway ? put : message,
    answers: {
      busy,
      error,
      done: () =>
        send(
          'done',
          () => markDone([message.id]),
          () => handlers?.announce(THREAD.live.done),
        ),
      later: (when) =>
        send(
          'later',
          async () => {
            const next = await answerMessage(message.id, 'later', when);
            setPut(next);
            handlers?.announce(fill(THREAD.live.later, { when: times.moment(next.laterUntil ?? next.at) }));
          },
          () => {},
        ),
      less: () =>
        send(
          'less',
          () => answerMessage(message.id, 'quieter'),
          () => handlers?.onQuieted(message),
        ),
    },
  };
}
