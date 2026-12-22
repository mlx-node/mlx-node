import { type ReactElement, useEffect, useRef, useState } from 'react';

import { ConfirmDialog } from '../../../components/arc-x/confirm-dialog/confirm-dialog';
import { useStaticMotion } from '../../../components/arc-x/motion/use-static-motion';
import { NoticeLine } from '../../../components/arc-x/notice-line/notice-line';
import { Button } from '../../../components/arc/button/button';
import { fill } from '../../../lib/chat-strings';
import { personalProblem } from '../../../lib/personal/api';
import { problemWords } from '../../../lib/personal/problem-words';
import { usePersonalValue } from '../../../lib/personal/state';
import { useTimes } from '../../../lib/personal/times';
import type { PersonalNote } from '../../../lib/personal/types';
import { removeThreadPart } from '../../../lib/personal/writes';
import { toast } from '../../../lib/toast';
import { MEMORY_PAGE } from './memory-strings';
import styles from './memory.module.css';

const words = MEMORY_PAGE.left;
const SHOWN_CHARS = 90;

function shortened(text: string): string {
  const chars = Array.from(text);
  return chars.length <= SHOWN_CHARS ? text : `${chars.slice(0, SHOWN_CHARS).join('').trimEnd()}…`;
}

export interface LeftWordsProps {
  /** Deleted, with the part of the conversation it came from. */
  note: PersonalNote;
  onClose: () => void;
  /** The part is deleted, so no words of it are left. */
  onRemoved: (sessionId: string) => void;
  /** Where the focus goes when this line is gone with its part. */
  returnFocus: () => HTMLElement | null;
}

/** In the place of a note that was deleted: the conversation still has the words, and this can take them out too. */
export function LeftWords({ note, onClose, onRemoved, returnFocus }: LeftWordsProps): ReactElement {
  const agent = usePersonalValue((state) => state?.agentName ?? '');
  const times = useTimes();
  const [asks, setAsks] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const ask = useRef<HTMLButtonElement>(null);
  const still = useStaticMotion();
  // Low in the window, the Undo of this same note would lie over it.
  useEffect(() => {
    root.current?.scrollIntoView({ block: 'nearest', behavior: still ? 'auto' : 'smooth' });
  }, [still]);
  const { sessionId, quote, createdAt } = note;
  const remove = async (): Promise<void> => {
    if (sessionId === null) return;
    try {
      await removeThreadPart(sessionId);
    } catch (error) {
      const problem = personalProblem(error);
      if (problem === 'gone') return;
      const reason = problem === 'moved' ? fill(words.busy, { agent }) : problemWords(error);
      throw new Error(reason, { cause: error });
    }
  };
  return (
    <div ref={root} className={styles.left}>
      <NoticeLine
        tone="neutral"
        wrap
        text={fill(words.text, { words: shortened(quote ?? '') })}
        action={
          <Button ref={ask} size="sm" variant="ghost" onClick={() => setAsks(true)}>
            {words.remove}
          </Button>
        }
        onClose={{ label: words.close, run: onClose }}
      />
      <ConfirmDialog
        open={asks}
        onOpenChange={setAsks}
        focusCancel
        title={words.confirm}
        description={fill(words.confirmText, { agent, day: times.day(createdAt) })}
        confirmLabel={words.confirmLabel}
        workingLabel={words.working}
        successLabel={words.done}
        errorTitle={words.failed}
        onConfirm={remove}
        onDone={() => {
          toast.success(words.done);
          if (sessionId !== null) onRemoved(sessionId);
        }}
        returnFocus={() => (ask.current?.closest('[inert]') === null ? ask.current : returnFocus())}
      />
    </div>
  );
}
