import { type ReactElement, useEffect, useRef, useState } from 'react';

import { ConfirmDialog } from '../../../components/arc-x/confirm-dialog/confirm-dialog';
import { useStaticMotion } from '../../../components/arc-x/motion/use-static-motion';
import { NoticeLine } from '../../../components/arc-x/notice-line/notice-line';
import { Button } from '../../../components/arc/button/button';
import { fill } from '../../../lib/chat-strings';
import { personalProblem } from '../../../lib/personal/api';
import { useThreadPart } from '../../../lib/personal/lists';
import { problemWords } from '../../../lib/personal/problem-words';
import { usePersonalValue } from '../../../lib/personal/state';
import { type TimeWords, useTimes } from '../../../lib/personal/times';
import type { PersonalNote, ThreadPartBody } from '../../../lib/personal/types';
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

/** "today from 09:12 to 10:40". */
function spanWords(from: number, to: number, times: TimeWords): string {
  if (times.moment(from) === times.moment(to)) return times.moment(from);
  if (times.date(from) !== times.date(to)) {
    return fill(words.span, { from: times.moment(from), to: times.moment(to) });
  }
  return `${times.day(from)} ${fill(words.span, { from: times.clock(from), to: times.clock(to) })}`;
}

/** When the part was and how much of it goes. Null: it did not load, or the user wrote nothing in it. */
function partWords(body: ThreadPartBody | null, agent: string, times: TimeWords): string | null {
  if (body === null) return null;
  const { part, entries } = body;
  const count = entries.filter((entry) => entry.kind === 'user' && entry.note !== true && entry.continued !== true);
  if (count.length === 0) return null;
  const span = spanWords(part.startedAt, entries.at(-1)?.ts || part.startedAt, times);
  return fill(count.length === 1 ? words.partOne : words.partMany, { agent, span, n: count.length });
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
  const part = useThreadPart(asks ? sessionId : null).data;
  const goes = partWords(part, agent, times) ?? fill(words.part, { agent, day: times.day(createdAt) });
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
        description={`${goes} ${words.stays}`}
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
