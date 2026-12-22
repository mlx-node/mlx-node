import { type ReactElement, useLayoutEffect, useRef, useState } from 'react';

import { useChanges } from '../../lib/personal/lists';
import { problemWords } from '../../lib/personal/problem-words';
import { useTimes } from '../../lib/personal/times';
import { type PersonalCall, personalCallWords } from '../../lib/personal/tools';
import { undoChange } from '../../lib/personal/writes';
import { toast } from '../../lib/toast';
import { ToolCall, type ToolStatus } from '../arc-x/tool-call/tool-call';
import { Button } from '../arc/button/button';
import { durationOf, type ToolEntry, toolStatus } from '../tool-rows';
import { personalMark } from './personal-marks';
import { THREAD } from './thread-strings';

/** Undo of a saved or a forgotten note, while its change is still there to take back. */
function UndoNote({ change }: { change: number }): ReactElement | null {
  const [isBusy, setIsBusy] = useState(false);
  const isMine = useRef(false);
  const settled = useRef<HTMLSpanElement>(null);
  const known = useChanges().data?.rows.find(({ id }) => id === change);
  const isUndone = known?.undone === true;
  useLayoutEffect(() => {
    // The button that had the focus is gone.
    if (isUndone && isMine.current && document.activeElement === document.body) {
      settled.current?.focus({ preventScroll: true });
    }
  }, [isUndone]);
  if (known === undefined) return null;
  if (isUndone) {
    return (
      <span ref={settled} tabIndex={-1} className="text-caption text-muted">
        {THREAD.rows.undone}
      </span>
    );
  }
  return (
    <Button
      type="button"
      size="sm"
      variant="ghost"
      loading={isBusy}
      onClick={() => {
        setIsBusy(true);
        isMine.current = true;
        undoChange(change)
          .catch((error: unknown) => toast.error(problemWords(error)))
          .finally(() => setIsBusy(false));
      }}
    >
      {THREAD.rows.undo}
    </Button>
  );
}

function textOf(value: unknown): string {
  return typeof value === 'string' ? value.trim() : '';
}

/** What the call was about, from its input: the note, the title of the job, the words it looked for. */
function subjectOf({ tool, input }: PersonalCall): string {
  if (tool === 'memory_save') return textOf(input.text);
  if (tool === 'memory_search') return textOf(input.query);
  return textOf(input.title);
}

/** A call of Personal's own tools: one line that says what happened. The call itself and its answer never show. */
export function PersonalRow({
  entry,
  call,
  live,
}: {
  entry: ToolEntry;
  call: PersonalCall;
  live: boolean;
}): ReactElement {
  const times = useTimes();
  const { head } = call;
  const said = toolStatus(entry.status).status;
  const isOpen = said === 'running' || said === 'pending';
  const isUnfinished = isOpen && !live;
  const status: ToolStatus = isUnfinished ? 'other' : head?.kind === 'error' ? 'failed' : said;
  const change = head?.kind === 'saved' || head?.kind === 'forgotten' ? head.change : null;
  return (
    <ToolCall
      name={personalCallWords(call, times.local)}
      nameStyle="word"
      icon={personalMark(call).icon}
      title={status === 'failed' ? undefined : subjectOf(call)}
      status={status}
      statusText={isUnfinished ? THREAD.rows.unfinished : undefined}
      durationMs={isOpen ? null : durationOf(entry)}
      ts={entry.ts}
      defaultOpen={false}
      live={live && isOpen}
      aside={change === null ? undefined : <UndoNote change={change} />}
    />
  );
}
