import { type ReactElement, useLayoutEffect, useRef, useState } from 'react';

import { CHAT } from '../../lib/chat-strings';
import { useChanges, useJobs } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { useTimes } from '../../lib/personal/times';
import { noNoteWhy, type PersonalCall, personalCallWords } from '../../lib/personal/tools';
import { undoChange } from '../../lib/personal/writes';
import { toast } from '../../lib/toast';
import { appRefused } from '../../lib/web-tools';
import { jobAddress } from '../../pages/personal/addresses';
import { ButtonLink } from '../arc-x/button-link/button-link';
import { ToolCall, type ToolStatus } from '../arc-x/tool-call/tool-call';
import { Button } from '../arc/button/button';
import { durationOf, type ToolEntry, toolStatus } from '../tool-rows';
import { personalMark } from './personal-marks';
import { THREAD } from './thread-strings';

/** Undo of a saved or a forgotten note, while its change is still there to take back. */
function UndoNote({ change }: { change: number }): ReactElement | null {
  const [isBusy, setIsBusy] = useState(false);
  const [isMine, setIsMine] = useState(false);
  const settled = useRef<HTMLSpanElement>(null);
  const known = useChanges().data?.rows.find(({ id }) => id === change);
  const canUndo = known?.undone === false && known.canUndo === true;
  useLayoutEffect(() => {
    // The button that had the focus is gone.
    if (!canUndo && isMine && document.activeElement === document.body) {
      settled.current?.focus({ preventScroll: true });
    }
  }, [canUndo, isMine]);
  if (known === undefined) return null;
  if (!canUndo) {
    // Of a note that changed again the row says so only where Undo was pressed.
    if (!known.undone && !isMine) return null;
    return (
      <span ref={settled} tabIndex={-1} className="text-caption text-muted">
        {known.undone ? THREAD.rows.undone : THREAD.rows.changed}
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
        setIsMine(true);
        undoChange(change)
          .catch((error: unknown) => toast.error(problemWords(error)))
          .finally(() => setIsBusy(false));
      }}
    >
      {THREAD.rows.undo}
    </Button>
  );
}

/** To the form of a reminder or a task that was just set, while it is still to come. */
function ChangeJob({ id }: { id: string }): ReactElement | null {
  // The list keeps what has ended for a while.
  const job = useJobs().data?.find((item) => item.id === id && item.state !== 'ended');
  if (job === undefined) return null;
  return (
    <ButtonLink
      to={jobAddress(id, { edit: true })}
      size="sm"
      variant="ghost"
      label={`${THREAD.rows.change}: ${job.title}`}
    >
      {THREAD.rows.change}
    </ButtonLink>
  );
}

/** What the user can do about it, at the end of the row. */
function asideOf(head: PersonalCall['head']): ReactElement | undefined {
  switch (head?.kind) {
    case 'saved':
    case 'forgotten':
      return <UndoNote change={head.change} />;
    case 'reminder':
      return <ChangeJob id={head.id} />;
    case 'task':
      return head.at === null ? undefined : <ChangeJob id={head.id} />;
    case 'error':
      return head.code !== 'no-web' ? undefined : (
        <ButtonLink to="/providers" size="sm" variant="ghost" label={CHAT.webSettings}>
          {THREAD.status.settings}
        </ButtonLink>
      );
    default:
      return undefined;
  }
}

function textOf(value: unknown): string {
  return typeof value === 'string' ? value.trim() : '';
}

/**
 * The name of a changed job and when it runs now, from the second line of the result: `"New papers", weekdays at 09:30,
 * next …`. The call itself often has only the id of the job. Null when the line is another one.
 */
function changedOf(output: string): string | null {
  const line = output.split('\n')[1]?.trim() ?? '';
  const end = line.lastIndexOf('", ');
  if (!line.startsWith('"') || end < 1) return null;
  const title = line.slice(1, end);
  const rest = line.slice(end + 3);
  const next = rest.lastIndexOf(', next ');
  const when = next !== -1 ? rest.slice(0, next) : rest.endsWith('.') ? rest.slice(0, -1) : rest;
  return title === '' || when === '' ? null : `${title} · ${when.charAt(0).toUpperCase()}${when.slice(1)}`;
}

/** What the call was about: the note, the title of the job, the words it looked for. */
function subjectOf({ tool, input, head }: PersonalCall, output: string | undefined): string {
  if (head?.kind === 'changed') return changedOf(output ?? '') ?? textOf(input.title);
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
  const changes = useChanges().data?.rows;
  // A note can be stored in the user's own words, not in those of the call.
  const stored = head?.kind === 'saved' ? changes?.find(({ id }) => id === head.change)?.text : undefined;
  const said = toolStatus(entry.status).status;
  const isOpen = said === 'running' || said === 'pending';
  const isUnfinished = isOpen && !live;
  // Quiet: a rule of the app stopped the call or kept a note out, and nothing failed for the user.
  const isNotRun = appRefused(entry);
  const quiet = isNotRun ? CHAT.refusedCall.app : noNoteWhy(call);
  const status: ToolStatus = isUnfinished || quiet !== null ? 'other' : head?.kind === 'error' ? 'failed' : said;
  return (
    <ToolCall
      name={isNotRun ? PERSONAL.tools.notRun : personalCallWords(call, times.local)}
      nameStyle="word"
      icon={personalMark(call).icon}
      title={status === 'failed' || quiet !== null ? undefined : (stored ?? subjectOf(call, entry.output))}
      status={status}
      statusText={isUnfinished ? THREAD.rows.unfinished : (quiet ?? undefined)}
      durationMs={isOpen ? null : durationOf(entry)}
      ts={entry.ts}
      defaultOpen={false}
      live={live && isOpen}
      aside={asideOf(head)}
    />
  );
}
