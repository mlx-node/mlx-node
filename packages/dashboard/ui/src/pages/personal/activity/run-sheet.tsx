import { type ReactElement, useEffect, useLayoutEffect, useMemo, useRef } from 'react';

import { Placeholder } from '../../../components/arc-x/placeholder/placeholder';
import { SourceCards } from '../../../components/arc-x/source-cards/source-cards';
import { Drawer, DrawerContent, useDrawerItem } from '../../../components/arc/drawer/drawer';
import { MessageWords } from '../../../components/personal/report-text';
import { TranscriptStream } from '../../../components/transcript';
import { fill } from '../../../lib/chat-strings';
import { formatCount, formatDuration } from '../../../lib/format';
import type { LinkRule } from '../../../lib/link-rule';
import { parseModelDisplay } from '../../../lib/model-display';
import type { RunDetail } from '../../../lib/personal/api';
import { useRun } from '../../../lib/personal/lists';
import { usePersonal } from '../../../lib/personal/state';
import { useTimes } from '../../../lib/personal/times';
import type { PersonalMessage, PersonalRun, RunText } from '../../../lib/personal/types';
import { shownEntry, wallOf } from '../../../lib/personal/wall-time';
import { LoadProblem } from '../live-list';
import { ACTIVITY } from './activity-strings';

const WORDS = ACTIVITY.steps;
/** What it wrote can quote a page, so nothing in it is a link: only the sources open one. */
const NO_LINKS: LinkRule = { mode: 'chat', hosts: new Set() };

function resultOf(run: Pick<PersonalRun, 'state' | 'result'>): string {
  if (run.result !== null) return ACTIVITY.results[run.result];
  if (run.state === 'running') return ACTIVITY.running;
  return run.state === 'waiting' ? ACTIVITY.waiting : ACTIVITY.results[run.state === 'failed' ? 'failed' : 'cancelled'];
}

function factsOf(run: PersonalRun): string {
  const facts: string[] = [];
  if (run.model !== null) facts.push(parseModelDisplay(run.model).name);
  if (run.tokens !== null) facts.push(fill(WORDS.tokens, { n: formatCount(run.tokens) }));
  if (run.startedAt !== null && run.endedAt !== null) {
    facts.push(fill(WORDS.took, { time: formatDuration(run.endedAt - run.startedAt) }));
  }
  return facts.join(' · ');
}

/** What it wrote: the words of its message, or those that it kept for the brief or for this page alone. */
function Wrote({ message, report, question }: RunText): ReactElement {
  return (
    <section className="grid min-w-0 gap-2" aria-label={WORDS.wrote}>
      <h3 className="m-0 text-strong font-medium">{WORDS.wrote}</h3>
      {message === '' ? null : <MessageWords text={message} />}
      {report === null ? null : <MessageWords text={report} />}
      {question === null ? null : <p className="text-strong font-medium">{question}</p>}
    </section>
  );
}

/** What the run told in its message. A reminder has the words of the user, and why a run failed stands above. */
function toldWords({ kind, result }: PersonalRun, told: PersonalMessage | null): RunText | null {
  if (told === null || result !== 'told' || kind === 'reminder') return null;
  const { text, points, report, question } = told;
  // The text of a brief only counts its points.
  return {
    message: points.length === 0 ? text : points.map((point) => `- ${point.text}`).join('\n'),
    report,
    question,
  };
}

function Steps({ run, message, output, entries }: RunDetail): ReactElement {
  const { zone } = useTimes();
  const facts = factsOf(run);
  const wrote = output ?? toldWords(run, message);
  const shown = useMemo(() => {
    const wall = wallOf(zone);
    return entries.map((entry) => shownEntry(entry, wall));
  }, [entries, zone]);
  return (
    <div className="grid gap-4">
      <div className="grid gap-1">
        {run.why === '' ? null : <p className="text-body">{run.why}</p>}
        {facts === '' ? null : <p className="text-caption text-secondary tabular-nums">{facts}</p>}
      </div>
      {wrote === null ? null : <Wrote {...wrote} />}
      <SourceCards sources={run.sources} />
      {entries.length === 0 ? (
        <p className="text-body text-secondary">{run.endedAt === null ? WORDS.notYet : WORDS.none}</p>
      ) : (
        <div className="-mx-3 grid min-w-0">
          <TranscriptStream
            sessionId={run.sessionId}
            entries={shown}
            live={run.state === 'running'}
            model={run.model}
            links={NO_LINKS}
            promptLabel={WORDS.prompt}
            isPersonal
          />
        </div>
      )}
    </div>
  );
}

function SheetBody({ runId }: { runId: string }): ReactElement {
  const live = useRun(runId);
  const running = usePersonal().state?.now.running ?? null;
  const step = running?.runId === runId ? running.step : null;
  const { reload } = live;
  // A run says its next step in the state alone, and its steps so far are read again then.
  const shownStep = useRef(step);
  useEffect(() => {
    if (step === null || step === shownStep.current) return;
    shownStep.current = step;
    reload();
  }, [step, reload]);
  if (live.data === null) {
    if (live.error !== null) return <LoadProblem live={live} title={WORDS.failed} />;
    return (
      <div className="grid gap-3" role="status" aria-label={WORDS.loading}>
        <Placeholder width="60%" />
        <Placeholder height="3rem" radius="control" />
        <Placeholder height="3rem" radius="control" />
        <Placeholder height="6rem" radius="control" />
      </div>
    );
  }
  return (
    <>
      <LoadProblem live={live} title={WORDS.failed} />
      <Steps {...live.data} />
    </>
  );
}

type Head = Pick<PersonalRun, 'title' | 'state' | 'result' | 'createdAt' | 'startedAt'>;
/** `title` alone: the rest of the head comes with the run. */
export type SheetRun = Pick<PersonalRun, 'id' | 'title'> & (Head | { state?: undefined });

export interface RunSheetProps {
  /** Null: closed. The same object while it is open. */
  run: SheetRun | null;
  onClose: () => void;
}

/** "What it did": one run step by step, read only. */
export function RunSheet({ run, onClose }: RunSheetProps): ReactElement {
  const shown = useDrawerItem(run);
  const read = useRun(shown?.id ?? null).data?.run;
  const head: Head | null = read ?? (shown?.state === undefined ? null : shown);
  const times = useTimes();
  // The page opens the sheet, so the sheet has no button of its own to give the focus back to.
  const opener = useRef<HTMLElement | null>(null);
  useLayoutEffect(() => {
    if (run !== null && document.activeElement instanceof HTMLElement) opener.current = document.activeElement;
  }, [run]);
  return (
    <Drawer open={run !== null} onOpenChange={(open) => (open ? undefined : onClose())}>
      {shown == null ? null : (
        <DrawerContent
          title={head?.title ?? shown.title}
          description={
            head === null ? undefined : `${resultOf(head)} · ${times.moment(head.startedAt ?? head.createdAt)}`
          }
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            opener.current?.focus({ preventScroll: true });
          }}
        >
          <SheetBody key={shown.id} runId={shown.id} />
        </DrawerContent>
      )}
    </Drawer>
  );
}
