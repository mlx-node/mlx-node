import { type ReactElement, useEffect, useLayoutEffect, useMemo, useRef } from 'react';

import { Placeholder } from '../../../components/arc-x/placeholder/placeholder';
import { SourceCards } from '../../../components/arc-x/source-cards/source-cards';
import { Drawer, DrawerContent, useDrawerItem } from '../../../components/arc/drawer/drawer';
import { TranscriptStream } from '../../../components/transcript';
import { fill } from '../../../lib/chat-strings';
import { formatCount, formatDuration } from '../../../lib/format';
import type { LinkRule } from '../../../lib/link-rule';
import { parseModelDisplay } from '../../../lib/model-display';
import type { RunDetail } from '../../../lib/personal/api';
import { useRun } from '../../../lib/personal/lists';
import { usePersonal } from '../../../lib/personal/state';
import { useTimes } from '../../../lib/personal/times';
import type { PersonalRun } from '../../../lib/personal/types';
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

function Steps({ run, entries }: Pick<RunDetail, 'run' | 'entries'>): ReactElement {
  const { zone } = useTimes();
  const facts = factsOf(run);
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
    if (live.error !== null) return <LoadProblem live={live} />;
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
      <LoadProblem live={live} />
      <Steps run={live.data.run} entries={live.data.entries} />
    </>
  );
}

export type SheetRun = Pick<PersonalRun, 'id' | 'title' | 'state' | 'result' | 'createdAt' | 'startedAt'>;

export interface RunSheetProps {
  /** Null: closed. The same object while it is open. */
  run: SheetRun | null;
  onClose: () => void;
}

/** "What it did": one run step by step, read only. */
export function RunSheet({ run, onClose }: RunSheetProps): ReactElement {
  const shown = useDrawerItem(run);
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
          title={shown.title}
          description={`${resultOf(shown)} · ${times.moment(shown.startedAt ?? shown.createdAt)}`}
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
