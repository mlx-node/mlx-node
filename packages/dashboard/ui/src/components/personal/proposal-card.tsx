import { CalendarClock, CircleAlert } from 'lucide-react';
import { type ReactElement, useContext, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { personalProblem, previewJob } from '../../lib/personal/api';
import { jobList, useJob, useJobs, useSettings } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords, withDetail } from '../../lib/personal/problem-words';
import { useTimes } from '../../lib/personal/times';
import { personalCallOf } from '../../lib/personal/tools';
import type { JobInput, JobPreview, PersonalJob } from '../../lib/personal/types';
import { answerProposal, setJobState } from '../../lib/personal/writes';
import { jobAddress } from '../../pages/personal/addresses';
import { JobForm } from '../../pages/personal/routines/job-form';
import { keptForm } from '../../pages/personal/routines/kept-forms';
import { AgentPlan, type AgentPlanState, type AgentPlanWords } from '../arc-x/agent-plan/agent-plan';
import { EventRow } from '../arc-x/event-row/event-row';
import { NoticeLine } from '../arc-x/notice-line/notice-line';
import { Panel } from '../arc-x/panel/panel';
import { Placeholder } from '../arc-x/placeholder/placeholder';
import { Button } from '../arc/button/button';
import { ThreadConversationContext, type ToolEntry } from '../tool-rows';
import { planFacts } from './plan-facts';
import { NewestProposalsContext, placeName, type Proposal } from './proposals';
import { THREAD } from './thread-strings';

/** After the form closed no click counts on the card for this long. */
const NOT_TWICE_MS = 500;
const MINUTE_MS = 60_000;

/** The next times of a plan that waits, and what cannot work in it. Null until the host has said it. */
function usePreview(jobId: string, input: JobInput | null, version: string): JobPreview | null {
  const [seen, setSeen] = useState<{ version: string; preview: JobPreview } | null>(null);
  const isWanted = input !== null;
  useEffect(() => {
    if (!isWanted) return;
    const stop = new AbortController();
    // With the id the host looks at no address that the user has not seen yet.
    previewJob(input, stop.signal, jobId).then(
      (preview) => {
        if (!stop.signal.aborted) setSeen({ version, preview });
      },
      // Without it the card has no times; Turn on still says what is wrong.
      () => {},
    );
    return () => stop.abort();
    // `version` names the input: a list that loads again brings an equal one.
  }, [jobId, isWanted, version]);
  return isWanted && seen?.version === version ? seen.preview : null;
}

interface LatestJob {
  job: PersonalJob | null;
  isGone: boolean;
  /** Why there is no job to show, with the way to ask again. */
  failed: { error: Error; reload: () => void; isLoading: boolean } | null;
}

/** The job as it is now: from the list, else read alone. `answered`: what the last answer brought, until a list has it. */
function useLatestJob(id: string, answered: PersonalJob | null): LatestJob {
  const jobs = useJobs();
  const listed = jobs.data?.find((job) => job.id === id);
  const alone = useJob(jobs.data !== null && listed === undefined ? id : null);
  const read = listed ?? alone.data?.job ?? null;
  const [last, setLast] = useState(read);
  if (read !== null && read !== last) setLast(read);
  const isGone = listed === undefined && alone.error !== null && personalProblem(alone.error) === 'gone';
  const known = read ?? last;
  const isNewer = answered !== null && (known === null || answered.updatedAt > known.updatedAt);
  const job = isNewer ? answered : known;
  const { error, reload, isRefreshing } = jobs.data === null ? jobs : alone;
  return { job, isGone, failed: job !== null || error === null ? null : { error, reload, isLoading: isRefreshing } };
}

/** The end of a run and the end that it gives its job are written together. A later end is one by the user or the app. */
const SAME_WRITE_MS = 1_000;

/** Its last run told the user something, now or with the brief, and that was the end of the job. */
function didItsWork({ last, updatedAt }: PersonalJob): boolean {
  if (last === null || last.endedAt === null || (last.result !== 'told' && last.result !== 'brief')) return false;
  return Math.abs(updatedAt - last.endedAt) < SAME_WRITE_MS;
}

function stateOf(job: PersonalJob): AgentPlanState {
  if (job.state === 'draft' || job.proposal !== null) return 'waiting';
  if (job.state !== 'ended') return 'on';
  return didItsWork(job) ? 'done' : 'discarded';
}

function wordsOf(job: PersonalJob): Partial<AgentPlanWords> {
  const { plan } = THREAD;
  if (job.proposal !== null) {
    const kind = plan.change[job.kind];
    return { kinds: { routine: kind, monitor: kind, reminder: kind, task: kind }, turnOn: plan.use, notNow: plan.keep };
  }
  return {
    on: job.state === 'paused' ? plan.paused : plan.on,
    discarded: job.neverOn === true ? plan.notOn : plan.ended,
    undo: plan.turnOn,
  };
}

/**
 * A job that waits for the user: a new one with Turn on, or a change of one that is on, old and new, with Use this. Once
 * it is answered the card says how the job stands, wherever that was decided.
 */
export function ProposalCard({ jobId }: { jobId: string }): ReactElement {
  const navigate = useNavigate();
  const times = useTimes();
  const [answered, setAnswered] = useState<PersonalJob | null>(null);
  const [busy, setBusy] = useState<'turn-on' | 'not-now' | null>(null);
  const [error, setError] = useState<string | null>(null);
  /** Null until the job is there: a form that was left open is open again. */
  const [isEdited, setEdited] = useState<boolean | null>(null);
  const closedAt = useRef(-NOT_TWICE_MS);
  const rootRef = useRef<HTMLDivElement>(null);
  const { job, isGone, failed } = useLatestJob(jobId, answered);
  if (isEdited === null && job !== null) setEdited(keptForm(job) !== undefined);
  const isBriefOff = useSettings().data?.brief.on === false;
  const state = job === null ? null : stateOf(job);
  const input = job === null ? null : (job.proposal?.input ?? job);
  // Its time can pass while the card waits: then it is asked once more, and says so.
  const isPast =
    input !== null && input.kind === 'reminder' && input.plan.type === 'once' && input.plan.at <= times.now;
  const version = `${jobId} ${String(job?.updatedAt)} ${isPast}`;
  const preview = usePreview(jobId, state === 'waiting' ? input : null, version);

  if (isGone) {
    return (
      <EventRow icon={<CircleAlert size={14} strokeWidth={1.75} />} label={THREAD.plan.gone} text="" tone="neutral" />
    );
  }
  if (failed !== null) {
    return (
      <NoticeLine
        tone="warning"
        text={withDetail(THREAD.plan.failed, failed.error)}
        action={
          <Button type="button" size="sm" variant="ghost" loading={failed.isLoading} onClick={failed.reload}>
            {PERSONAL.load.again}
          </Button>
        }
        wrap
      />
    );
  }
  if (job === null || input === null || state === null) {
    return (
      <div aria-busy="true">
        <span className="sr-only">{THREAD.plan.loading}</span>
        <Placeholder height="9rem" radius="panel" />
      </div>
    );
  }

  const answer = (what: 'turn-on' | 'not-now', call: () => Promise<PersonalJob>): void => {
    if (busy !== null) return;
    setBusy(what);
    setError(null);
    call()
      .then(setAnswered, (reason: unknown) => {
        jobList.of(null).reload();
        setError(personalProblem(reason) === 'moved' ? THREAD.plan.moved : problemWords(reason));
      })
      .finally(() => setBusy(null));
  };

  const back = (saved?: PersonalJob): void => {
    if (saved !== undefined) setAnswered(saved);
    setEdited(false);
    closedAt.current = performance.now();
    // The form takes the focus away with it.
    requestAnimationFrame(() => rootRef.current?.focus({ preventScroll: true }));
  };

  if (isEdited === true && job.state === 'draft') {
    return (
      <Panel title={THREAD.plan.editing} headingLevel={3} overflow="visible">
        <JobForm job={job} onDone={back} onCancel={() => back()} />
      </Panel>
    );
  }

  // A monitor that was just turned on looks at once: a time that is now is no next one.
  const isAhead = job.nextAt !== null && job.nextAt - times.now >= MINUTE_MS;
  const ahead = state === 'waiting' ? (preview?.next ?? []) : isAhead ? [job.nextAt!] : [];
  return (
    <div
      ref={rootRef}
      tabIndex={-1}
      className="min-w-0"
      onClickCapture={(event) => {
        // "Turn on" comes where "Save" was: the second click of a double click is no yes. A key has no such second one.
        if (event.detail > 0 && performance.now() - closedAt.current < NOT_TWICE_MS) event.stopPropagation();
      }}
    >
      <AgentPlan
        kind={job.kind}
        {...planFacts(input, job.proposal?.when ?? job.when, isBriefOff)}
        // What comes once has its time in the plan already.
        next={input.plan.type === 'once' ? [] : ahead}
        was={job.proposal === null ? undefined : planFacts(job, job.when, isBriefOff)}
        timeText={times.moment}
        problem={preview?.problem ?? null}
        note={job.fromPage === true ? THREAD.plan.fromPage : null}
        state={state}
        busy={busy}
        error={error}
        words={wordsOf(job)}
        onTurnOn={() => answer('turn-on', () => answerProposal(job, true))}
        onNotNow={() => answer('not-now', () => answerProposal(job, false))}
        // A change is taken or left as a whole; its form is on the Routines page.
        onChange={job.state === 'draft' ? () => setEdited(true) : undefined}
        onOpen={() => void navigate(jobAddress(job.id))}
        onUndo={job.neverOn === true && !isPast ? () => answer('turn-on', () => setJobState(job.id, 'on')) : undefined}
      />
    </div>
  );
}

/** The card of a proposal at its place in the thread. When a later answer changed the job, only that card is whole. */
export function ThreadProposal({ entry, proposal }: { entry: ToolEntry; proposal: Proposal }): ReactElement {
  const sessionId = useContext(ThreadConversationContext) ?? '';
  const newest = useContext(NewestProposalsContext);
  const place = newest?.places.get(proposal.id);
  const own = placeName({ sessionId, callId: entry.id });
  if (newest === null || place === undefined || placeName(place) === own) {
    return (
      <div data-proposal={own} className="min-w-0">
        <ProposalCard jobId={proposal.id} />
      </div>
    );
  }
  const title = personalCallOf(entry)?.input.title;
  return (
    <EventRow
      icon={<CalendarClock size={14} strokeWidth={1.75} />}
      label={typeof title === 'string' && title !== '' ? title : PERSONAL.tools.draft[proposal.job]}
      text=""
      facts={[THREAD.plan.below]}
      action={
        <Button type="button" size="sm" variant="ghost" onClick={() => newest.onShow(place)}>
          {THREAD.plan.show}
        </Button>
      }
    />
  );
}
