import { ChevronDown, ChevronUp } from 'lucide-react';
import { type ReactElement, type ReactNode, useEffect, useRef, useState } from 'react';

import { AgentRoutines, type AgentRoutinesProps } from '../../components/arc-x/agent-routines/agent-routines';
import { missingField } from '../../components/arc-x/agent-routines/routine-form';
import { NoticeLine } from '../../components/arc-x/notice-line/notice-line';
import { Button } from '../../components/arc/button/button';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import SegmentedControl from '../../components/arc/segmented-control/segmented-control';
import { useHomeDir } from '../../lib/home-dir';
import { personalProblem } from '../../lib/personal/api';
import { useEndedJobs, useJob, useJobs, useSettings } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemDetail } from '../../lib/personal/problem-words';
import { usePersonal } from '../../lib/personal/state';
import { useTimes } from '../../lib/personal/times';
import type { PersonalJob, PersonalRun } from '../../lib/personal/types';
import { shownJob, shownRun, wallOf } from '../../lib/personal/wall-time';
import { answerProposal, removeJob, runJob, setJobState, stopRun } from '../../lib/personal/writes';
import { isRemoteControlSession } from '../../lib/remote';
import { toast } from '../../lib/toast';
import { Page } from '../../shell/page';
import { useScrollRoot } from '../../shell/scroll-root';
import { RunSheet } from './activity/run-sheet';
import { PersonalBarActions } from './layout';
import { LiveList, LoadProblem, ShowMore } from './live-list';
import { JobForm } from './routines/job-form';
import { JobNotice } from './routines/job-notice';
import { useFormAgain } from './routines/kept-forms';
import { LastResult } from './routines/last-result';
import { FirstJobs, NewMenu } from './routines/new-job';
import { offerUndo, RemovedJobs } from './routines/removed-jobs';
import { ROUTINES_PAGE } from './routines/routines-strings';
import styles from './routines/routines.module.css';
import type { TemplateId } from './routines/templates';
import { JOB_FILTERS, type JobFilter, useJobsAddress } from './routines/use-address';
import { useArrival } from './routines/use-arrival';
import { useNewJob } from './routines/use-new-job';
import { StatusLine, statusOf } from './thread/status';

const { failed } = ROUTINES_PAGE;

async function act(title: string, call: () => Promise<unknown>): Promise<void> {
  try {
    await call();
  } catch (error) {
    toast.error(title, { description: problemDetail(error) });
  }
}

/** Those that ended come last, each group in the order the host gives. */
function sorted(jobs: readonly PersonalJob[]): PersonalJob[] {
  return [...jobs.filter((job) => job.state !== 'ended'), ...jobs.filter((job) => job.state === 'ended')];
}

/** Everything Personal does by itself: routines, monitors, reminders and tasks. */
export default function Routines(): ReactElement {
  const jobs = useJobs();
  const ended = useEndedJobs();
  const [{ filter, openId, isEdited }, show] = useJobsAddress();
  const detail = useJob(openId);
  const { state } = usePersonal();
  const isBriefOff = useSettings().data?.brief.on === false;
  const times = useTimes();
  const home = useHomeDir();
  const scrollRoot = useScrollRoot();
  const made = useNewJob();
  const arrival = useArrival(openId);
  const [run, setRun] = useState<PersonalRun | null>(null);
  const [isEndedShown, setEndedShown] = useState(false);
  const newButton = useRef<HTMLButtonElement>(null);

  const wall = wallOf(times.zone);
  const now = wall.shown(times.now);

  const listed = [...(jobs.data ?? [])];
  const older: PersonalJob[] = [];
  // A link can lead to one that ended long ago and is on none of the loaded pages.
  const linked = detail.data?.job;
  const isPast = jobs.data !== null && linked?.state === 'ended' && detail.error === null;
  for (const job of [...(ended.data?.rows ?? []), ...(isPast ? [linked] : [])]) {
    if ([...listed, ...older].some(({ id }) => id === job.id)) continue;
    // One that was just turned on again is in the list of the ended ones until they load again.
    if (job.state === 'ended') older.push(job);
    else listed.push(job);
  }
  const open = [...listed, ...older].find((job) => job.id === openId);
  const isMissing = jobs.data !== null && openId !== null && open === undefined && detail.error !== null;
  const isGone = isMissing && personalProblem(detail.error) === 'gone';

  const isOfKind = (job: PersonalJob): boolean => filter === 'all' || job.kind === filter;
  const main = sorted(listed.filter(isOfKind));
  const past = older.filter(isOfKind);
  const showsPast = isEndedShown || past.some((job) => job.id === openId);

  const showRow = (id: string | null, isForm = false): void => {
    arrival.byHand(id);
    show({ openId: id, isEdited: isForm });
  };
  // A form can be saved after the user went on: to another row, or away from here.
  const shownNow = useRef<{ openId: string | null; isEdited: boolean } | null>(null);
  useEffect(() => {
    shownNow.current = { openId, isEdited };
    return () => {
      shownNow.current = null;
    };
  }, [openId, isEdited]);
  useFormAgain({ openId, isEdited }, made.form === null ? jobs.data : null, (id) => showRow(id, true));
  const realOf = (id: string): PersonalJob => [...listed, ...older].find((job) => job.id === id)!;

  const turn = (id: string, on: boolean): void => {
    const job = realOf(id);
    // Nobody turns on what they have not seen: the row opens with the whole text and the question.
    if (on && job.state === 'draft' && openId !== id) return showRow(id);
    void act(on ? failed.on : failed.off, async () => {
      if (!on) await setJobState(id, 'paused');
      else if (job.state === 'draft') await answerProposal(job, true);
      else await setJobState(id, 'on');
      if (job.state === 'ended') arrival.arrive(id);
    });
  };
  const remove = (id: string): void => {
    const job = realOf(id);
    if (openId === id) showRow(null);
    void act(failed.remove, async () => {
      await removeJob(id);
      offerUndo(job);
    });
  };

  const runs = detail.data?.runs;
  // A failed run is no result: while its failure counts, the job shows it as its problem.
  const isResult = (item: PersonalRun | null): boolean => item?.messageId != null && item.result !== 'failed';
  const messageId =
    open === undefined || open.kind === 'reminder'
      ? null
      : ([open.last, ...(runs ?? [])].find(isResult)?.messageId ?? null);

  const list = {
    now,
    home,
    isBriefOff,
    openId,
    onOpenChange: (id) => showRow(id),
    runs: runs?.map((item) => shownRun(item, wall)),
    runsProblem:
      runs === undefined && detail.error !== null ? <LoadProblem live={detail} title={PERSONAL.load.routine} /> : null,
    report: messageId === null ? null : <LastResult key={messageId} messageId={messageId} />,
    notice:
      open !== undefined && (open.state === 'draft' || open.proposal !== null) ? (
        <JobNotice job={open} home={home} isBriefOff={isBriefOff} onAnswered={() => arrival.focus(open.id)} />
      ) : null,
    current: state?.now.running ?? null,
    pause: state?.isPaused ? { until: state.pausedUntil === null ? null : wall.shown(state.pausedUntil) } : null,
    onToggle: ({ id }, on) => turn(id, on),
    onPause: ({ id }, until) => void act(failed.pause, () => setJobState(id, 'paused', until ?? undefined)),
    onRun: ({ id }) => void act(failed.run, () => runJob(id)),
    onStop: (_, { id }) => void act(failed.stop, () => stopRun(id)),
    onEdit: ({ id }) => {
      showRow(id, true);
      arrival.makeRoom(id);
    },
    onDelete: ({ id }) => remove(id),
    onOpenRun: ({ id }) => setRun(runs?.find((item) => item.id === id) ?? open?.live ?? null),
    editing:
      isEdited && open !== undefined
        ? {
            id: open.id,
            form: (
              <JobForm
                key={open.id}
                job={open}
                onCancel={() => showRow(open.id)}
                onDone={({ id }) => {
                  if (shownNow.current?.openId !== id || !shownNow.current.isEdited) return;
                  showRow(id);
                  if (open.state === 'ended') arrival.arrive(id);
                }}
              />
            ),
          }
        : null,
  } satisfies Omit<AgentRoutinesProps<PersonalJob>, 'items'>;

  const newJob = (template: TemplateId | null): void => {
    made.open(template, filter === 'all' ? 'routine' : filter, now);
    // Its form is above the lists.
    scrollRoot?.scrollTo({ top: 0 });
  };
  // A run in progress shows in its row.
  const isRunning = state !== null && state.now.running !== null;
  const hasStatus = state !== null && !isRunning && statusOf(state, times) !== null;
  const composer = made.form;
  const template = composer?.template ?? null;

  let empty: ReactNode = null;
  if (listed.length === 0) empty = <FirstJobs onPick={newJob} />;
  else if (filter !== 'all') {
    const { new: label, ...words } = ROUTINES_PAGE.none[filter];
    empty = (
      <EmptyState
        {...words}
        action={
          <Button type="button" size="sm" variant="secondary" onClick={() => newJob(null)}>
            {label}
          </Button>
        }
      />
    );
  }

  return (
    <Page>
      <PersonalBarActions>
        <NewMenu buttonRef={newButton} disabled={jobs.data === null} onPick={newJob} />
      </PersonalBarActions>
      <div>
        <div className={styles.status} data-shown={hasStatus ? '' : undefined}>
          {isRunning ? null : <StatusLine />}
        </div>
        <div ref={arrival.root} className={styles.root}>
          {isGone ? (
            <NoticeLine
              tone="neutral"
              wrap
              text={ROUTINES_PAGE.gone}
              onClose={{ label: ROUTINES_PAGE.close, run: () => showRow(null) }}
            />
          ) : isMissing ? (
            <LoadProblem live={detail} title={PERSONAL.load.routine} />
          ) : null}
          <LiveList live={jobs} isEmpty={() => false} empty={PERSONAL.jobs.empty} failed={PERSONAL.load.routines}>
            {() => (
              <>
                {listed.length === 0 ? null : (
                  <SegmentedControl
                    label={ROUTINES_PAGE.filter}
                    className="justify-self-start"
                    options={JOB_FILTERS.map((value) => ({ value, label: ROUTINES_PAGE.filters[value] }))}
                    value={filter}
                    onValueChange={(value) => {
                      const next = value as JobFilter;
                      const stays = next === 'all' || open?.kind === next;
                      show({ filter: next, ...(stays ? {} : { openId: null, isEdited: false }) });
                    }}
                  />
                )}
                <AgentRoutines
                  {...list}
                  items={main.map((job) => shownJob(job, wall))}
                  notes={{
                    reminder: isRemoteControlSession() ? ROUTINES_PAGE.comesElsewhere : ROUTINES_PAGE.comes,
                  }}
                  composer={
                    composer === null ? null : (
                      <JobForm
                        key={`${made.host} ${template?.id ?? 'empty'}`}
                        job={null}
                        start={composer.start}
                        isTyped={composer.isTyped}
                        gap={template?.gap}
                        focus={template?.gap === undefined ? (missingField(composer.start) ?? undefined) : 'task'}
                        onDraft={made.onDraft}
                        onCancel={() => {
                          // What opened the form is gone: a row of the menu, or a card of the empty page.
                          newButton.current?.focus({ preventScroll: true });
                          made.close();
                        }}
                        onDone={(job) => {
                          made.saved(template?.id ?? null);
                          if (shownNow.current === null) return;
                          if (filter !== 'all' && filter !== job.kind) show({ filter: 'all' });
                          arrival.arrive(job.id);
                        }}
                      />
                    )
                  }
                  empty={empty}
                />
                {past.length === 0 && ended.data?.hasMore !== true ? null : (
                  <>
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      className="justify-self-center"
                      aria-expanded={showsPast}
                      onClick={() => {
                        setEndedShown(!showsPast);
                        if (showsPast && past.some((job) => job.id === openId)) showRow(null);
                      }}
                    >
                      {showsPast ? ROUTINES_PAGE.ended.hide : ROUTINES_PAGE.ended.show}
                      {showsPast ? (
                        <ChevronUp size={14} strokeWidth={1.75} aria-hidden="true" />
                      ) : (
                        <ChevronDown size={14} strokeWidth={1.75} aria-hidden="true" />
                      )}
                    </Button>
                    {showsPast ? (
                      <>
                        <LoadProblem live={ended} title={PERSONAL.load.routines} />
                        <AgentRoutines
                          {...list}
                          title={ROUTINES_PAGE.ended.title}
                          items={past.map((job) => shownJob(job, wall))}
                          empty={<p className="text-body text-secondary">{ROUTINES_PAGE.ended.noneOfKind}</p>}
                        />
                        <ShowMore live={ended} />
                      </>
                    ) : null}
                  </>
                )}
              </>
            )}
          </LiveList>
        </div>
      </div>
      <RunSheet run={run} onClose={() => setRun(null)} />
      <RemovedJobs />
    </Page>
  );
}
