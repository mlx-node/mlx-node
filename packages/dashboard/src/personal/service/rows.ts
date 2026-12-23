/** The rows of the store as a client gets them. */

import type { DayClock } from '../day-words.js';
import { lastRead } from '../monitor/page.js';
import { planWords } from '../plan.js';
import type { JobRow, MessageRow } from '../ports.js';
import type { JobInput, PersonalJob, PersonalMessage, PersonalRun } from '../types.js';
import type { Room } from './core.js';

const ANSWERS_SHOWN = 5;
const TICKS_SHOWN = 14;
/** The newest finished run stands behind at most one that waits or runs, and those that were stopped with it. */
const LAST_RUNS = 5;

interface JobContext extends Pick<Room, 'store' | 'runner'> {
  clock: DayClock;
  /** The local date, for the looks of today. */
  day: string;
  live: PersonalRun | null;
  /** The chat it was made in had text of somebody else. */
  isOfPage: (job: JobRow) => boolean;
}

/** When a job comes, in words. A task on a card starts with the press, once the time it was made for has come. */
export function whenWords({ kind, state, neverOn, plan }: JobRow, { now, zone }: DayClock): string {
  const isDue = plan.type === 'once' && plan.at <= now;
  return kind === 'task' && isDue && (state === 'draft' || neverOn) ? 'At once' : planWords(plan, now, zone);
}

export function wireJob(job: JobRow, { store, runner, clock, day, live, isOfPage }: JobContext): PersonalJob {
  const { id, kind, title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight, proposal } = job;
  const when = (input: JobInput): string => planWords(input.plan, clock.now, clock.zone);
  const isFromPage = job.state === 'draft' ? isOfPage(job) : proposal?.fromPage === true;
  const read = target?.type === 'page' ? lastRead(target, job.seen) : null;
  return {
    id,
    kind,
    title,
    task,
    tellWhen,
    stopWhen,
    reads,
    delivery,
    plan,
    target,
    atNight,
    state: job.state,
    quote: job.quote,
    when: whenWords(job, clock),
    nextAt: job.state === 'on' ? job.nextAt : null,
    pausedUntil: job.pausedUntil,
    proposal: proposal === null ? null : { input: proposal.input, when: when(proposal.input), at: proposal.at },
    live,
    waiting: runner.waitReason(id),
    problem: job.problem,
    answers: job.answers.slice(-ANSWERS_SHOWN),
    by: job.by,
    createdAt: job.createdAt,
    updatedAt: job.updatedAt,
    checkedAt: job.checkedAt,
    changedAt: job.changedAt,
    looksToday: kind === 'monitor' ? store.looksOf(id, day) : 0,
    ...(read === null ? {} : { lastRead: read }),
    last: store.runsOf(id, LAST_RUNS).find((run) => run.endedAt !== null) ?? null,
    ticks: store.ticks(id).slice(-TICKS_SHOWN),
    neverOn: job.neverOn,
    ...(isFromPage ? { fromPage: true } : {}),
  };
}

export function wireMessage({ counts: _counts, notifiedAt: _notifiedAt, ...message }: MessageRow): PersonalMessage {
  return message;
}
