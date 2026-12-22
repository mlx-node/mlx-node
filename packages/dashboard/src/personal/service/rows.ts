/** The rows of the store as a client gets them. */

import type { DayClock } from '../day-words.js';
import { planWords } from '../plan.js';
import type { JobRow, MessageRow } from '../ports.js';
import type { PersonalJob, PersonalMessage, PersonalRun } from '../types.js';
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
}

export function wireJob(job: JobRow, { store, runner, clock, day, live }: JobContext): PersonalJob {
  const words = (plan: PersonalJob['plan']): string => planWords(plan, clock.now, clock.zone);
  const { id, kind, title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight, proposal } = job;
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
    when: words(plan),
    nextAt: job.state === 'on' ? job.nextAt : null,
    pausedUntil: job.pausedUntil,
    proposal: proposal === null ? null : { ...proposal, when: words(proposal.input.plan) },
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
    last: store.runsOf(id, LAST_RUNS).find((run) => run.endedAt !== null) ?? null,
    ticks: store.ticks(id).slice(-TICKS_SHOWN),
    neverOn: job.neverOn,
  };
}

export function wireMessage({ counts: _counts, notifiedAt: _notifiedAt, ...message }: MessageRow): PersonalMessage {
  return message;
}
