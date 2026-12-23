/**
 * Lists and forms that write a time with this window's clock, for a user whose zone is another one: each moment moves
 * to the one at which this window shows what the user's clock shows. In the window's own zone nothing moves.
 */

import { offsetAt, zoneOf } from '../../../../src/personal/zone-time.js';
import type { TranscriptEntry } from '../types';
import type { PersonalJob, PersonalRun, Plan } from './types';

export interface Wall {
  isHere: boolean;
  /** The moment to draw. */
  shown: (at: number) => number;
  /** The real moment of one that was picked. */
  real: (shown: number) => number;
}

const HERE: Wall = { isHere: true, shown: (at) => at, real: (at) => at };

export function wallOf(zone: string, here: string = zoneOf(null)): Wall {
  if (zone === here) return HERE;
  const shown = (at: number): number => {
    const wall = at + offsetAt(at, zone);
    return wall - offsetAt(wall - offsetAt(at, here), here);
  };
  const real = (at: number): number => {
    const wall = at + offsetAt(at, here);
    return wall - offsetAt(wall - offsetAt(at, zone), zone);
  };
  return { isHere: false, shown, real };
}

/** `at` 0 is "at once" and no moment. */
export function movedPlan<P extends Plan>(plan: P, move: (at: number) => number): P {
  return plan.type === 'once' && plan.at !== 0 ? { ...plan, at: move(plan.at) } : plan;
}

const orNull = (at: number | null, move: (at: number) => number): number | null => (at === null ? null : move(at));

export function shownRun<R extends Pick<PersonalRun, 'createdAt' | 'startedAt' | 'endedAt'>>(run: R, wall: Wall): R {
  if (wall.isHere) return run;
  return {
    ...run,
    createdAt: wall.shown(run.createdAt),
    startedAt: orNull(run.startedAt, wall.shown),
    endedAt: orNull(run.endedAt, wall.shown),
  };
}

export function shownJob(job: PersonalJob, wall: Wall): PersonalJob {
  if (wall.isHere) return job;
  const { shown } = wall;
  return {
    ...job,
    plan: movedPlan(job.plan, shown),
    nextAt: orNull(job.nextAt, shown),
    pausedUntil: orNull(job.pausedUntil, shown),
    checkedAt: orNull(job.checkedAt, shown),
    changedAt: orNull(job.changedAt, shown),
    live: job.live === null ? null : shownRun(job.live, wall),
    last: job.last === null ? null : shownRun(job.last, wall),
    answers: job.answers.map((answer) => ({ ...answer, at: shown(answer.at) })),
    ticks: job.ticks.map((tick) => ({ ...tick, at: shown(tick.at) })),
  };
}

export function shownEntry(entry: TranscriptEntry, wall: Wall): TranscriptEntry {
  if (wall.isHere) return entry;
  const at = { ...entry, ts: wall.shown(entry.ts) };
  if ('endTs' in at && at.endTs !== undefined) at.endTs = wall.shown(at.endTs);
  return at;
}
