/** Jobs as the user makes, changes and answers them, with all that goes with each change. */

import { isDeepStrictEqual } from 'node:util';

import { ApiError } from '../../api/errors.js';
import { scanAddresses } from '../../chat/agent/address-ledger.js';
import { whenAt } from '../day-words.js';
import { firstTime, isEveryDays, nextTimes, planProblem, planWords } from '../plan.js';
import type { JobPatch, JobRow, MonitorChecker, PersonalApi } from '../ports.js';
import { jobProblem } from '../route-input.js';
import {
  isAccountSource,
  type JobInput,
  type JobPreview,
  type MonitorTarget,
  type PersonalJob,
  type PersonalRun,
  PERSONAL_LIMITS,
  type Plan,
  type When,
} from '../types.js';
import type { PersonalCore, Room } from './core.js';
import type { EngineDesk } from './engine.js';
import { wireJob } from './rows.js';

const MINUTE_MS = 60_000;
const DAY_MS = 86_400_000;
const LIVE_STATES = ['on', 'paused', 'draft'] as const;
const SHOW_ENDED_MS = 7 * DAY_MS;
const ENDED_SHOWN = 100;
const ENDED_PAGE = 30;
const RUNS_SHOWN = 20;
const ADDRESSES_MAX = 100;

export const NO_JOB = 'It is not there any more.';
const NO_WEB = 'Web search is not set up, so this cannot read the web. Choose a provider on the Web Search page.';
export const NO_RUN = 'This is not kept any more.';

export class JobDesk {
  constructor(
    private readonly core: PersonalCore,
    private readonly engine: EngineDesk,
    private readonly checker: MonitorChecker,
    /** The user made a record by hand. */
    private readonly onMade: () => void,
    /** The session has text of somebody else. */
    private readonly hasRead: (sessionId: string) => boolean,
  ) {}

  // ---- Reading ---------------------------------------------------------------------------------------------------

  list(): PersonalJob[] {
    const { store } = this.core.live();
    const since = this.core.now() - SHOW_ENDED_MS;
    const ended = store.endedJobs(ENDED_SHOWN).filter((job) => job.updatedAt >= since);
    return this.wire([...store.jobs({ states: LIVE_STATES }), ...ended]);
  }

  ended(before?: string): ReturnType<PersonalApi['endedJobs']> {
    const rows = this.core.live().store.endedJobs(ENDED_PAGE + 1, before);
    return { jobs: this.wire(rows.slice(0, ENDED_PAGE)), hasMore: rows.length > ENDED_PAGE };
  }

  one(id: string): ReturnType<PersonalApi['job']> {
    return { job: this.wireOne(this.need(id)), runs: this.core.live().store.runsOf(id, RUNS_SHOWN) };
  }

  private need(id: string): JobRow {
    const job = this.core.live().store.job(id);
    if (job === null) throw ApiError.notFound(NO_JOB);
    return job;
  }

  private wire(rows: readonly JobRow[]): PersonalJob[] {
    const room = this.core.live();
    const open = new Map(room.store.openRuns().map((run) => [run.jobId, run]));
    const clock = this.core.clock();
    const day = this.core.day();
    return rows.map((job) =>
      wireJob(job, { ...room, clock, day, live: open.get(job.id) ?? null, isOfPage: (row) => this.isOfPage(row) }),
    );
  }

  /** The agent wrote it in a chat with text of somebody else, so its words can be from there. */
  isOfPage({ sessionId }: JobRow): boolean {
    return sessionId !== null && this.hasRead(sessionId);
  }

  private wireOne(job: JobRow): PersonalJob {
    return this.wire([job])[0]!;
  }

  // ---- Checks ----------------------------------------------------------------------------------------------------

  async preview(input: JobInput, jobId?: string): Promise<JobPreview> {
    const { now, zone } = this.core.clock();
    const plan = startingAt(input.plan, now);
    const wrong = planProblem({ ...input, plan }, now, zone);
    const isNow = input.plan.type === 'once' && input.plan.at === 0;
    return {
      when: isNow ? 'At once' : wrong === null ? planWords(plan, now, zone) : '',
      next:
        wrong !== null
          ? []
          : input.kind === 'task'
            ? [firstTime({ ...input, plan }, now, zone)!]
            : this.previewTimes({ ...input, plan }, jobId),
      problem: wrong ?? this.readsProblem(input) ?? (await this.targetProblem(input, this.targetBy(input, jobId))),
    };
  }

  /** A plan of whole days has its hour from the time the job has. */
  private previewTimes(input: JobInput, jobId?: string): number[] {
    const { now, zone } = this.core.clock();
    const job = this.core.live().store.job(jobId ?? '');
    if (job === null || input.kind === 'monitor' || !isEveryDays(input.plan)) return nextTimes(input.plan, now, zone);
    const first = firstTime({ ...input, state: job.state, nextAt: job.nextAt }, now, zone)!;
    return [first, ...nextTimes(input.plan, first, zone, 2)];
  }

  /** Whose target it is: one that the agent chose is the person's once they accepted it. */
  private targetBy({ target }: JobInput, jobId?: string): 'person' | 'agent' {
    const job = this.core.live().store.job(jobId ?? '');
    if (job === null || target === null) return 'person';
    const open = [job.state === 'draft' ? job.target : null, job.proposal?.input.target ?? null];
    return open.some((chosen) => chosen !== null && placeOf(chosen) === placeOf(target)) ? 'agent' : 'person';
  }

  /** A monitor looks without the web's rules too, so only its search needs a provider, and the checker says that. */
  private readsProblem({ kind, reads }: JobInput): string | null {
    if (isAccountSource(reads)) return this.core.sourceProblem(reads);
    return kind !== 'monitor' && reads === 'web' && this.core.deps.webRules() === null ? NO_WEB : null;
  }

  private async targetProblem({ target }: JobInput, by: 'person' | 'agent'): Promise<string | null> {
    return target === null ? null : this.checker.problem(target, by);
  }

  private refuse(problem: string | null): void {
    if (problem !== null) throw ApiError.unprocessable(problem);
  }

  private refusePlan(job: JobInput): void {
    const { now, zone } = this.core.clock();
    this.refuse(planProblem(job, now, zone));
  }

  /** One more job counts from now on. */
  private refuseFull(room: Room, kind: JobInput['kind']): void {
    const jobs = room.store.jobs({ states: LIVE_STATES });
    if (jobs.length >= PERSONAL_LIMITS.jobs) {
      throw ApiError.unprocessable(
        `There can be ${PERSONAL_LIMITS.jobs} routines, monitors, reminders and tasks in all. Stop or delete one first.`,
      );
    }
    if (kind === 'monitor' && jobs.filter((job) => job.kind === 'monitor').length >= PERSONAL_LIMITS.monitors) {
      throw ApiError.unprocessable(`There can be ${PERSONAL_LIMITS.monitors} monitors. Stop or delete one first.`);
    }
  }

  // ---- Making and changing ---------------------------------------------------------------------------------------

  async add(input: JobInput): Promise<PersonalJob> {
    const plan = startingAt(input.plan, this.core.now());
    const job = { ...input, plan };
    this.refuse(jobProblem(job));
    this.refuseFull(this.core.live(), job.kind);
    this.refuse((await this.preview(job, 'person')).problem);
    // The site took its time: the hour may have passed, and Personal may be off.
    const room = this.core.live();
    this.refusePlan(job);
    this.refuseFull(room, job.kind);
    const { now, zone } = this.core.clock();
    const made = room.store.addJob({
      ...job,
      state: 'on',
      by: 'person',
      quote: null,
      sessionId: null,
      nextAt: firstTime(job, now, zone),
      addresses: addressesIn(job.task),
    });
    this.onMade();
    room.clock.tick();
    return this.wireOne(room.store.job(made.id) ?? made);
  }

  async change(id: string, patch: Partial<JobInput>): Promise<PersonalJob> {
    const before = this.need(id);
    if (patch.kind !== undefined && patch.kind !== before.kind) {
      throw ApiError.unprocessable(`A ${before.kind} stays a ${before.kind}. Make a new one instead.`);
    }
    const plan = patch.plan === undefined ? undefined : startingAt(patch.plan, this.core.now());
    const change = changedFields(before, { ...patch, ...(plan === undefined ? {} : { plan }) });
    const wanted = { ...inputOf(before), ...change };
    this.refuse(jobProblem(wanted));
    if (change.plan !== undefined || change.target !== undefined) this.refusePlan(wanted);
    if (change.reads !== undefined) this.refuse(this.readsProblem(wanted));
    if (change.target !== undefined) this.refuse(await this.targetProblem(wanted, 'person'));
    // The agent can have changed it while the site answered.
    const job = this.need(id);
    this.refuse(jobProblem({ ...inputOf(job), ...change }));
    return this.wireOne(this.write(job, change, this.typedAddresses(job, change)));
  }

  /** What the person writes into a task is typed. An address that stood there before keeps its standing. */
  private typedAddresses(job: JobRow, change: Partial<JobInput>): string[] {
    if (change.task === undefined) return [];
    const old = new Set(addressesIn(job.task));
    return addressesIn(change.task).filter((address) => !old.has(address));
  }

  /** The new text of a job, with what a new plan or a new target brings. */
  private write(job: JobRow, change: Partial<JobInput>, typed: readonly string[], more: JobPatch = {}): JobRow {
    const room = this.core.live();
    if (Object.keys(change).length === 0 && Object.keys(more).length === 0) return job;
    const next = { ...job, ...change };
    const patch: JobPatch = { ...change, ...more };
    if (typed.length > 0) patch.addresses = [...new Set([...job.addresses, ...typed])].slice(-ADDRESSES_MAX);
    if (job.proposal !== null && more.proposal === undefined)
      patch.proposal = mergedProposal(job.proposal, change, next);
    if (job.state === 'on' && change.plan !== undefined) patch.nextAt = this.nextOf(next);
    if (change.target !== undefined) {
      Object.assign(patch, { fails: 0, problem: job.state === 'paused' ? job.problem : null });
      if (job.state === 'on') patch.nextAt = this.core.now();
    }
    const written = room.store.patchJob(job.id, patch);
    if (written === null) throw ApiError.notFound(NO_JOB);
    // Its look and its run are about the old target.
    if (change.target !== undefined) room.runner.dropJob(job.id, 'You changed what it watches.');
    room.clock.tick();
    return room.store.job(job.id) ?? written;
  }

  private nextOf(job: JobRow): number | null {
    const { now, zone } = this.core.clock();
    if (job.kind !== 'monitor' || job.plan.type !== 'every') return firstTime(job, now, zone);
    // After a failed look the old time stays: the site may have asked to wait.
    if (job.fails > 0 && job.nextAt !== null) return job.nextAt;
    return Math.max(now, (job.checkedAt ?? now) + job.plan.minutes * MINUTE_MS);
  }

  // ---- On, paused, ended -----------------------------------------------------------------------------------------

  setState(id: string, state: 'on' | 'paused' | 'ended', until?: When): PersonalJob {
    this.need(id);
    const { quiet } = this.core.saved.settings;
    return this.wireOne(
      this.changeState(id, state, until === undefined ? null : whenAt(until, this.core.clock(), quiet)),
    );
  }

  /** The one way to turn a job on, to pause it or to end it. `until`: only for `paused`. */
  changeState(id: string, state: 'on' | 'paused' | 'ended', until: number | null): JobRow {
    const job = this.need(id);
    if (state === 'on') return job.state === 'on' ? job : this.turnOn(job, {});
    if (state === 'paused') {
      if (job.state === 'draft') throw ApiError.unprocessable('It has not started yet, so there is nothing to pause.');
      if (job.state === 'ended') throw ApiError.unprocessable('It is over, so there is nothing to pause.');
      return this.halt(job, { state, pausedUntil: until, problem: null }, 'You paused it.');
    }
    if (job.state === 'ended') return job;
    return this.halt(job, { state, pausedUntil: null, nextAt: null, proposal: null }, 'You ended it.');
  }

  private halt(job: JobRow, patch: JobPatch, why: string): JobRow {
    const room = this.core.live();
    const written = room.store.patchJob(job.id, patch);
    if (written === null) throw ApiError.notFound(NO_JOB);
    room.runner.dropJob(job.id, why);
    room.clock.tick();
    return room.store.job(job.id) ?? written;
  }

  private turnOn(job: JobRow, change: Partial<JobInput>): JobRow {
    const room = this.core.live();
    const next = { ...job, ...change };
    // A reminder whose time came in the pause is told now, late.
    const isDue = job.state === 'paused' && job.kind === 'reminder' && next.plan.type === 'once';
    if (!isDue) this.refusePlan(next);
    if (job.state === 'ended') this.refuseFull(room, job.kind);
    const { now, zone } = this.core.clock();
    const nextAt = isDue && next.plan.type === 'once' ? next.plan.at : firstTime(next, now, zone);
    return this.write(job, change, [], { state: 'on', pausedUntil: null, nextAt, fails: 0, problem: null });
  }

  /** A draft: Turn on or Not now. A change of a job: Use this or Not now. */
  answer(id: string, accept: boolean, seen: number): PersonalJob {
    const job = this.need(id);
    const change = job.proposal === null ? {} : changedFields(job, job.proposal.input);
    // A second press, here or on another device.
    if (job.state !== 'draft' && job.proposal === null) return this.wireOne(job);
    if (!accept) {
      if (job.state === 'draft') return this.wireOne(this.changeState(id, 'ended', null));
      return this.wireOne(this.write(job, {}, [], { proposal: null }));
    }
    if (job.updatedAt !== seen) {
      throw ApiError.conflict('It changed in the meantime. Look at it once more.', 'personal-changed');
    }
    if (job.state === 'draft') return this.wireOne(this.turnOn(job, change));
    if (change.plan !== undefined || change.target !== undefined) this.refusePlan({ ...inputOf(job), ...change });
    return this.wireOne(this.write(job, change, [], { proposal: null }));
  }

  // ---- Delete and Run now ----------------------------------------------------------------------------------------

  delete(id: string): void {
    const room = this.core.live();
    if (!room.store.deleteJob(id)) throw ApiError.notFound(NO_JOB);
    room.runner.dropJob(id, 'You deleted it.');
  }

  restore(id: string): PersonalJob {
    const room = this.core.live();
    const job = room.store.restoreJob(id);
    if (job === null) throw ApiError.notFound(NO_JOB);
    room.clock.tick();
    return this.wireOne(room.store.job(id) ?? job);
  }

  runNow(id: string): PersonalRun {
    const job = this.need(id);
    if (job.state === 'draft') throw ApiError.unprocessable('Turn it on first.');
    // A question of the app itself holds the engine for a minute at most, and the user waits.
    this.engine.asker.yieldToUser();
    const run = this.core.live().runner.runNow(id);
    if (run === null) throw ApiError.notFound(NO_JOB);
    return run;
  }

  stopRun(id: string): PersonalRun {
    const run = this.core.live().runner.stopRun(id);
    if (run === null) throw ApiError.notFound(NO_RUN);
    return run;
  }
}

/** Where a monitor looks. What to look for there does not make the place another one. */
function placeOf(target: MonitorTarget): string {
  return target.type === 'search' ? target.query : target.type === 'folder' ? target.path : target.url;
}

/** A task that starts at once starts now: the plan keeps the moment for its words. */
function startingAt(plan: Plan, now: number): Plan {
  return plan.type === 'once' && plan.at === 0 ? { type: 'once', at: now } : plan;
}

function addressesIn(task: string): string[] {
  return [...new Set(scanAddresses(task))].slice(0, ADDRESSES_MAX);
}

export function inputOf(job: JobInput): JobInput {
  const { kind, title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight } = job;
  return { kind, title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight };
}

/** The fields of `wanted` that the job has in another way. */
function changedFields(job: JobInput, wanted: Partial<JobInput>): Partial<JobInput> {
  const now = inputOf(job);
  const fields = Object.entries(wanted).filter(
    ([field, value]) => value !== undefined && !isDeepStrictEqual(value, now[field as keyof JobInput]),
  );
  return Object.fromEntries(fields) as Partial<JobInput>;
}

/** The user changed the job by hand while a proposed change waits: accepting that one must not bring the old text back. */
function mergedProposal(
  proposal: NonNullable<JobRow['proposal']>,
  change: Partial<JobInput>,
  job: JobInput,
): JobRow['proposal'] {
  const input = { ...proposal.input, ...change };
  return isDeepStrictEqual(input, inputOf(job)) ? null : { ...proposal, input };
}
