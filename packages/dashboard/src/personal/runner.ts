/**
 * Background runs, one at a time: which one is next, whether it may start, what it is told, and what its end means. The
 * user comes first: a run gives way and waits again in its own place. Everything it was meant to do is in the store, so
 * a run cut by a crash starts again.
 */

import { awakeTimer } from './awake-timer.js';
import { BRIEF_LATE_MAX_MS, briefData, collectBrief, type BriefLine } from './brief.js';
import { clockLines } from './day-words.js';
import { tellsAlways, type GateInput } from './gate.js';
import { inParts, NO_DATA, toldLastTime } from './job-data.js';
import { firstJsonObject } from './json-text.js';
import { Looks } from './looks.js';
import { hadSealedRun, isSealedJob, mark } from './marks.js';
import { NO_PROVIDER } from './monitor/search.js';
import {
  BRIEF_POINTS,
  firstSources,
  readBriefOutput,
  readRunOutput,
  readRunText,
  sourcesAbout,
  type OutputContext,
} from './output.js';
import { ROUTINE_LATE_MAX_MS } from './plan.js';
import type {
  HostRunEnd,
  HostRunInput,
  JobRow,
  MonitorChecker,
  PersonalNotices,
  PersonalStore,
  RunDataSource,
  RunGate,
  RunHost,
} from './ports.js';
import { ASK_AGAIN, BRIEF_SCHEMA, briefTask, MONITOR_TASK, RUN_SCHEMA, runMessage, runSystem } from './prompts.js';
import { plannedAt, RunEnds } from './run-end.js';
import {
  type AccountSource,
  isAccountSource,
  isJobReads,
  type JobReads,
  type PersonalNow,
  type PersonalRun,
  type PersonalSettings,
  type PersonalSource,
  type WaitReason,
} from './types.js';
import { dateIn, dayLabel, momentLabel } from './zone-time.js';

const MINUTE_MS = 60_000;
export const RUN_LIMITS = { turns: 12, ms: 15 * MINUTE_MS } as const;
export const TASK_LIMITS = { turns: 30, ms: 15 * MINUTE_MS } as const;
/** A run whose session could not start tries again after these waits, then it has failed. */
const RETRY_MS = [MINUTE_MS, 5 * MINUTE_MS, 15 * MINUTE_MS];
/**
 * The host ends a run itself: 10 minutes for its start, then its own limit, then 3 minutes for a last answer. This long
 * after the limit nobody answers.
 */
const HOST_LATE_MS = 15 * MINUTE_MS;
/** The host lets go of a run that was stopped long before this. */
const STOP_MAX_MS = MINUTE_MS;
/** A brief waits this long for the engine, then the app writes it. */
const BRIEF_WAIT_MS = 15 * MINUTE_MS;
const RULES_MAX = 30;
/** Sources of a message when the model named none. */
const SOURCES_SHOWN = 3;
/** Pages the Activity page shows for a run whose result names none. */
const SOURCES_KEPT = 8;
/**
 * A busy engine is often free in a moment: a key was pressed, an answer ended just now. A run that waits looks again
 * this often and so many times, then only with each tick of the clock.
 */
const SOON_MS = 2_000;
const SOON_LOOKS = 15;

export interface RunnerOptions {
  store: PersonalStore;
  host: RunHost;
  checker: MonitorChecker;
  notices: PersonalNotices;
  settings: () => PersonalSettings;
  /** Whether a run may start now, and on which model. `mayUseBattery`: the setting allows it, or the user asked. */
  mayRun: (options: { mayUseBattery: boolean }) => Promise<RunGate>;
  /** The web rules of Chat; null when no search provider is set. A run has words of its own for the web. */
  webRules: () => string | null;
  /** Why no run can read this account now, as a sentence for the user; null when it can. */
  sourceProblem?: (source: AccountSource) => string | null;
  /** Personal is paused: routines, monitors and the brief wait. Reminders, tasks and Run now do not. */
  isPaused: () => boolean;
  now: () => number;
  /** Keys of the app that no text may hold. */
  secrets?: () => readonly string[];
  /** The language of the computer, as a tag. */
  locale?: () => string;
  /** What runs, or why something waits, may have changed. */
  onMove?: () => void;
  /** A step failed by an error of the app. Holds no text of the user. */
  onFault?: (where: string) => void;
}

/** Why the app stopped a run. */
type Stop =
  /** Its end counts no more: the user stopped it, its job is gone or paused, or Personal went off. */
  { by: 'person'; why: string } | { by: 'user-first' | 'pause' | 'quit' };

interface LiveRun {
  run: PersonalRun;
  job: JobRow | null;
  controller: AbortController;
  stop: Stop | null;
  startedAt: number;
  step: string;
  sessionId: string | null;
  sources: PersonalSource[];
  /** The lines a brief picks from. */
  lines: BriefLine[];
  /** What `job_data` answers, in parts. */
  data: string[];
  /** The run called `job_data`. */
  asked: boolean;
  done: Promise<void>;
}

export class Runner implements RunDataSource {
  readonly ends: RunEnds;
  readonly looks: Looks;
  private readonly store: PersonalStore;
  private live: LiveRun | null = null;
  private isAsking = false;
  private isStale = false;
  private isOpen = false;
  private blocked: WaitReason | null = null;
  private soon: NodeJS.Timeout | undefined;
  private looksLeft = 0;
  private readonly retries = new Map<string, { tries: number; at: number }>();
  /** Runs that waited when the user pressed Run now. */
  private readonly pressed = new Set<string>();
  /** Runs that ended, and the store could not take their end yet. */
  private readonly owed = new Map<string, () => void>();
  /** Runs that the app ended under. Null until the store has told of them. */
  private cut: Set<string> | null = null;
  /** Nothing more comes of these runs, whatever the store still lists. */
  private readonly over = new Set<string>();

  constructor(private readonly options: RunnerOptions) {
    const { store, notices, settings, now, checker } = options;
    this.store = store;
    this.ends = new RunEnds({ store, notices, settings, now });
    this.looks = new Looks({
      store,
      checker,
      ends: this.ends,
      secrets: () => this.secrets(),
      onDone: () => {
        this.pump();
        this.moved();
      },
      onFault: (where) => this.fault(where),
    });
  }

  // ---- Start and stop --------------------------------------------------------------------------------------------

  /** At the app's start, and when Personal is turned on. A run that the app ended under waits again, once. */
  open(): void {
    if (this.isOpen) return;
    this.isOpen = true;
    this.cut = null;
    this.looks.open();
    this.attempt('open', () => this.mend());
    this.attempt('open', () => this.ends.send());
    this.attempt('open', () => this.pump());
  }

  /**
   * With each tick: a run that is at work only in the store waits again, and one that lost its look gets another. An
   * error of the store left them behind, or the end of the app did.
   */
  mend(): void {
    if (!this.isOpen) return;
    const left = this.store.openRuns().filter((run) => !this.isInHand(run.id));
    this.cut ??= new Set(left.filter((run) => run.state === 'running').map((run) => run.id));
    for (const run of left) this.attempt('mend', () => this.goAgain(run));
  }

  /** Somebody here still ends it. */
  private isInHand(runId: string): boolean {
    return this.live?.run.id === runId || this.owed.has(runId) || this.over.has(runId);
  }

  private goAgain(run: PersonalRun): void {
    if (run.state === 'running') {
      // A reminder has no agent that could end the app: when its end was not written, it is told again.
      const isCut = run.kind !== 'reminder' && this.cut?.has(run.id) === true;
      const waits = this.store.requeueRun(run.id, isCut);
      this.cut?.delete(run.id);
      if (waits === null) return this.ends.lost(run);
    }
    this.lookFor(run);
  }

  /** For quit: the run keeps its place and starts again with the app. The store may close after it. */
  async close(): Promise<void> {
    this.isOpen = false;
    clearTimeout(this.soon);
    this.stopLive({ by: 'quit' });
    await Promise.all([this.live?.done, this.looks.close()]);
    this.payOwed();
  }

  /** Personal goes off: nothing that waits comes later. */
  async off(): Promise<void> {
    const why = 'Personal was turned off.';
    this.isOpen = false;
    clearTimeout(this.soon);
    this.payOwed();
    this.attempt('off', () => {
      const tasks = this.store.openRuns().filter((run) => run.kind === 'task' && !this.over.has(run.id));
      this.ends.keepDropped(tasks);
    });
    this.stopLive({ by: 'person', why });
    await Promise.all([this.live?.done, this.looks.close()]);
    for (const run of this.store.openRuns()) this.attempt('off', () => this.ends.cancel(run, why));
    this.forgetWaiting();
    this.moved();
  }

  private forgetWaiting(): void {
    this.blocked = null;
    this.retries.clear();
    this.pressed.clear();
    this.owed.clear();
    this.over.clear();
  }

  /** Pause: the run of a routine, a monitor or the brief waits again. A task and Run now go on. */
  pause(): void {
    if (this.live !== null && !this.isAsked(this.live.run)) this.stopLive({ by: 'pause' });
    this.moved();
  }

  /** The user started a turn and the engine has no place for both. */
  giveWay(): void {
    this.stopLive({ by: 'user-first' });
  }

  /** The user needs the agent that the run is on. Resolves once the run let go of it. */
  async makeWay(): Promise<void> {
    this.giveWay();
    await this.live?.done;
  }

  /** The job was deleted, paused or ended: what it has at work stops. */
  dropJob(jobId: string, why = 'It was stopped.'): void {
    this.looks.drop(jobId);
    for (const run of this.store.openRuns()) {
      if (run.jobId === jobId && run.id !== this.live?.run.id) this.cancel(run, why);
    }
    if (this.live?.run.jobId === jobId) this.stopLive({ by: 'person', why });
    this.ends.dropSeen(jobId);
    this.moved();
  }

  /** The user's Stop. */
  stopRun(runId: string): PersonalRun | null {
    const run = this.store.run(runId);
    if (run === null || run.endedAt !== null) return run;
    this.ends.passOver(run);
    if (this.live?.run.id === runId) this.stopLive({ by: 'person', why: 'You stopped it.' });
    else {
      this.looks.dropRun(runId);
      this.cancel(run, 'You stopped it.');
      this.moved();
    }
    return this.store.run(runId);
  }

  /** Ends a run that is not at work here. */
  private cancel(run: PersonalRun, why: string): void {
    this.ends.cancel(run, why);
    this.owed.delete(run.id);
    this.over.add(run.id);
  }

  private stopLive(stop: Stop): void {
    if (this.live === null) return;
    // A run that was to wait again does not come back once the user stopped it.
    if (this.live.stop === null || stop.by === 'person') this.live.stop = stop;
    this.live.controller.abort();
  }

  /**
   * Run now. The run of this job that waits or runs already answers it, before all others. Null when the job is gone.
   */
  runNow(jobId: string): PersonalRun | null {
    const job = this.store.job(jobId);
    if (job === null) return null;
    const open = this.store.openRuns().find((run) => run.jobId === jobId && !this.isStopping(run.id));
    if (open !== undefined) {
      this.pressed.add(open.id);
      // It may have waited to try again.
      this.retries.delete(open.id);
      this.pump();
      return open;
    }
    const now = this.options.now();
    const run = this.store.claimRun(
      {
        jobId,
        kind: job.kind,
        title: job.title,
        cause: 'person',
        slot: `by-hand:${now}`,
        at: now,
        input: null,
        sources: [],
      },
      // Its one run is this one.
      job.kind === 'task' ? { nextAt: null } : undefined,
    );
    if (run === null) return null;
    this.lookFor(run);
    this.pump();
    return this.store.run(run.id) ?? run;
  }

  /** The user stopped it, and the agent has not let go of it yet: no result comes of it. */
  private isStopping(runId: string): boolean {
    return this.live?.run.id === runId && this.live.stop?.by === 'person';
  }

  /** A monitor that the user runs looks first; its run starts with what the look saw. */
  private lookFor(run: PersonalRun): void {
    if (this.needsLook(run)) this.looks.look(run.jobId!, run.id);
  }

  private needsLook(run: PersonalRun): boolean {
    return run.kind === 'monitor' && run.jobId !== null && this.store.runInput(run.id)?.input === null;
  }

  // ---- What the app shows ----------------------------------------------------------------------------------------

  running(): PersonalNow['running'] {
    if (this.live === null) return null;
    const { run, startedAt, step } = this.live;
    return { runId: run.id, jobId: run.jobId, kind: run.kind, title: run.title, startedAt, step };
  }

  /** How many runs wait, and for what. Null when nothing waits, or only for the run before it. */
  waiting(): PersonalNow['waiting'] {
    const waits = this.store.openRuns().filter((run) => run.state === 'waiting' && this.isAllowed(run));
    const count = this.blocked === null ? waits.filter((run) => this.isHeldBack(run.id)).length : waits.length;
    return count === 0 ? null : { count, why: this.blocked ?? 'retry' };
  }

  waitReason(jobId: string): WaitReason | null {
    const run = this.store.openRuns().find((open) => open.jobId === jobId && open.state === 'waiting');
    const isRetry = run !== undefined && this.isAllowed(run) && this.isHeldBack(run.id);
    return this.looks.waitReason(jobId) ?? (run === undefined ? null : isRetry ? 'retry' : this.blocked);
  }

  /** What `job_data` answers in this run. */
  jobData(runId: string, part: number): { text: string; part: number; parts: number } | null {
    const { live } = this;
    const text = live?.run.id === runId ? live.data[part - 1] : undefined;
    if (live === null || text === undefined) return null;
    live.asked = true;
    return { text, part, parts: live.data.length };
  }

  /** One of these jobs still looks, waits or runs: the brief waits for its result. */
  isBusyWith(jobIds: ReadonlySet<string>): boolean {
    return (
      this.looks.isLooking(jobIds) || this.store.openRuns().some((run) => run.jobId !== null && jobIds.has(run.jobId))
    );
  }

  // ---- The next run ----------------------------------------------------------------------------------------------

  /** Starts what can start. Call it after each claim, when the user's work ends, and with each tick. */
  pump(): void {
    if (!this.isOpen) return;
    this.payOwed();
    this.tellReminders();
    if (this.live !== null) return;
    if (this.isAsking) {
      this.isStale = true;
      return;
    }
    const run = this.nextRun();
    if (run === null) return this.block(null);
    this.isAsking = true;
    this.isStale = false;
    void this.tryStart(run)
      .catch(() => this.fault('run'))
      .finally(() => {
        this.isAsking = false;
        if (this.isStale) this.pump();
      });
  }

  /** The user's work has ended. What the engine told last can still name it for a moment. */
  freed(): void {
    this.looksLeft = SOON_LOOKS;
    this.pump();
  }

  private lookSoon(): void {
    if (this.looksLeft === 0) return;
    this.looksLeft--;
    clearTimeout(this.soon);
    this.soon = setTimeout(() => this.attempt('run', () => this.pump()), SOON_MS).unref();
  }

  private tellReminders(): void {
    const due = this.store.openRuns().filter((run) => run.kind === 'reminder' && !this.over.has(run.id));
    for (const run of due) {
      try {
        this.ends.remind(run);
        this.over.add(run.id);
      } catch {
        // It stays due: the next tick tries again.
        this.fault('reminder');
      }
    }
    // The end of a run or of a look comes here too, and has nobody to take an error.
    if (due.length > 0) this.attempt('reminder', () => this.ends.send());
  }

  private isAsked(run: PersonalRun): boolean {
    return run.kind === 'task' || run.cause === 'person' || this.pressed.has(run.id);
  }

  private isAllowed(run: PersonalRun): boolean {
    return this.isAsked(run) || !this.options.isPaused();
  }

  /** Tasks and Run now come first, then the brief, then the oldest. */
  private nextRun(): PersonalRun | null {
    const rank = (run: PersonalRun): number => (this.isAsked(run) ? 0 : run.kind === 'brief' ? 1 : 2);
    const ready = this.readyRuns().sort((a, b) => rank(a) - rank(b) || a.createdAt - b.createdAt);
    return ready.find((run) => !this.needsLook(run)) ?? null;
  }

  /** Not a reminder, which needs no model, and not a run whose end the store could not take yet. */
  private readyRuns(): PersonalRun[] {
    return this.store
      .openRuns()
      .filter((run) => run.state === 'waiting' && run.kind !== 'tidy' && run.kind !== 'reminder')
      .filter((run) => !this.over.has(run.id) && !this.owed.has(run.id))
      .filter((run) => this.isAllowed(run) && !this.isHeldBack(run.id));
  }

  /** It could not start and tries again later. A time further ahead than that is from before the clock was put right. */
  private isHeldBack(runId: string): boolean {
    const wait = (this.retries.get(runId)?.at ?? 0) - this.options.now();
    return wait > 0 && wait <= RETRY_MS.at(-1)!;
  }

  private async tryStart(run: PersonalRun): Promise<void> {
    const job = run.jobId === null ? null : this.store.job(run.jobId);
    if (run.kind !== 'brief' && job === null) return this.leave(run, 'It was deleted.');
    if (this.isTooLate(run)) return this.leaveLate(run);
    const lines = run.kind === 'brief' ? collectBrief(this.store, this.ends.clock()) : [];
    if (run.kind === 'brief' && lines.length <= BRIEF_POINTS) return this.writeBrief(run, lines);
    const cannotRead = job === null ? null : this.readsProblem(job);
    if (cannotRead !== null) {
      this.ends.finish(run, { ok: false, why: cannotRead });
      this.ends.send();
      return this.goOn(run);
    }
    const gate = await this.options.mayRun({ mayUseBattery: this.options.settings().onBattery || this.isAsked(run) });
    if (!this.isOpen) return;
    // The user may have stopped, paused or deleted it during the question.
    const isStill = this.store.run(run.id)?.state === 'waiting' && !this.over.has(run.id) && this.isAllowed(run);
    if (!isStill) return this.goOn();
    if (gate.free) return this.start(run, job, lines, gate);
    // Also behind a task: a brief that needs no engine does not wait for one.
    const brief = this.readyRuns().find((ready) => ready.kind === 'brief');
    if (brief !== undefined && this.briefWithout(brief, gate.why)) return;
    this.block(gate.why);
    if (gate.why === 'busy') this.lookSoon();
  }

  /** Why this run cannot read what its job is for: it has failed, and it never starts with something else instead. */
  private readsProblem({ kind, reads }: JobRow): string | null {
    // A newer version of the app wrote it. What it means is not known here, so it is no run without access either.
    if (!isJobReads(reads) || (kind === 'monitor' && isAccountSource(reads))) return UNKNOWN_READS;
    if (isAccountSource(reads)) return this.options.sourceProblem?.(reads) ?? null;
    return reads === 'web' && kind !== 'monitor' && this.options.webRules() === null ? NO_PROVIDER : null;
  }

  /** The engine is not free: the app writes a short brief, and one that waited too long. False: it waits on. */
  private briefWithout(run: PersonalRun, why: WaitReason): boolean {
    if (this.isTooLate(run)) {
      this.leaveLate(run);
      return true;
    }
    const lines = collectBrief(this.store, this.ends.clock());
    if (lines.length > BRIEF_POINTS && !this.isTooLongFor(run, why)) return false;
    this.writeBrief(run, lines);
    return true;
  }

  /** Nobody wants the morning brief at noon: without an engine soon, the app picks. */
  private isTooLongFor(run: PersonalRun, why: WaitReason): boolean {
    const isShort = why === 'busy' || why === 'memory';
    return !isShort || this.options.now() - run.createdAt >= BRIEF_WAIT_MS;
  }

  private writeBrief(run: PersonalRun, lines: readonly BriefLine[]): void {
    this.ends.brief(run, lines, null);
    this.ends.send();
    this.goOn(run);
  }

  private leaveLate(run: PersonalRun): void {
    this.leave(run, 'Its time was too long ago.', 'missed');
  }

  private leave(run: PersonalRun, why: string, result?: 'missed'): void {
    this.ends.cancel(run, why, result);
    this.goOn(run);
  }

  /** It waited for the engine, or for the app to start again, longer than its result is worth. */
  private isTooLate(run: PersonalRun): boolean {
    const slot = this.store.runInput(run.id)?.slot ?? '';
    if (this.isAsked(run)) return false;
    // The clock left it out, and the store did not take its end.
    if (slot.startsWith('missed:')) return true;
    const planned = plannedAt(slot);
    if (planned === null) return false;
    return this.options.now() - planned > (run.kind === 'brief' ? BRIEF_LATE_MAX_MS : ROUTINE_LATE_MAX_MS);
  }

  /** The next run has its turn. */
  private goOn(over?: PersonalRun): void {
    if (over !== undefined) this.over.add(over.id);
    this.isStale = true;
    this.moved();
  }

  private block(why: WaitReason | null): void {
    if (this.blocked === why) return;
    this.blocked = why;
    this.looksLeft = SOON_LOOKS;
    this.moved();
  }

  // ---- One run ---------------------------------------------------------------------------------------------------

  private start(
    run: PersonalRun,
    job: JobRow | null,
    lines: BriefLine[],
    { modelId, loads }: Extract<RunGate, { free: true }>,
  ): void {
    this.block(null);
    // First: when the store does not take the mark, the run does not start.
    if (job !== null && this.isOfAccount(job)) mark(this.store, 'runs.sealed', run.id);
    const clock = this.ends.clock();
    const input = this.store.runInput(run.id);
    const data = job === null ? briefData(lines, clock.zone) : this.dataOf(job, input?.input ?? null);
    if (job === null) this.store.replaceInput(run.id, data, []);
    const live: LiveRun = {
      run,
      job,
      controller: new AbortController(),
      stop: null,
      startedAt: clock.now,
      step: loads ? LOADS : STARTS,
      sessionId: null,
      sources: input?.sources ?? [],
      lines,
      data: inParts(data),
      asked: false,
      done: Promise.resolve(),
    };
    const hostInput = this.hostInput(live, input?.slot ?? '', modelId);
    this.live = live;
    live.done = this.work(live, hostInput).finally(() => {
      this.moved();
      this.pump();
    });
    this.moved();
  }

  /** It reads an account, or it hears of one: from the words of its job, or from what the job told before. */
  private isOfAccount(job: JobRow): boolean {
    if (isAccountSource(job.reads)) return true;
    return job.reads !== 'web' && (isSealedJob(this.store, job.id) || hadSealedRun(this.store, job.id));
  }

  private dataOf(job: JobRow, input: string | null): string {
    return `${input ?? NO_DATA}\n\n${toldLastTime(this.ends.lastTold(job.id), this.ends.clock())}`;
  }

  private async work(live: LiveRun, input: HostRunInput): Promise<void> {
    const end = await this.endOf(live, input);
    this.live = null;
    this.end(live, end);
  }

  /** The host's answer. One that never comes, or not after a stop, must not hold up every other run. */
  private async endOf(live: LiveRun, input: HostRunInput): Promise<HostRunEnd> {
    const { controller } = live;
    const timers: Array<() => void> = [];
    const silence = new Promise<string>((resolve) => {
      const wait = (ms: number, error: string): void => {
        const over = (): void => {
          resolve(error);
          // It gets nothing more, also when it only took very long.
          controller.abort();
        };
        timers.push(awakeTimer(ms, over));
      };
      controller.signal.addEventListener('abort', () => wait(STOP_MAX_MS, 'stopped'), { once: true });
      wait(input.maxMs + HOST_LATE_MS, 'no-answer');
    });
    const failed = (error: string): HostRunEnd => ({
      sessionId: live.sessionId,
      outcome: 'interrupted',
      value: null,
      text: null,
      cut: null,
      error,
      pages: [],
      opened: [],
      tokens: null,
    });
    try {
      return await Promise.race([this.options.host.run(input), silence.then(failed)]);
    } catch {
      return failed('host');
    } finally {
      for (const stop of timers) stop();
    }
  }

  /** The end of a run is written once more with each pump until the store takes it. */
  private end(live: LiveRun, end: HostRunEnd): void {
    const write = (): void => {
      this.ended(live, end);
      this.owed.delete(live.run.id);
    };
    this.owed.set(live.run.id, write);
    this.attempt('run-end', write);
  }

  private payOwed(): void {
    for (const write of this.owed.values()) this.attempt('run-end', write);
  }

  private hostInput(live: LiveRun, slot: string, modelId: string): HostRunInput {
    const { run, job } = live;
    // A monitor reads the web only when it can; its change is in the data anyway.
    const hasWeb = this.options.webRules() !== null;
    const reads: JobReads = job === null || (job.reads === 'web' && !hasWeb) ? 'nothing' : job.reads;
    const limits = run.kind === 'task' ? TASK_LIMITS : RUN_LIMITS;
    return {
      runId: run.id,
      modelId,
      system: runSystem(reads, job === null),
      prompt: this.promptOf(live, slot),
      addresses: reads === 'web' && job !== null ? addressesOf(job, live.sources) : [],
      reads,
      schema: job === null ? BRIEF_SCHEMA : RUN_SCHEMA,
      askAgain: ASK_AGAIN,
      maxTurns: limits.turns,
      maxMs: limits.ms,
      thinking: 'low',
      signal: live.controller.signal,
      onSession: (sessionId) => {
        live.sessionId = sessionId;
        if (this.live !== live) return;
        this.store.startRun(run.id, { at: live.startedAt, sessionId, model: modelId });
        this.moved();
      },
      onPrompt: () => {
        if (live.step === LOADS || live.step === STARTS) this.say(live, WORKS);
      },
      onText: () => {
        if (live.step === WORKS) this.say(live, WRITES);
      },
      onStep: (tool) => this.say(live, stepWords(tool)),
    };
  }

  private say(live: LiveRun, step: string): void {
    if (step === live.step) return;
    live.step = step;
    this.moved();
  }

  private promptOf(live: LiveRun, slot: string): string {
    const { run, job } = live;
    const settings = this.options.settings();
    const clock = this.ends.clock();
    // The notes of the user never meet the web in one run. A run that has no web now tells its words to one that has it.
    const rules = job?.reads === 'web' ? [] : this.store.notes({ kind: 'rule' });
    rules.sort((a, b) => b.updatedAt - a.updatedAt);
    return runMessage({
      title: job?.title ?? 'Morning brief',
      quote: job?.quote ?? null,
      quotedOn: job === null ? null : dayLabel(dateIn(job.createdAt, clock.zone)),
      task: job === null ? briefTask(settings.brief.wishes) : job.task.trim() || MONITOR_TASK,
      rules: rules.slice(0, RULES_MAX).map((rule) => rule.text),
      answers: job?.answers ?? [],
      tellWhen: job?.tellWhen ?? null,
      stopWhen: job === null || job.kind === 'task' ? null : job.stopWhen,
      style: settings.style,
      language: languageName(settings.language ?? this.locale()),
      planned: plannedWords(run, plannedAt(slot), clock.zone),
      now: clockLines(clock),
    });
  }

  // ---- The end of a run ------------------------------------------------------------------------------------------

  private ended(live: LiveRun, end: HostRunEnd): void {
    const { run, stop } = live;
    if (stop?.by === 'person') return this.cancel(run, stop.why);
    // It was done before the stop reached it.
    const isDone = end.outcome === 'completed' && end.value !== null && end.value !== undefined;
    if (stop !== null && !isDone) {
      if (stop.by !== 'quit') this.waitAgain(live);
      return;
    }
    if (end.outcome === 'not-started' && this.triesAgain(run)) return this.waitAgain(live);
    if (live.job === null) this.briefEnded(live, end);
    else {
      this.ends.finish(run, this.outcomeOf(live, live.job, end), {
        sources: firstSources(end.pages, SOURCES_KEPT),
        tokens: end.tokens,
        byHand: this.isAsked(run),
      });
    }
    this.over.add(run.id);
    this.retries.delete(run.id);
    this.pressed.delete(run.id);
    this.ends.send();
  }

  /** Back to its place in the queue. The store knows it as started from the moment it had a session. */
  private waitAgain(live: LiveRun): void {
    if (live.sessionId !== null) this.store.requeueRun(live.run.id, false);
  }

  private triesAgain(run: PersonalRun): boolean {
    const tries = this.retries.get(run.id)?.tries ?? 0;
    const wait = RETRY_MS[tries];
    if (wait === undefined) return false;
    this.retries.set(run.id, { tries: tries + 1, at: this.options.now() + wait });
    return true;
  }

  private briefEnded(live: LiveRun, end: HostRunEnd): void {
    const context = this.contextOf(live, end);
    const read = live.asked ? readEnd(end, (value) => readBriefOutput(value, live.lines.length, context)) : null;
    this.ends.brief(live.run, live.lines, read?.points ?? null, {
      tokens: end.tokens,
      why: read === null ? 'The model gave no list, so the app made it.' : read.reason,
    });
  }

  private contextOf(live: LiveRun, end: HostRunEnd): OutputContext {
    return { pages: [...live.sources, ...end.pages], clock: this.ends.clock(), secrets: this.secrets() };
  }

  private outcomeOf(live: LiveRun, job: JobRow, end: HostRunEnd): GateInput['outcome'] {
    const context = this.contextOf(live, end);
    const words = tellsLastWords(job, end) ? lastWords(end) : null;
    const output =
      readEnd(end, (value) => readRunOutput(value, context)) ?? (words === null ? null : readRunText(words, context));
    if (output === null)
      return { ok: false, why: failWords(end, job.kind === 'task' ? TASK_LIMITS.ms : RUN_LIMITS.ms) };
    if (job.kind === 'monitor' && !live.asked) {
      return { ok: false, why: 'The model did not read what had changed.' };
    }
    if (output.sources.length > 0) return { ok: true, output };
    // The page of the change is the source, or what the run read, also when the model named none.
    const pages = job.kind === 'monitor' ? live.sources : output.result === 'tell' ? end.opened : [];
    const text = `${output.message}\n${output.report ?? ''}`;
    return { ok: true, output: { ...output, sources: sourcesAbout(pages, text, SOURCES_SHOWN) } };
  }

  // ---- Small things ----------------------------------------------------------------------------------------------

  private secrets(): readonly string[] {
    return this.options.secrets?.() ?? [];
  }

  private locale(): string {
    return this.options.locale?.() ?? Intl.DateTimeFormat().resolvedOptions().locale;
  }

  private moved(): void {
    this.options.onMove?.();
  }

  private attempt(where: string, step: () => void): void {
    try {
      step();
    } catch {
      this.fault(where);
    }
  }

  private fault(where: string): void {
    this.options.onFault?.(where);
  }
}

/** The text of a run that gave no value; null when it is only the half of one. */
function lastWords(end: HostRunEnd): string | null {
  if (end.error !== null) return null;
  return end.outcome === 'completed' || end.outcome === 'output-limit' || end.cut !== null ? end.text : null;
}

/** The value of a run, also one that the model wrote as text: there the first object that `read` takes counts. */
function readEnd<T>(end: HostRunEnd, read: (value: unknown) => T | null): T | null {
  return read(end.value ?? firstJsonObject(lastWords(end) ?? '', (value) => read(value) !== null));
}

/**
 * The user waits for each result of these, so without a value they tell what they wrote. The text of a turn that a
 * limit cut may be half a thought: only the user who waits for a task gets it.
 */
function tellsLastWords(job: JobRow, end: HostRunEnd): boolean {
  return job.kind === 'task' || (job.kind === 'routine' && tellsAlways(job.tellWhen) && end.cut === null);
}

const UNKNOWN_READS = 'This version of the app does not know what it reads. Update the app.';

/** Why a run could not start, by its code. */
const START_FAILS: Readonly<Record<string, string>> = {
  'no-web': 'Web search was not ready.',
  'no-source': 'What it reads was not ready.',
  'model-load-failed': 'The model did not load.',
  'model-unavailable': 'The model is not there any more.',
  'inference-stopped': 'The engine was off.',
};

function failWords(end: HostRunEnd, maxMs: number): string {
  if (end.error === 'no-answer') return 'The agent did not answer any more.';
  if (end.cut === 'time' || end.outcome === 'turn-timeout') return `It took longer than ${maxMs / MINUTE_MS} minutes.`;
  if (end.cut === 'steps' || end.outcome === 'tool-loop') return 'It took too many steps.';
  switch (end.outcome) {
    case 'not-started':
      return START_FAILS[end.error ?? ''] ?? 'The agent could not start.';
    case 'inference-lost':
      return 'The engine stopped before it was done.';
    case 'agent-crashed':
      return 'The agent stopped before it was done.';
    case 'model-error':
      return 'The model could not answer.';
    case 'no-model':
      return 'There was no model.';
    case 'completed':
    case 'output-limit':
      return 'The model gave no clear answer.';
    default:
      return 'It ended without an answer.';
  }
}

/** The only pages a run may open from the start: the job's own, the one it watches, and those of the change. */
function addressesOf(job: JobRow, sources: readonly PersonalSource[]): string[] {
  const target = job.target !== null && 'url' in job.target ? [job.target.url] : [];
  const pages = sources.flatMap((source) => (source.url === null ? [] : [source.url]));
  return [...new Set([...job.addresses, ...target, ...pages])];
}

function plannedWords(run: PersonalRun, planned: number | null, zone: string): string {
  if (planned !== null) return `Planned for ${momentLabel(planned, zone)}.`;
  return run.cause === 'change' ? 'It runs now because of what the app saw.' : 'The user started it now.';
}

/** "German" for `de`: a model follows the English name best. */
function languageName(tag: string): string {
  try {
    return new Intl.DisplayNames(['en'], { type: 'language' }).of(tag) ?? 'English';
  } catch {
    return 'English';
  }
}

// What a run does before its first tool call.
const LOADS = 'Loads the model';
const STARTS = 'Starts';
const WORKS = 'Works';
const WRITES = 'Writes';

const STEP_WORDS: Readonly<Record<string, string>> = {
  job_data: 'Reads what it needs',
  web_search: 'Searches the web',
  web_fetch: 'Reads a page',
  memory_search: 'Looks in memory',
  jobs_list: 'Looks at your routines',
  activity_read: 'Looks at the activity',
  gmail_search: 'Searches your mail',
  gmail_read: 'Reads your mail',
  list_chats: 'Looks at your messages',
  get_messages: 'Reads your messages',
  search_messages: 'Searches your messages',
  github_inbox: 'Looks at GitHub',
  github_search: 'Searches GitHub',
  github_read: 'Reads on GitHub',
  github_checks: 'Looks at the checks on GitHub',
  StructuredOutput: 'Writes the result',
};

/** What a tool call means to the user. The name may have its server in front of it. */
function stepWords(tool: string): string {
  const at = tool.lastIndexOf('__');
  const name = at === -1 ? tool : tool.slice(at + 2);
  return Object.hasOwn(STEP_WORDS, name) ? STEP_WORDS[name]! : WORKS;
}
