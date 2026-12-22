/**
 * The clock of Personal: each 20 seconds it asks what is due. It keeps nothing in memory that matters: the next times
 * are in the store, so after sleep or a restart the first tick finds all that was missed, and each job catches up once.
 */

import { BRIEF_LATE_MAX_MS, nextBriefAt } from './brief.js';
import { firstTime, lastMissed, nextTime, ROUTINE_LATE_MAX_MS, timeAfter } from './plan.js';
import type { JobRow, PersonalNotices, PersonalStore } from './ports.js';
import { plainMessage } from './run-end.js';
import type { Runner } from './runner.js';
import { sendDue, sendReturned } from './tell.js';
import type { PersonalRun, PersonalSettings } from './types.js';
import { dateIn, momentWords, startOfDay, zoneOf } from './zone-time.js';

export const TICK_MS = 20_000;
const MINUTE_MS = 60_000;
/** Later than this a run is late: the computer was off or asleep, or the job was paused. */
const LATE_MS = 3 * MINUTE_MS;
/** The clock of the computer was put back when it is this far behind the last tick. */
const BACK_MS = 5 * MINUTE_MS;
/** The brief waits this long for the jobs that write into it. */
const BRIEF_WAIT_MS = 15 * MINUTE_MS;
const ROUTINE_RUNS_A_DAY = 24;
const LIST_ROWS = 8;

const TIME_KEY = 'clock.time';
const ZONE_KEY = 'clock.zone';
const BRIEF_KEY = 'brief.next';

/** A question to the model that waits for its moment: the memory writer, the hand-over note, the nightly tidy. */
export interface Chore {
  /** Cheap: it is asked with each tick. */
  due(): boolean;
  run(signal: AbortSignal): Promise<unknown>;
}

export interface ClockOptions {
  store: PersonalStore;
  runner: Runner;
  notices: PersonalNotices;
  settings: () => PersonalSettings;
  isPaused: () => boolean;
  now: () => number;
  /** One at a time and not beside a run; the first that is due goes first. */
  chores: readonly Chore[];
  /** Calls `run` again and again until the answer is called. */
  every?: (ms: number, run: () => void) => () => void;
  /** A step failed by an error of the app; the others go on. Holds no text of the user. */
  onFault?: (where: string) => void;
}

function timer(ms: number, run: () => void): () => void {
  const handle = setInterval(run, ms);
  handle.unref();
  return () => clearInterval(handle);
}

export class Clock {
  private stopTimer: (() => void) | null = null;
  private isTicking = false;
  private lastTick: number | null = null;
  /** When the brief first found jobs still at work. */
  private briefWaits: number | null = null;
  private chore: { stop: AbortController; done: Promise<void> } | null = null;

  constructor(private readonly options: ClockOptions) {}

  /** The first tick comes at once. */
  start(): void {
    if (this.stopTimer !== null) return;
    this.stopTimer = (this.options.every ?? timer)(TICK_MS, () => this.tick());
    this.tick();
  }

  /** The answer: the chore at work has ended too. */
  async stop(): Promise<void> {
    this.stopTimer?.();
    this.stopTimer = null;
    this.briefWaits = null;
    this.chore?.stop.abort();
    await this.chore?.done;
  }

  /** Also at a wake from sleep, and after a job was made that starts at once. Safe at any time. */
  tick(): void {
    if (this.stopTimer === null || this.isTicking) return;
    this.isTicking = true;
    try {
      for (const [name, step] of this.steps()) {
        try {
          step();
        } catch {
          this.options.onFault?.(name);
        }
      }
    } finally {
      this.isTicking = false;
    }
  }

  private steps(): Array<[string, () => void]> {
    const { store, notices, runner, now } = this.options;
    return [
      ['time', () => this.followTime()],
      ['zone', () => this.followZone()],
      ['later', () => sendReturned(store, notices, now())],
      ['resume', () => this.resumeJobs()],
      ['due', () => this.startDue()],
      ['brief', () => this.briefTime()],
      ['notices', () => sendDue(store, notices, now())],
      ['mend', () => runner.mend()],
      ['runs', () => runner.pump()],
      ['chores', () => this.startChore()],
    ];
  }

  private zone(): string {
    return zoneOf(this.options.settings().timeZone);
  }

  // ---- The time --------------------------------------------------------------------------------------------------

  /** The clock of the computer can be ahead for a moment and is put right then. */
  private followTime(): void {
    const { store } = this.options;
    const now = this.options.now();
    const kept = Number(store.meta(TIME_KEY) ?? now);
    if (now < (this.lastTick ?? kept) - BACK_MS) this.workOutAgain(now);
    this.lastTick = now;
    // Now and then is enough for the next start of the app.
    if (store.meta(TIME_KEY) === null || Math.abs(now - kept) >= BACK_MS) store.setMeta(TIME_KEY, String(now));
  }

  /** What repeats got its next time from the wrong clock, and would stay away until then. */
  private workOutAgain(now: number): void {
    const { store } = this.options;
    const zone = this.zone();
    for (const job of store.jobs({ states: ['on'] })) {
      if (job.plan.type === 'once' || job.nextAt === null) continue;
      store.patchJob(job.id, {
        nextAt: Math.min(job.nextAt, nextTime(job.plan, now, zone) ?? job.nextAt),
        ...(job.checkedAt !== null && job.checkedAt > now ? { checkedAt: now } : {}),
      });
    }
    store.setMeta(BRIEF_KEY, null);
    this.briefWaits = null;
  }

  // ---- Jobs ------------------------------------------------------------------------------------------------------

  /** 08:00 is 08:00 where the user is now. A single time stays the moment it was set to. */
  private followZone(): void {
    const { store } = this.options;
    const zone = this.zone();
    const before = store.meta(ZONE_KEY);
    if (before === zone) return;
    const now = this.options.now();
    if (before !== null) {
      for (const job of store.jobs({ states: ['on'] })) {
        if (job.plan.type === 'once' || job.plan.type === 'every' || job.nextAt === null || job.nextAt <= now) continue;
        store.patchJob(job.id, { nextAt: firstTime(job, now, zone) });
      }
    }
    store.setMeta(ZONE_KEY, zone);
  }

  private resumeJobs(): void {
    const { store } = this.options;
    const now = this.options.now();
    const zone = this.zone();
    for (const job of store.jobs({ states: ['on', 'paused'] })) {
      if (job.state === 'paused') {
        if (job.pausedUntil === null || job.pausedUntil > now) continue;
        // A single time that passed in the pause is due now, and told late.
        const nextAt = job.plan.type === 'once' ? job.plan.at : firstTime(job, now, zone);
        store.patchJob(job.id, { state: 'on', pausedUntil: null, nextAt });
      } else if (job.nextAt === null && !store.openRuns().some((run) => run.jobId === job.id)) {
        // The user changed it while its last run worked, so the end of that run did not count for it.
        const isOver = job.plan.type === 'once' && job.plan.at <= now;
        store.patchJob(job.id, isOver ? { state: 'ended' } : { nextAt: firstTime(job, now, zone) });
      }
    }
  }

  private startDue(): void {
    for (const job of this.options.store.dueJobs(this.options.now())) {
      try {
        this.startJob(job);
      } catch {
        this.options.onFault?.('job');
      }
    }
  }

  private startJob(job: JobRow): void {
    const { runner, isPaused } = this.options;
    if (job.kind === 'reminder' || job.kind === 'task') this.claim(job);
    else if (isPaused()) return;
    else if (job.kind === 'monitor') runner.looks.look(job.id);
    else this.startRoutine(job);
  }

  private startRoutine(job: JobRow): void {
    const { store } = this.options;
    const now = this.options.now();
    const { planned, next } = this.timesOf(job);
    if (store.openRuns().some((run) => run.jobId === job.id)) {
      // One run of a routine waits at most: it does the work of the later times too.
      store.patchJob(job.id, { nextAt: next });
      return;
    }
    if (now - planned > ROUTINE_LATE_MAX_MS) {
      return this.miss(job, `Its time was ${momentWords(planned, now, this.zone())}, more than 12 hours ago.`);
    }
    const since = startOfDay(dateIn(now, this.zone()), this.zone());
    if (store.countRuns({ since, jobId: job.id }) >= ROUTINE_RUNS_A_DAY) {
      return this.miss(job, `It ran ${ROUTINE_RUNS_A_DAY} times today, and that is the limit.`);
    }
    this.claim(job);
  }

  /** The newest planned time that came, and the one after now. */
  private timesOf(job: JobRow): { planned: number; next: number | null } {
    const now = this.options.now();
    const zone = this.zone();
    const due = job.nextAt ?? now;
    return { planned: lastMissed(job.plan, due, now, zone), next: timeAfter(job.plan, due, now, zone) };
  }

  private miss(job: JobRow, why: string): void {
    const run = this.claim(job, 'missed');
    if (run !== null) this.options.runner.ends.cancel(run, why, 'missed');
  }

  /**
   * One run for the newest time that came; the job moves on in the same write, so no time comes twice. What is only
   * `missed` leaves its time free: when the clock was wrong, that time is still to come.
   */
  private claim(job: JobRow, as: 'at' | 'missed' = 'at'): PersonalRun | null {
    const { store } = this.options;
    const now = this.options.now();
    const { planned, next } = this.timesOf(job);
    const run = store.claimRun(
      {
        jobId: job.id,
        kind: job.kind,
        title: job.title,
        cause: now - planned > LATE_MS ? 'late' : 'time',
        slot: `${as}:${planned}`,
        at: now,
        input: null,
        sources: [],
      },
      { nextAt: next },
    );
    // This very time ran already: the job must still move on, or it is due with each tick.
    if (run === null) store.patchJob(job.id, next === null ? { nextAt: null, state: 'ended' } : { nextAt: next });
    return run;
  }

  /**
   * Personal is on again after it was off: no catch-up. What repeats moves to its next time, and one message lists the
   * single times that passed and the tasks that ended with the switch. Call it before {@link start}.
   */
  turnOn(): void {
    const { store } = this.options;
    const { ends } = this.options.runner;
    const now = this.options.now();
    const zone = this.zone();
    const passed: JobRow[] = [];
    for (const job of store.jobs({ states: ['on'] })) {
      if (job.nextAt === null || job.nextAt > now) continue;
      if (job.plan.type === 'once') {
        passed.push(job);
        store.patchJob(job.id, { state: 'ended', nextAt: null });
      } else {
        store.patchJob(job.id, { nextAt: job.kind === 'monitor' ? now : timeAfter(job.plan, job.nextAt, now, zone) });
      }
    }
    store.setMeta(BRIEF_KEY, null);
    const rows = [
      ...passed.map((job) => `- ${job.title} (${momentWords(job.nextAt!, now, zone)})`),
      ...ends.dropped().map((title) => `- ${title} (stopped)`),
    ];
    if (rows.length === 0) return;
    const text = ['This did not happen while Personal was off:', ...rows.slice(0, LIST_ROWS)].join('\n');
    const report = rows.length > LIST_ROWS ? rows.join('\n') : null;
    store.addMessage({ ...plainMessage('reminder', 'While Personal was off', text), report }, now);
    ends.forgetDropped();
  }

  // ---- The brief -------------------------------------------------------------------------------------------------

  private briefTime(): void {
    const { store, runner, isPaused } = this.options;
    const now = this.options.now();
    const zone = this.zone();
    const { brief } = this.options.settings();
    // A new time counts from now on: a brief for this morning is not made up for in the afternoon.
    const plan = JSON.stringify([brief.on, brief.time, brief.days, zone]);
    const [kept, at] = JSON.parse(store.meta(BRIEF_KEY) ?? '[null, null]') as [string | null, number | null];
    const setNext = (): void => store.setMeta(BRIEF_KEY, JSON.stringify([plan, nextBriefAt(brief, now, zone)]));
    if (!brief.on && !store.openRuns().some((run) => run.kind === 'brief')) runner.ends.tellKept();
    if (kept !== plan) return setNext();
    if (at === null || at > now || isPaused()) return;
    if (now - at > BRIEF_LATE_MAX_MS) {
      const run = store.claimRun({ ...this.briefRun(at, now), slot: `missed:${at}` });
      if (run !== null) runner.ends.cancel(run, 'Its time was more than 4 hours ago.', 'missed');
      return setNext();
    }
    if (this.waitsForJobs(now)) return;
    this.briefWaits = null;
    if (!store.openRuns().some((run) => run.kind === 'brief')) store.claimRun(this.briefRun(at, now));
    setNext();
  }

  private briefRun(at: number, now: number): Parameters<PersonalStore['claimRun']>[0] {
    return {
      jobId: null,
      kind: 'brief',
      title: 'Brief',
      cause: now - at > LATE_MS ? 'late' : 'time',
      slot: `at:${at}`,
      at: now,
      input: null,
      sources: [],
    };
  }

  /** Routines and monitors that write into the brief end first, for a quarter of an hour at most. */
  private waitsForJobs(now: number): boolean {
    const { store, runner } = this.options;
    if (this.briefWaits === null) {
      this.briefWaits = now;
      runner.looks.releaseHeld();
    }
    if (now - this.briefWaits >= BRIEF_WAIT_MS) return false;
    const writers = store.jobs({ kinds: ['routine', 'monitor'] }).filter((job) => job.delivery === 'brief');
    return runner.isBusyWith(new Set(writers.map((job) => job.id)));
  }

  // ---- Chores ----------------------------------------------------------------------------------------------------

  private startChore(): void {
    if (this.chore !== null || this.options.runner.running() !== null) return;
    const next = this.options.chores.find((chore) => chore.due());
    if (next === undefined) return;
    const stop = new AbortController();
    const done = next
      .run(stop.signal)
      .then(() => undefined)
      .catch(() => this.options.onFault?.('chore'))
      .finally(() => {
        this.chore = null;
      });
    this.chore = { stop, done };
  }
}
