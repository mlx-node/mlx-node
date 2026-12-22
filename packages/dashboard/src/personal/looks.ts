/**
 * The looks of monitors. A look is code and needs no model: two run at once, and never two at one host. A change starts
 * a run, or for a folder a message of the app. What was seen moves on only with a run that ended well, so a change is
 * never lost, and a second change while a run waits only gives that run newer data.
 */

import { sentence, tellsAlways } from './gate.js';
import { monitorData } from './job-data.js';
import { countsAsFailure } from './monitor/failure.js';
import { shownText, type RunOutput } from './output.js';
import { nextTime } from './plan.js';
import type { JobPatch, JobRow, MonitorChecker, MonitorLook, MonitorNews, PersonalStore } from './ports.js';
import type { PendingSeen, RunEnds } from './run-end.js';
import { PERSONAL_LIMITS, type MonitorTarget, type PersonalRun, type WaitReason } from './types.js';
import { addDays, dateIn, momentWords, startOfDay } from './zone-time.js';

export const LOOKS_AT_ONCE = 2;
/** Runs a day that one monitor, and all of them, may start by themselves. */
export const MONITOR_RUNS_A_DAY = 6;
export const ALL_MONITOR_RUNS_A_DAY = 24;
const MINUTE_MS = 60_000;
const OFFLINE_MS = 5 * MINUTE_MS;
const BACKOFF_MAX_MS = 24 * 60 * MINUTE_MS;
/** Monitors that have a change and no run left today. */
const HELD_KEY = 'monitor.held';

export interface LooksDeps {
  store: PersonalStore;
  checker: MonitorChecker;
  ends: RunEnds;
  secrets: () => readonly string[];
  /** A run has its data now, or a look ended. */
  onDone: () => void;
  /** The store refused a write. The job stays due and is looked at again. */
  onFault: (where: string) => void;
}

interface Wish {
  jobId: string;
  /** The run of Run now that waits for this look. */
  runId: string | null;
}

/** What a look saw, for the run that is told of it. */
interface Sight {
  news: MonitorNews;
  seen: string;
  /** Nothing was compared yet. */
  first: boolean;
  ignored?: readonly string[];
}

interface LiveLook extends Wish {
  host: string;
  stop: AbortController;
  done: Promise<void>;
}

export class Looks {
  private readonly waiting: Wish[] = [];
  private readonly live = new Set<LiveLook>();
  /** Why a monitor could not look or run, by job. */
  private readonly blocked = new Map<string, WaitReason>();
  /** They may start a run past the day's limit: it is time for the brief. */
  private readonly released = new Set<string>();
  private isOpen = true;

  constructor(private readonly deps: LooksDeps) {}

  /** Looks as soon as it can. A job that is on its way already is not asked twice. */
  look(jobId: string, runId: string | null = null): void {
    if (!this.isOpen) return;
    const known = [...this.waiting, ...this.live].some((wish) => wish.jobId === jobId && wish.runId === runId);
    if (!known) this.waiting.push({ jobId, runId });
    this.startNext();
  }

  waitReason(jobId: string): WaitReason | null {
    return this.blocked.get(jobId) ?? null;
  }

  /** One of these monitors still looks. */
  isLooking(jobIds: ReadonlySet<string>): boolean {
    return [...this.waiting, ...this.live].some((wish) => jobIds.has(wish.jobId));
  }

  /** The monitors with a change that the day's limit held back look once more, and may run now. */
  releaseHeld(): void {
    for (const jobId of this.held()) {
      this.released.add(jobId);
      this.look(jobId);
    }
  }

  /** The job changed, paused or is gone: its look counts no more. */
  drop(jobId: string): void {
    this.dropWhere((wish) => wish.jobId === jobId);
    this.blocked.delete(jobId);
    this.released.delete(jobId);
    this.setHeld(jobId, false);
  }

  dropRun(runId: string): void {
    this.dropWhere((wish) => wish.runId === runId);
  }

  /** Ends every look and waits for them. */
  async close(): Promise<void> {
    this.isOpen = false;
    const done = [...this.live].map((look) => look.done);
    this.dropWhere(() => true);
    await Promise.all(done);
  }

  open(): void {
    this.isOpen = true;
  }

  private dropWhere(isDropped: (wish: Wish) => boolean): void {
    for (let i = this.waiting.length - 1; i >= 0; i--) if (isDropped(this.waiting[i]!)) this.waiting.splice(i, 1);
    for (const look of this.live) if (isDropped(look)) look.stop.abort();
  }

  // ---- One look --------------------------------------------------------------------------------------------------

  private startNext(): void {
    for (let i = 0; i < this.waiting.length && this.live.size < LOOKS_AT_ONCE;) {
      const wish = this.waiting[i]!;
      const job = this.deps.store.job(wish.jobId);
      if (job === null || job.target === null) {
        this.waiting.splice(i, 1);
        continue;
      }
      const host = hostOf(job.target, job.id);
      if ([...this.live].some((look) => look.host === host)) {
        i++;
        continue;
      }
      this.waiting.splice(i, 1);
      this.start(wish, job, job.target, host);
    }
  }

  private start(wish: Wish, job: JobRow, target: MonitorTarget, host: string): void {
    const look: LiveLook = { ...wish, host, stop: new AbortController(), done: Promise.resolve() };
    this.live.add(look);
    look.done = this.lookOnce(look, target, job.seen)
      .catch(() => this.deps.onFault('look'))
      .finally(() => {
        this.live.delete(look);
        this.startNext();
        this.deps.onDone();
      });
  }

  private async lookOnce(look: LiveLook, target: MonitorTarget, seen: string | null): Promise<void> {
    const result = await this.deps.checker.look(target, seen, look.stop.signal);
    this.live.delete(look);
    if (!look.stop.signal.aborted) this.ended(look, target, result);
  }

  private ended(wish: Wish, target: MonitorTarget, result: MonitorLook): void {
    const { store } = this.deps;
    const job = store.job(wish.jobId);
    // The user changed it during the look: the next look is for what it is now.
    if (job === null || JSON.stringify(job.target) !== JSON.stringify(target)) {
      if (wish.runId !== null) this.look(wish.jobId, wish.runId);
      return;
    }
    if (wish.runId !== null) {
      const run = store.run(wish.runId);
      if (run?.state === 'waiting') this.endedFor(run, job, result);
      return;
    }
    if (job.state !== 'on') return;
    switch (result.type) {
      case 'failed':
        return this.lookFailed(job, result);
      case 'same':
        this.sawNothing(job, result.seen);
        return this.deps.ends.noteIgnored(job, result.ignored ?? []);
      case 'first':
        if (tellsAlways(job.tellWhen)) return this.sawNothing(job, result.seen);
        return this.sawChange(job, target, { news: result.now, seen: result.seen, first: true });
      case 'news':
        return this.sawChange(job, target, { ...result, first: false });
    }
  }

  private sawNothing(job: JobRow, seen: string): void {
    const { store, ends } = this.deps;
    const { now, zone } = ends.clock();
    this.blocked.delete(job.id);
    this.setHeld(job.id, false);
    ends.forgetStop(job.id);
    const open = this.openRun(job.id);
    if (open?.state === 'waiting' && open.cause === 'change') {
      ends.cancel(open, 'The change was gone again, so there was nothing to tell.', 'quiet');
    }
    store.noteLook(job.id, { at: now, day: dateIn(now, zone), seen, nextAt: this.nextLook(job, now, zone) });
    if (job.fails > 0 || job.problem !== null) store.patchJob(job.id, { fails: 0, problem: null });
  }

  private sawChange(job: JobRow, target: MonitorTarget, sight: Sight): void {
    const { store, ends } = this.deps;
    const { now, zone } = ends.clock();
    const { news } = sight;
    const next: JobPatch = { checkedAt: now, nextAt: this.nextLook(job, now, zone) };
    const input = monitorData(target, news);
    const open = this.openRun(job.id);
    if (open !== null) {
      // A run at work compares with what it was given; the next look sees the rest.
      if (open.state !== 'waiting' || open.cause !== 'change') store.patchJob(job.id, next);
      else {
        store.replaceInput(open.id, input, news.sources, next);
        ends.keepSeen(job.id, pendingOf(open, sight));
      }
      return;
    }
    if (ends.isPassedOver(job, news.slot)) {
      this.blocked.delete(job.id);
      this.setHeld(job.id, false);
      store.patchJob(job.id, next);
      return;
    }
    if (!this.released.has(job.id) && this.isOverLimit(job.id, now, zone)) {
      this.blocked.set(job.id, 'limit');
      this.setHeld(job.id, true);
      store.patchJob(job.id, next);
      return;
    }
    // With the moment in it: the same change comes again after a failed run, and when a page goes back and forth.
    const slot = `change:${news.slot}:${now}`;
    const run = store.claimRun(
      {
        jobId: job.id,
        kind: 'monitor',
        title: job.title,
        cause: 'change',
        slot,
        at: now,
        input,
        sources: news.sources,
      },
      next,
    );
    this.blocked.delete(job.id);
    this.released.delete(job.id);
    this.setHeld(job.id, false);
    if (run === null) return;
    ends.keepSeen(job.id, pendingOf(run, sight));
    this.finishOwn(run, job, news);
  }

  /** The look of Run now: it always tells. */
  private endedFor(run: PersonalRun, job: JobRow, result: MonitorLook): void {
    const { store, ends } = this.deps;
    const { now, zone } = ends.clock();
    if (result.type === 'failed') {
      ends.finish(run, { ok: false, why: sentence(result.reason) });
      return ends.send();
    }
    if (result.type === 'same') {
      const why = result.unsettled === true ? unsettledWords(job) : nothingNew(job, now, zone);
      store.patchJob(job.id, { seen: result.seen, checkedAt: now });
      ends.forgetStop(job.id);
      ends.noteIgnored(job, result.ignored ?? []);
      ends.finish(run, { ok: true, output: appOutput(why, why, []) });
      return ends.send();
    }
    const news = result.type === 'first' ? result.now : result.news;
    const first = result.type === 'first';
    store.replaceInput(run.id, monitorData(job.target!, news), news.sources, { checkedAt: now });
    ends.keepSeen(job.id, pendingOf(run, { ...result, news, first }));
    this.finishOwn(run, job, news);
  }

  /** For a folder without a condition the app writes the message; every other change waits for a model. */
  private finishOwn(run: PersonalRun, job: JobRow, news: MonitorNews): void {
    if (job.target?.type !== 'folder' || !tellsAlways(job.tellWhen) || job.task.trim() + job.stopWhen.trim() !== '')
      return;
    const { store, ends } = this.deps;
    // It counts against the day's limit like a run of the model.
    store.startRun(run.id, { at: ends.clock().now, sessionId: null, model: null });
    const text = shownText(news.summary, PERSONAL_LIMITS.message, { secrets: this.deps.secrets() });
    ends.finish(run, { ok: true, output: appOutput(sentence(text), 'Files in the folder changed.', news.sources) });
    ends.send();
  }

  private lookFailed(job: JobRow, failure: Extract<MonitorLook, { type: 'failed' }>): void {
    const { store, ends } = this.deps;
    const { now, zone } = ends.clock();
    const next = this.nextLook(job, now, zone);
    if (failure.code === 'offline') {
      this.blocked.set(job.id, 'offline');
      store.patchJob(job.id, { nextAt: Math.min(next, now + OFFLINE_MS) });
      return;
    }
    if (failure.code === 'limit') {
      this.blocked.set(job.id, 'limit');
      store.patchJob(job.id, { nextAt: failure.retryAt ?? startOfDay(addDays(dateIn(now, zone), 1), zone) });
      return;
    }
    this.blocked.delete(job.id);
    if (!countsAsFailure(failure.code)) {
      store.patchJob(job.id, { nextAt: failure.retryAt ?? next });
      return;
    }
    const wait = Math.min((next - now) * 2 ** (job.fails + 1), Math.max(BACKOFF_MAX_MS, next - now));
    const run = store.claimRun(
      {
        jobId: job.id,
        kind: 'monitor',
        title: job.title,
        cause: 'time',
        slot: `look:${now}`,
        at: now,
        input: null,
        sources: [],
      },
      { checkedAt: now, nextAt: Math.max(failure.retryAt ?? 0, now + wait) },
    );
    if (run === null) return;
    ends.finish(run, { ok: false, why: sentence(failure.reason) });
    ends.send();
  }

  // ---- Limits ----------------------------------------------------------------------------------------------------

  private nextLook(job: JobRow, now: number, zone: string): number {
    return nextTime(job.plan, now, zone) ?? now + 60 * MINUTE_MS;
  }

  private openRun(jobId: string): PersonalRun | null {
    return this.deps.store.openRuns().find((run) => run.jobId === jobId) ?? null;
  }

  private isOverLimit(jobId: string, now: number, zone: string): boolean {
    const { store } = this.deps;
    const since = startOfDay(dateIn(now, zone), zone);
    return (
      store.countRuns({ since, jobId }) >= MONITOR_RUNS_A_DAY ||
      store.countRuns({ since, kinds: ['monitor'] }) >= ALL_MONITOR_RUNS_A_DAY
    );
  }

  private held(): string[] {
    const text = this.deps.store.meta(HELD_KEY);
    return text === null ? [] : (JSON.parse(text) as string[]);
  }

  private setHeld(jobId: string, isHeld: boolean): void {
    const held = this.held();
    if (held.includes(jobId) === isHeld) return;
    const next = isHeld ? [...held, jobId] : held.filter((id) => id !== jobId);
    this.deps.store.setMeta(HELD_KEY, next.length === 0 ? null : JSON.stringify(next));
  }
}

function pendingOf(run: PersonalRun, { seen, first, news, ignored = [] }: Sight): PendingSeen {
  return { runId: run.id, seen, first, slot: news.slot, ignored };
}

function appOutput(message: string, reason: string, sources: RunOutput['sources']): RunOutput {
  return { result: 'tell', message, report: null, question: null, actBy: null, sources, stop: false, reason };
}

function nothingNew({ changedAt }: JobRow, now: number, zone: string): string {
  return `There is nothing new since ${changedAt === null ? 'the first look' : momentWords(changedAt, now, zone)}.`;
}

function unsettledWords({ state }: JobRow): string {
  const next = state === 'on' ? 'The next look tells you.' : 'Look again in a moment.';
  return `A file there is new or still being written. ${next}`;
}

/** What two looks must not ask at the same time. */
function hostOf(target: MonitorTarget, jobId: string): string {
  switch (target.type) {
    case 'page':
    case 'feed':
      return URL.canParse(target.url) ? new URL(target.url).host : jobId;
    case 'search':
      return 'search';
    case 'folder':
      return jobId;
  }
}
