/**
 * The end of a run: the gate decides, and one write holds the run, its message, what its job does next and its line
 * for the brief. A run that needs no model (a reminder, a short brief) begins and ends here.
 */

import { briefMessage, collectBrief, keptMessage, NOTHING_TODAY, type BriefLine } from './brief.js';
import type { DayClock } from './day-words.js';
import { judge, quietEnd, sentence, type GateInput, type Verdict } from './gate.js';
import { hasSealedWords, isSealedPart, mark } from './marks.js';
import { namesOf } from './monitor/text.js';
import { shownLine, type BriefOutput } from './output.js';
import type { JobPatch, JobRow, MessageRow, NewMessage, PersonalNotices, PersonalStore, RunEnd } from './ports.js';
import { sendDue } from './tell.js';
import type { PersonalRun, PersonalSettings, PersonalSource, RunResult } from './types.js';
import { dateIn, startOfDay, storedMoment, zoneOf } from './zone-time.js';

export interface RunEndsDeps {
  store: PersonalStore;
  notices: PersonalNotices;
  settings: () => PersonalSettings;
  now: () => number;
}

/** What the run cost and read. */
export interface RunUse {
  sources?: PersonalSource[];
  tokens?: number | null;
  /** The user pressed Run now, maybe while it waited already. */
  byHand?: boolean;
}

/** Later than this a run is late: the computer was off or asleep, or the job was paused. */
export const LATE_MS = 2 * 60_000;

/** The planned time in a run's slot; null for a run that no plan started. */
export function plannedAt(slot: string): number | null {
  const match = /^at:(\d{1,16})$/.exec(slot);
  return match === null ? null : Number(match[1]);
}

/** What a monitor saw, kept beside its open run: it counts only when that run ends well. */
export interface PendingSeen {
  runId: string;
  seen: string;
  /** Nothing was compared: no change to date. */
  first: boolean;
  /** The key of the change. */
  slot: string;
  /** Names of parts that count no more once this is the state to compare with. */
  ignored: readonly string[];
}

const pendingKey = (jobId: string): string => `monitor.next:${jobId}`;
/** The change whose run the user stopped. */
const stoppedKey = (jobId: string): string => `monitor.stopped:${jobId}`;
/** The tasks that ended because Personal went off. */
const DROPPED_KEY = 'tasks.dropped';
const NAMES_MAX = 5;
const NAME_CHARS = 60;

/** A task that ended because Personal went off. Its job says whether the title is of an account of the user. */
export type DroppedTask = Pick<PersonalRun, 'title' | 'jobId'>;

export class RunEnds {
  constructor(private readonly deps: RunEndsDeps) {}

  clock(): DayClock {
    return { now: this.deps.now(), zone: zoneOf(this.deps.settings().timeZone) };
  }

  keepSeen(jobId: string, pending: PendingSeen): void {
    this.deps.store.setMeta(pendingKey(jobId), JSON.stringify(pending));
  }

  /** The newest message this job told, as far as its next run may hear of it. */
  lastTold(jobId: string): MessageRow | null {
    const { store } = this.deps;
    for (const run of store.runsOf(jobId, 50)) {
      const message = run.messageId === null ? null : store.message(run.messageId);
      if (message !== null && message.kind !== 'problem' && store.mayRepeat(message.id)) return message;
    }
    return null;
  }

  /** The user stopped the run of this change: no look starts one for the same change again. */
  passOver(run: PersonalRun): void {
    const pending = run.cause === 'change' ? this.pendingSeen(run) : null;
    const job = run.jobId === null ? null : this.deps.store.job(run.jobId);
    if (pending !== null && job !== null) this.deps.store.setMeta(stoppedKey(job.id), stoppedChange(job, pending.slot));
  }

  /** Until the job is changed, turned on again or tells something else. */
  isPassedOver(job: JobRow, slot: string): boolean {
    return this.deps.store.meta(stoppedKey(job.id)) === stoppedChange(job, slot);
  }

  /** The page is as it was before the change. */
  forgetStop(jobId: string): void {
    if (this.deps.store.meta(stoppedKey(jobId)) !== null) this.deps.store.setMeta(stoppedKey(jobId), null);
  }

  /** The Activity page names what a monitor does not compare any more. */
  noteIgnored(job: JobRow, names: readonly string[]): void {
    if (names.length === 0) return;
    const shown = namesOf(
      names.map((name) => shownLine(name, NAME_CHARS)),
      NAMES_MAX,
      NAME_CHARS,
    );
    const detail = `Not compared any more, because it changes at each look: ${shown}.`;
    this.deps.store.addEvent({ at: this.deps.now(), title: job.title, detail });
  }

  /** The result of a run of a job, through the gate. */
  finish(run: PersonalRun, outcome: GateInput['outcome'], use: RunUse = {}): void {
    const { store } = this.deps;
    const job = run.jobId === null ? null : store.job(run.jobId);
    if (job === null) return this.cancel(run, 'It was deleted.');
    const verdict = this.judged(job, run, outcome, use.byHand);
    const output = outcome.ok ? outcome.output : null;
    const briefLine = verdict.to === 'brief' ? verdict.text : verdict.to === 'message' ? verdict.briefLine : null;
    const pending = this.pendingSeen(run);
    store.finishRun(
      run.id,
      {
        ...endOf(verdict, this.deps.now()),
        sources: output !== null && output.sources.length > 0 ? output.sources : (use.sources ?? []),
        tokens: use.tokens ?? null,
        output: output === null ? null : JSON.stringify(output),
      },
      {
        job: this.patchAfter(job, run, verdict),
        ...(verdict.to === 'message' ? { message: messageFor(job, run, verdict, outcome) } : {}),
        ...(briefLine !== null && output !== null
          ? { brief: [{ text: briefLine, actBy: output.actBy, sources: output.sources, jobId: job.id }] }
          : {}),
      },
    );
    this.forgetSeen(run);
    if (pending !== null && !hasFailed(verdict)) this.noteIgnored(job, pending.ignored);
  }

  private judged(job: JobRow, run: PersonalRun, outcome: GateInput['outcome'], byHand = false): Verdict {
    const { store } = this.deps;
    const settings = this.deps.settings();
    const { now, zone } = this.clock();
    // The user changed it while it ran, and it goes on as it is now: nothing may say that it has ended or is paused.
    const isOld = store.hasJobChanged(run.id);
    return judge({
      kind: job.kind,
      byHand: byHand || run.cause === 'person',
      delivery: job.delivery,
      tellWhen: job.tellWhen,
      stopWhen: isOld ? '' : job.stopWhen,
      atNight: job.atNight,
      fails: isOld ? 0 : job.fails,
      outcome,
      last: this.lastTold(job.id),
      briefOn: settings.brief.on,
      quietUntil: quietEnd(now, settings.quiet, zone),
      notified: store.countNotified(startOfDay(dateIn(now, zone), zone)),
      perDay: settings.perDay,
      now,
    });
  }

  /** What the run changes in its job. */
  private patchAfter(job: JobRow, run: PersonalRun, verdict: Verdict): JobPatch {
    const failed = hasFailed(verdict);
    const patch: JobPatch = { fails: verdict.fails, problem: failed ? verdict.why : null };
    if (verdict.pauses) Object.assign(patch, { state: 'paused', pausedUntil: null } satisfies JobPatch);
    if (verdict.ends || endsWith(job)) Object.assign(patch, ENDED);
    if (!failed) Object.assign(patch, this.seenBy(run));
    return patch;
  }

  /** What the monitor saw moves on: the change was told, or it was not worth it. */
  private seenBy(run: PersonalRun): JobPatch {
    const pending = this.pendingSeen(run);
    if (pending === null) return {};
    return pending.first ? { seen: pending.seen } : { seen: pending.seen, changedAt: run.createdAt };
  }

  private pendingSeen(run: PersonalRun): PendingSeen | null {
    const text = run.jobId === null ? null : this.deps.store.meta(pendingKey(run.jobId));
    if (text === null) return null;
    const pending = JSON.parse(text) as PendingSeen;
    // One that the first version of the app wrote has no slot and no names.
    return pending.runId === run.id ? { ...pending, slot: pending.slot ?? '', ignored: pending.ignored ?? [] } : null;
  }

  /** The job is gone or changed: what its monitor saw goes with it. */
  dropSeen(jobId: string): void {
    this.deps.store.setMeta(pendingKey(jobId), null);
    this.forgetStop(jobId);
  }

  private forgetSeen(run: PersonalRun): void {
    if (this.pendingSeen(run) !== null) this.deps.store.setMeta(pendingKey(run.jobId!), null);
  }

  /** Stopped, or never started. A task has one run, so it ends with it. */
  cancel(run: PersonalRun, why: string, result: RunResult & ('cancelled' | 'missed' | 'quiet') = 'cancelled'): void {
    const { store } = this.deps;
    const job = run.jobId === null ? null : store.job(run.jobId);
    const end: RunEnd = { at: this.deps.now(), state: 'cancelled', result, why };
    store.finishRun(run.id, end, job !== null && endsWith(job) ? { job: ENDED } : {});
    this.forgetSeen(run);
  }

  /** Personal goes off: the user hears of these tasks when it is on again. */
  keepDropped(tasks: readonly DroppedTask[]): void {
    if (tasks.length === 0) return;
    const all = [...this.dropped(), ...tasks.map(({ title, jobId }) => ({ title, jobId }))];
    this.deps.store.setMeta(DROPPED_KEY, JSON.stringify(all));
  }

  dropped(): DroppedTask[] {
    const kept = JSON.parse(this.deps.store.meta(DROPPED_KEY) ?? '[]') as Array<DroppedTask | string>;
    // An earlier version kept the titles alone.
    return kept.map((task) => (typeof task === 'string' ? { title: task, jobId: null } : task));
  }

  forgetDropped(): void {
    this.deps.store.setMeta(DROPPED_KEY, null);
  }

  /** A reminder tells its title, and nothing more when it is on time. */
  remind(run: PersonalRun): void {
    const { store } = this.deps;
    const job = run.jobId === null ? null : store.job(run.jobId);
    if (job === null) return this.cancel(run, 'It was deleted.');
    const { now, zone } = this.clock();
    const planned = plannedAt(store.runInput(run.id)?.slot ?? '');
    const message: NewMessage = {
      ...plainMessage('reminder', job.title, reminderText(planned, now, zone)),
      jobId: job.id,
      runId: run.id,
      notifyAt: now,
    };
    const why = run.cause === 'late' ? 'It came later than planned.' : 'It was time.';
    store.startRun(run.id, { at: now, sessionId: null, model: null });
    store.finishRun(
      run.id,
      { at: now, state: 'done', result: 'told', why: run.cause === 'person' ? 'You asked for it now.' : why },
      { message, job: { fails: 0, problem: null, ...(endsWith(job) ? ENDED : {}) } },
    );
  }

  /** The brief. `picked`: what the model chose; null when the app chooses. */
  brief(
    run: PersonalRun,
    lines: readonly BriefLine[],
    picked: BriefOutput['points'] | null,
    use: RunUse & { why?: string } = {},
  ): void {
    const { store } = this.deps;
    this.markBrief(run, lines);
    const message = this.briefFor(run, lines, picked);
    const isEmpty = message.points.length === 0;
    const why = sentence(use.why ?? '') || (isEmpty ? NOTHING_TODAY : 'It is the brief of the day.');
    const done = store.finishRun(
      run.id,
      {
        at: this.deps.now(),
        state: 'done',
        result: isEmpty ? 'quiet' : 'told',
        why,
        sources: message.sources,
        tokens: use.tokens ?? null,
      },
      { message },
    );
    if (done !== null) dropLines(store, lines);
  }

  /**
   * Before the message is there: a line of it can quote an account of the user. The line of a paused job quotes why its
   * last run failed, and has no run of its own.
   */
  private markBrief(run: PersonalRun, lines: readonly BriefLine[]): void {
    const { store } = this.deps;
    const isIn = lines.some((line) => isSealedPart(store, line) || hasSealedWords(store, line.jobId));
    if (isIn) mark(store, 'runs.sealed', run.id);
  }

  private briefFor(run: PersonalRun, lines: readonly BriefLine[], picked: BriefOutput['points'] | null): NewMessage {
    const { now, zone } = this.clock();
    const message = briefMessage(lines, picked);
    return {
      ...plainMessage('brief', 'Brief', message.text),
      ...message,
      runId: run.id,
      notifyAt: message.points.length === 0 ? null : (quietEnd(now, this.deps.settings().quiet, zone) ?? now),
    };
  }

  /** The brief was turned off: what was kept for it comes once, without a notification. */
  tellKept(): void {
    const { store } = this.deps;
    const items = store.briefItems();
    if (items.length === 0) return;
    const now = this.deps.now();
    const kept = keptMessage(store, now);
    if (kept !== null) {
      const told = store.addMessage({ ...plainMessage('brief', 'Kept for the brief', kept.text), ...kept }, now);
      if (items.some((item) => isSealedPart(store, item))) mark(store, 'messages.sealed', told.id);
    }
    store.dropBriefItems(items.map((item) => item.id));
  }

  /** The app ended two times under this run, and the store has closed it. The user of a task or a brief still waits. */
  lost(run: PersonalRun): void {
    const { store } = this.deps;
    const { now } = this.clock();
    if (run.kind === 'brief') {
      const lines = collectBrief(store, this.clock());
      this.markBrief(run, lines);
      store.addMessage(this.briefFor(run, lines, null), now);
      return dropLines(store, lines);
    }
    const job = run.jobId === null ? null : store.job(run.jobId);
    if (job === null) return;
    // The run has the reason that the store closed it with.
    const outcome = { ok: false, why: store.run(run.id)?.why ?? run.why } as const;
    const verdict = this.judged(job, run, outcome);
    if (verdict.to === 'message') store.addMessage(messageFor(job, run, verdict, outcome), now);
    // As at any other end: a job that the user changed meanwhile goes on as it is now.
    if (!store.hasJobChanged(run.id)) store.patchJob(job.id, this.patchAfter(job, run, verdict));
    this.forgetSeen(run);
  }

  send(): void {
    sendDue(this.deps.store, this.deps.notices, this.deps.now());
  }
}

function stoppedChange(job: JobRow, slot: string): string {
  return JSON.stringify([slot, job.updatedAt, job.changedAt]);
}

function hasFailed(verdict: Verdict): boolean {
  return verdict.to !== 'brief' && verdict.failed;
}

const ENDED = { state: 'ended', nextAt: null, pausedUntil: null } satisfies JobPatch;

/** The job is over with this run: a task, and a plan with one time that came. A draft waits for the user. */
function endsWith(job: JobRow): boolean {
  if (job.state !== 'on' && job.state !== 'paused') return false;
  return job.kind === 'task' || (job.plan.type === 'once' && job.nextAt === null);
}

function endOf(verdict: Verdict, at: number): Pick<RunEnd, 'at' | 'state' | 'result' | 'why'> {
  if (verdict.to === 'brief') return { at, state: 'done', result: 'brief', why: verdict.why };
  if (verdict.failed) return { at, state: 'failed', result: 'failed', why: verdict.why };
  return { at, state: 'done', result: verdict.to === 'message' ? 'told' : 'quiet', why: verdict.why };
}

function messageFor(
  job: JobRow,
  run: PersonalRun,
  verdict: Extract<Verdict, { to: 'message' }>,
  outcome: GateInput['outcome'],
): NewMessage {
  const output = outcome.ok && !verdict.failed ? outcome.output : null;
  return {
    ...plainMessage(verdict.kind, job.title, verdict.text),
    report: output?.report ?? null,
    question: output?.question ?? null,
    actBy: output?.actBy ?? null,
    sources: output?.sources ?? [],
    jobId: job.id,
    runId: run.id,
    notifyAt: verdict.notifyAt,
    counts: verdict.counts,
  };
}

/** A message of the app itself, silent until `notifyAt` says otherwise. */
export function plainMessage(kind: NewMessage['kind'], title: string, text: string): NewMessage {
  return {
    kind,
    title,
    text,
    report: null,
    points: [],
    question: null,
    actBy: null,
    sources: [],
    jobId: null,
    runId: null,
    notifyAt: null,
    counts: false,
  };
}

/** The title says what to do and the card has the time, so only another time is worth words. `planned`: null by hand. */
export function reminderText(planned: number | null, now: number, zone: string): string {
  if (planned === null) return 'You asked for this reminder.';
  return now - planned > LATE_MS ? `It was for ${storedMoment(planned, now, zone)}. It comes late.` : '';
}

function dropLines(store: PersonalStore, lines: readonly BriefLine[]): void {
  const ids = lines.flatMap((line) => (line.itemId === null ? [] : [line.itemId]));
  if (ids.length > 0) store.dropBriefItems(ids);
}
