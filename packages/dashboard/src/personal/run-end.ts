/**
 * The end of a run: the gate decides, and one write holds the run, its message, what its job does next and its line
 * for the brief. A run that needs no model (a reminder, a short brief) begins and ends here.
 */

import { briefMessage, collectBrief, type BriefLine } from './brief.js';
import type { DayClock } from './day-words.js';
import { judge, quietEnd, sentence, type GateInput, type Verdict } from './gate.js';
import type { BriefOutput } from './output.js';
import type { JobPatch, JobRow, MessageRow, NewMessage, PersonalNotices, PersonalStore, RunEnd } from './ports.js';
import { sendDue } from './tell.js';
import type { PersonalRun, PersonalSettings, PersonalSource, RunResult } from './types.js';
import { dateIn, dayInWords, localOf, partsOf, startOfDay, zoneOf } from './zone-time.js';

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

/** The planned time in a run's slot; null for a run that no plan started. */
export function plannedAt(slot: string): number | null {
  const match = /^at:(\d{1,16})$/.exec(slot);
  return match === null ? null : Number(match[1]);
}

/** What a monitor saw, kept beside its open run: it counts only when that run ends well. */
interface PendingSeen {
  runId: string;
  seen: string;
  /** Nothing was compared: no change to date. */
  first: boolean;
}

const pendingKey = (jobId: string): string => `monitor.next:${jobId}`;

export class RunEnds {
  constructor(private readonly deps: RunEndsDeps) {}

  clock(): DayClock {
    return { now: this.deps.now(), zone: zoneOf(this.deps.settings().timeZone) };
  }

  keepSeen(jobId: string, pending: PendingSeen): void {
    this.deps.store.setMeta(pendingKey(jobId), JSON.stringify(pending));
  }

  /** The newest message this job told. */
  lastTold(jobId: string): MessageRow | null {
    const { store } = this.deps;
    for (const run of store.runsOf(jobId, 50)) {
      const message = run.messageId === null ? null : store.message(run.messageId);
      if (message !== null && message.kind !== 'problem') return message;
    }
    return null;
  }

  /** The result of a run of a job, through the gate. */
  finish(run: PersonalRun, outcome: GateInput['outcome'], use: RunUse = {}): void {
    const { store } = this.deps;
    const job = run.jobId === null ? null : store.job(run.jobId);
    if (job === null) return this.cancel(run, 'The job is gone.');
    const verdict = this.judged(job, run, outcome, use.byHand);
    const output = outcome.ok ? outcome.output : null;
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
        ...(verdict.to === 'brief' && output !== null
          ? {
              brief: [
                {
                  text: [verdict.text, output.question ?? ''].filter((part) => part !== '').join(' '),
                  actBy: output.actBy,
                  sources: output.sources,
                  jobId: job.id,
                },
              ],
            }
          : {}),
      },
    );
    this.forgetSeen(run);
  }

  private judged(job: JobRow, run: PersonalRun, outcome: GateInput['outcome'], byHand = false): Verdict {
    const { store } = this.deps;
    const settings = this.deps.settings();
    const { now, zone } = this.clock();
    return judge({
      kind: job.kind,
      byHand: byHand || run.cause === 'person',
      delivery: job.delivery,
      tellWhen: job.tellWhen,
      stopWhen: job.stopWhen,
      atNight: job.atNight,
      fails: job.fails,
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
    const failed = verdict.to !== 'brief' && verdict.failed;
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
    return pending.runId === run.id ? pending : null;
  }

  /** The job is gone or changed: what its monitor saw goes with it. */
  dropSeen(jobId: string): void {
    this.deps.store.setMeta(pendingKey(jobId), null);
  }

  private forgetSeen(run: PersonalRun): void {
    if (this.pendingSeen(run) !== null) this.dropSeen(run.jobId!);
  }

  /** Stopped, or never started. A task has one run, so it ends with it. */
  cancel(run: PersonalRun, why: string, result: RunResult & ('cancelled' | 'missed' | 'quiet') = 'cancelled'): void {
    const { store } = this.deps;
    const job = run.jobId === null ? null : store.job(run.jobId);
    const end: RunEnd = { at: this.deps.now(), state: 'cancelled', result, why };
    store.finishRun(run.id, end, job !== null && endsWith(job) ? { job: ENDED } : {});
    this.forgetSeen(run);
  }

  /** A reminder tells its title. Late, it says for when it was. */
  remind(run: PersonalRun): void {
    const { store } = this.deps;
    const job = run.jobId === null ? null : store.job(run.jobId);
    if (job === null) return this.cancel(run, 'The job is gone.');
    const { now, zone } = this.clock();
    const planned = plannedAt(store.runInput(run.id)?.slot ?? '');
    const message: NewMessage = {
      ...plainMessage('reminder', job.title, reminderText(run, planned, now, zone)),
      jobId: job.id,
      runId: run.id,
      notifyAt: now,
    };
    const why = run.cause === 'late' ? 'Its time passed while this computer was off or asleep.' : 'It was time.';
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
    const message = this.briefFor(run, lines, picked);
    const isEmpty = message.points.length === 0;
    const why = sentence(use.why ?? '') || (isEmpty ? 'Nothing needs you today.' : 'It is the brief of the day.');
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

  /** The app ended two times under this run, and the store has closed it. The user of a task or a brief still waits. */
  lost(run: PersonalRun): void {
    const { store } = this.deps;
    const { now } = this.clock();
    if (run.kind === 'brief') {
      const lines = collectBrief(store, this.clock());
      store.addMessage(this.briefFor(run, lines, null), now);
      return dropLines(store, lines);
    }
    const job = run.jobId === null ? null : store.job(run.jobId);
    if (job === null) return;
    const outcome = { ok: false, why: 'Portato closed two times while it ran.' } as const;
    const verdict = this.judged(job, run, outcome);
    if (verdict.to === 'message') store.addMessage(messageFor(job, run, verdict, outcome), now);
    store.patchJob(job.id, this.patchAfter(job, run, verdict));
    this.forgetSeen(run);
  }

  send(): void {
    sendDue(this.deps.store, this.deps.notices, this.deps.now());
  }
}

const ENDED = { state: 'ended', nextAt: null, pausedUntil: null } satisfies JobPatch;

/** The job is over with this run: a task, and a plan with one time that came. A draft waits for the user. */
function endsWith(job: JobRow): boolean {
  if (job.state !== 'on' && job.state !== 'paused') return false;
  return job.kind === 'task' || (job.plan.type === 'once' && job.nextAt === null);
}

function endOf(verdict: Verdict, at: number): Pick<RunEnd, 'at' | 'state' | 'result' | 'why'> {
  if (verdict.to === 'brief') return { at, state: 'done', result: 'brief', why: `Kept for the brief. ${verdict.why}` };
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

/** `Monday 21 December at 17:00`. */
export function momentWords(at: number, now: number, zone: string): string {
  const { date, time } = localOf(at, zone);
  return `${dayInWords(date, partsOf(dateIn(now, zone)).year)} at ${time}`;
}

function reminderText(run: PersonalRun, planned: number | null, now: number, zone: string): string {
  if (planned === null) return 'You asked for this reminder now.';
  if (run.cause !== 'late') return `Reminder for ${localOf(planned, zone).time}.`;
  return `It was for ${momentWords(planned, now, zone)}. This computer was off or asleep then.`;
}

function dropLines(store: PersonalStore, lines: readonly BriefLine[]): void {
  const ids = lines.flatMap((line) => (line.itemId === null ? [] : [line.itemId]));
  if (ids.length > 0) store.dropBriefItems(ids);
}
