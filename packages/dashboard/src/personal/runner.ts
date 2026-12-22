/**
 * Background runs, one at a time: which one is next, whether it may start, what it is told, and what its end means. The
 * user comes first: a run gives way and waits again in its own place. Everything it was meant to do is in the store, so
 * a run cut by a crash starts again.
 */

import { BRIEF_LATE_MAX_MS, briefData, collectBrief, type BriefLine } from './brief.js';
import { clockLines } from './day-words.js';
import type { GateInput } from './gate.js';
import { inParts, NO_DATA, toldLastTime } from './job-data.js';
import { Looks } from './looks.js';
import {
  BRIEF_POINTS,
  firstSources,
  readBriefOutput,
  readRunOutput,
  readRunText,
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
import type { JobReads, PersonalNow, PersonalRun, PersonalSettings, PersonalSource, WaitReason } from './types.js';
import { dateIn, dayLabel, momentLabel } from './zone-time.js';

const MINUTE_MS = 60_000;
export const RUN_LIMITS = { turns: 12, ms: 5 * MINUTE_MS } as const;
export const TASK_LIMITS = { turns: 30, ms: 15 * MINUTE_MS } as const;
/** A run whose session could not start tries again after these waits, then it has failed. */
const RETRY_MS = [MINUTE_MS, 5 * MINUTE_MS, 15 * MINUTE_MS];
/** A brief waits this long for the engine, then the app writes it. */
const BRIEF_WAIT_MS = 15 * MINUTE_MS;
const RULES_MAX = 30;
/** Sources of a monitor's message when the model named none. */
const SOURCES_SHOWN = 3;
/** Pages the Activity page shows for a run whose result names none. */
const SOURCES_KEPT = 8;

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
  private readonly retries = new Map<string, { tries: number; at: number }>();
  /** Runs that waited when the user pressed Run now. */
  private readonly pressed = new Set<string>();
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
    this.looks.open();
    for (const run of this.store.openRuns()) {
      if (run.state === 'running') {
        if (this.store.requeueRun(run.id, true) === null) {
          this.ends.lost(run);
          continue;
        }
      }
      this.lookFor(run);
    }
    this.ends.send();
    this.pump();
  }

  /** For quit: the run keeps its place and starts again with the app. The store may close after it. */
  async close(): Promise<void> {
    this.isOpen = false;
    this.stopLive({ by: 'quit' });
    await Promise.all([this.live?.done, this.looks.close()]);
  }

  /** Personal goes off: nothing that waits comes later. */
  async off(): Promise<void> {
    const why = 'Personal was turned off.';
    this.isOpen = false;
    this.stopLive({ by: 'person', why });
    await Promise.all([this.live?.done, this.looks.close()]);
    for (const run of this.store.openRuns()) this.ends.cancel(run, why);
    this.forgetWaiting();
    this.moved();
  }

  private forgetWaiting(): void {
    this.blocked = null;
    this.retries.clear();
    this.pressed.clear();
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
  dropJob(jobId: string, why = 'The job was stopped.'): void {
    this.looks.drop(jobId);
    for (const run of this.store.openRuns()) {
      if (run.jobId !== jobId || run.id === this.live?.run.id) continue;
      this.ends.cancel(run, why);
      this.over.add(run.id);
    }
    if (this.live?.run.jobId === jobId) this.stopLive({ by: 'person', why });
    this.ends.dropSeen(jobId);
    this.moved();
  }

  /** The user's Stop. */
  stopRun(runId: string): PersonalRun | null {
    const run = this.store.run(runId);
    if (run === null) return null;
    if (this.live?.run.id === runId) this.stopLive({ by: 'person', why: 'You stopped it.' });
    else if (run.state === 'waiting') {
      this.looks.dropRun(runId);
      this.ends.cancel(run, 'You stopped it.');
      this.moved();
    }
    return this.store.run(runId);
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
    const open = this.store.openRuns().find((run) => run.jobId === jobId);
    if (open !== undefined) {
      this.pressed.add(open.id);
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

  /** How many runs wait for the engine, and for what. Null when nothing waits, or only for the run before it. */
  waiting(): PersonalNow['waiting'] {
    if (this.blocked === null) return null;
    const count = this.store.openRuns().filter((run) => run.state === 'waiting' && this.isAllowed(run)).length;
    return count === 0 ? null : { count, why: this.blocked };
  }

  waitReason(jobId: string): WaitReason | null {
    const isWaiting = this.store.openRuns().some((run) => run.jobId === jobId && run.state === 'waiting');
    return this.looks.waitReason(jobId) ?? (isWaiting ? this.blocked : null);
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
    if (due.length > 0) this.ends.send();
  }

  private isAsked(run: PersonalRun): boolean {
    return run.kind === 'task' || run.cause === 'person' || this.pressed.has(run.id);
  }

  private isAllowed(run: PersonalRun): boolean {
    return this.isAsked(run) || !this.options.isPaused();
  }

  /** Tasks and Run now come first, then the brief, then the oldest. */
  private nextRun(): PersonalRun | null {
    const now = this.options.now();
    const rank = (run: PersonalRun): number => (this.isAsked(run) ? 0 : run.kind === 'brief' ? 1 : 2);
    const ready = this.store
      .openRuns()
      .filter((run) => run.state === 'waiting' && run.kind !== 'tidy' && !this.over.has(run.id) && this.isAllowed(run))
      .filter((run) => (this.retries.get(run.id)?.at ?? 0) <= now)
      .sort((a, b) => rank(a) - rank(b) || a.createdAt - b.createdAt);
    return ready.find((run) => !this.needsLook(run)) ?? null;
  }

  private async tryStart(run: PersonalRun): Promise<void> {
    const job = run.jobId === null ? null : this.store.job(run.jobId);
    if (run.kind !== 'brief' && job === null) return this.leave(run, 'The job is gone.');
    if (this.isTooLate(run)) return this.leave(run, 'Its time was too long ago.', 'missed');
    const lines = run.kind === 'brief' ? collectBrief(this.store, this.ends.clock()) : [];
    if (run.kind === 'brief' && lines.length <= BRIEF_POINTS) return this.writeBrief(run, lines);
    if (job !== null && job.reads === 'web' && job.kind !== 'monitor' && this.options.webRules() === null) {
      this.ends.finish(run, { ok: false, why: 'Web search is off. You can set it up in Settings, Web search.' });
      this.ends.send();
      return this.goOn(run);
    }
    const gate = await this.options.mayRun({ mayUseBattery: this.options.settings().onBattery || this.isAsked(run) });
    if (!this.isOpen) return;
    // The user may have stopped, paused or deleted it during the question.
    const isStill = this.store.run(run.id)?.state === 'waiting' && !this.over.has(run.id) && this.isAllowed(run);
    if (!isStill) return this.goOn();
    if (gate.free) return this.start(run, job, lines, gate.modelId);
    if (run.kind === 'brief' && this.isTooLongFor(run, gate.why)) return this.writeBrief(run, lines);
    this.block(gate.why);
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

  private leave(run: PersonalRun, why: string, result?: 'missed'): void {
    this.ends.cancel(run, why, result);
    this.goOn(run);
  }

  /** It waited for the engine, or for the app to start again, longer than its result is worth. */
  private isTooLate(run: PersonalRun): boolean {
    const planned = plannedAt(this.store.runInput(run.id)?.slot ?? '');
    if (planned === null || this.isAsked(run)) return false;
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
    this.moved();
  }

  // ---- One run ---------------------------------------------------------------------------------------------------

  private start(run: PersonalRun, job: JobRow | null, lines: BriefLine[], modelId: string): void {
    this.block(null);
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
      step: 'Starts',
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

  private dataOf(job: JobRow, input: string | null): string {
    return `${input ?? NO_DATA}\n\n${toldLastTime(this.ends.lastTold(job.id), this.ends.clock())}`;
  }

  private async work(live: LiveRun, input: HostRunInput): Promise<void> {
    let end: HostRunEnd;
    try {
      end = await this.options.host.run(input);
    } catch {
      end = {
        sessionId: live.sessionId,
        outcome: 'interrupted',
        value: null,
        text: null,
        cut: null,
        error: 'host',
        pages: [],
        tokens: null,
      };
    }
    this.live = null;
    try {
      this.ended(live, end);
    } catch {
      this.fault('run-end');
    }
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
      prompt: this.promptOf(live, slot, reads),
      addresses: reads === 'web' && job !== null ? addressesOf(job, live.sources) : [],
      web: reads === 'web',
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
      onStep: (tool) => {
        const step = stepWords(tool);
        if (step === live.step) return;
        live.step = step;
        this.moved();
      },
    };
  }

  private promptOf(live: LiveRun, slot: string, reads: JobReads): string {
    const { run, job } = live;
    const settings = this.options.settings();
    const clock = this.ends.clock();
    // The notes of the user never meet the web in one run.
    const rules = reads === 'web' ? [] : this.store.notes({ kind: 'rule' });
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
    if (stop?.by === 'person') {
      this.over.add(run.id);
      return this.ends.cancel(run, stop.why);
    }
    // It was done before the stop reached it.
    const isDone = end.outcome === 'completed' && end.value !== null && end.value !== undefined;
    if (stop !== null && !isDone) {
      if (stop.by !== 'quit') this.waitAgain(live);
      return;
    }
    if (end.outcome === 'not-started' && this.triesAgain(run)) return this.waitAgain(live);
    this.over.add(run.id);
    if (live.job === null) this.briefEnded(live, end);
    else {
      this.ends.finish(run, this.outcomeOf(live, live.job, end), {
        sources: firstSources(end.pages, SOURCES_KEPT),
        tokens: end.tokens,
        byHand: this.isAsked(run),
      });
    }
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
    const read = live.asked ? readBriefOutput(end.value, live.lines.length, this.contextOf(live, end)) : null;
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
    const output =
      readRunOutput(end.value, context) ?? (hasLastWords(job, end) ? readRunText(end.text!, context) : null);
    if (output === null)
      return { ok: false, why: failWords(end, job.kind === 'task' ? TASK_LIMITS.ms : RUN_LIMITS.ms) };
    if (job.kind !== 'monitor') return { ok: true, output };
    if (!live.asked) return { ok: false, why: 'The run did not read what had changed.' };
    // The page of the change is the source, also when the model named none.
    const sources = output.sources.length > 0 ? output.sources : firstSources(live.sources, SOURCES_SHOWN);
    return { ok: true, output: { ...output, sources } };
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

  private fault(where: string): void {
    this.options.onFault?.(where);
  }
}

/** A task that ended without a value still tells what it wrote; the user waits for it. */
function hasLastWords(job: JobRow, end: HostRunEnd): boolean {
  if (job.kind !== 'task' || end.text === null || end.error !== null) return false;
  return end.outcome === 'completed' || end.outcome === 'output-limit' || end.cut !== null;
}

function failWords(end: HostRunEnd, maxMs: number): string {
  if (end.cut === 'time' || end.outcome === 'turn-timeout') return `It took longer than ${maxMs / MINUTE_MS} minutes.`;
  if (end.cut === 'steps' || end.outcome === 'tool-loop') return 'It needed more steps than a run may take.';
  switch (end.outcome) {
    case 'not-started':
      return end.error === 'no-web' ? 'Web search was not ready.' : 'The agent could not start.';
    case 'inference-lost':
      return 'The engine stopped during the run.';
    case 'agent-crashed':
      return 'The agent stopped during the run.';
    case 'model-error':
      return 'The model could not answer.';
    case 'no-model':
      return 'There was no model to run on.';
    case 'completed':
    case 'output-limit':
      return 'The model gave no result in the asked form.';
    default:
      return 'The run ended without a result.';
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

const STEP_WORDS: Readonly<Record<string, string>> = {
  job_data: 'Reads the data of the job',
  web_search: 'Searches the web',
  web_fetch: 'Reads a page',
  memory_search: 'Looks in memory',
  jobs_list: 'Looks at your jobs',
  activity_read: 'Looks at the activity',
  StructuredOutput: 'Writes the result',
};

/** What a tool call means to the user. The name may have its server in front of it. */
function stepWords(tool: string): string {
  const name = tool.slice(tool.lastIndexOf('__') + (tool.includes('__') ? 2 : 0));
  return Object.hasOwn(STEP_WORDS, name) ? STEP_WORDS[name]! : 'Works';
}
