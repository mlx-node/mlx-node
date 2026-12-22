/**
 * Personal without an agent: its store is the real one in a folder of its own, its routes are the real ones, and rules
 * play the agent, the runs and the monitors. Dev only.
 *
 * `/personal?personal=<names>` picks the start for one browser tab, and the tab keeps it until `?personal=` is empty.
 * `MLX_DEV_PERSONAL` picks it for every other tab. Names go together with commas:
 * - `full` or nothing: a week of a thread, all kinds of messages, jobs with a history, a run that works now.
 * - `first-run`: not set up yet. `off`: set up and off. `paused`: paused for two hours. `empty`: set up, nothing in it.
 * - `engine-off`: the engine is stopped, and two jobs wait. `no-model`: no chat model on this computer.
 * - `locked`, `unreadable`, `newer`: the store does not open. Set it aside works for `unreadable`.
 * - `slow`: each call takes 1.5 s. `fail`: each write fails. `broken`: each list fails to load.
 * - `none`: a computer whose app has no Personal.
 *
 * All tabs of one name share one Personal; `full:two` is another one with the same start.
 *
 * What a message does: "remind me" sets a reminder ("in a minute": in one minute), "watch" and "tell me when" make a
 * monitor to confirm, "every" a routine to confirm, "rather" changes the newest one that waits, "compare" and
 * "background" a run of 12 s that ends with a message, "remember", "always", "never" and "I am" a note, "forget" forgets
 * the newest note, "slow" answers after 20 s, "fail" fails, "notset" promises a reminder and sets none, "fresh" begins
 * the next session with this message.
 */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { MainApiContext } from '../../src/api/context.js';
import { dispatchMain } from '../../src/api/dispatch.js';
import { ApiError, toFailure, type ApiResponse } from '../../src/api/errors.js';
import type { ChatHostEvent, ChatHostState, ConversationEvent } from '../../src/chat/types.js';
import { whenAt } from '../../src/personal/day-words.js';
import { storedOutput } from '../../src/personal/output.js';
import { firstTime, nextTimes, planProblem, planWords, timeAfter } from '../../src/personal/plan.js';
import type { JobRow, MessageRow, PersonalApi, PersonalStore, Rev, ThreadPrompt } from '../../src/personal/ports.js';
import { NO_JOB, NO_RUN } from '../../src/personal/service/jobs.js';
import { defaultPersonalSettings } from '../../src/personal/settings.js';
import { openPersonalStore } from '../../src/personal/store/open.js';
import type {
  ActivityFilter,
  ComingItem,
  JobInput,
  JobPreview,
  MessageAnswer,
  NeedItem,
  NoteChange,
  NoteInput,
  PersonalJob,
  PersonalMessage,
  PersonalNote,
  PersonalRun,
  PersonalSettings,
  PersonalStart,
  PersonalState,
  PersonalThread,
  PersonalToday,
  ThreadHit,
  ThreadPartBody,
  WaitReason,
  When,
} from '../../src/personal/types.js';
import { dateIn, momentAt, addDays, startOfDay, zoneOf } from '../../src/personal/zone-time.js';
import type { RpcRuntime } from '../../src/rpc/host.js';
import type { ChatScope } from '../../src/rpc/protocol.js';
import type { ApiCall } from '../../src/runtime.js';
import {
  DAY,
  HOUR,
  MODEL,
  message,
  runSession,
  seedPersonal,
  type FakeSession,
  type SeedContext,
} from './fake-personal-data.js';
import { FakeThread, LONG_RUN_MS, RUN_MS, RUN_PAGES } from './fake-personal-thread.js';

type Problem = NonNullable<PersonalState['problem']>;

const PROBLEMS: readonly Problem[] = ['locked', 'unreadable', 'newer'];
const NAMES = [
  'full',
  'first-run',
  'off',
  'paused',
  'empty',
  'engine-off',
  'no-model',
  'slow',
  'fail',
  'broken',
  'none',
];
const SLOW_MS = 1_500;
const FAIL_MS = 400;
const TICK_MS = 1_000;
const PAGE = 20;
const STEPS = ['Starts', 'Searches the web', 'Reads a page', 'Writes the result'];
const REVS: readonly Rev[] = ['thread', 'messages', 'jobs', 'notes', 'activity', 'settings'];

/** A run that works: `endsAt` is when the clock ends it. */
interface Work {
  runId: string;
  startedAt: number;
  endsAt: number;
}

/** Takes one row more than a page and says whether there was one. */
function paged<Row>(rows: Row[], limit: number): { rows: Row[]; hasMore: boolean } {
  return { rows: rows.slice(0, limit), hasMore: rows.length > limit };
}

function found<Row>(row: Row | null, sentence: string): Row {
  if (row === null) throw ApiError.notFound(sentence);
  return row;
}

export class FakePersonal implements PersonalApi {
  private store!: PersonalStore;
  private thread_!: FakeThread;
  private sessions = new Map<string, FakeSession>();
  private saved: PersonalSettings = defaultPersonalSettings();
  private on = true;
  private isSetUp = true;
  private problem: Problem | null = null;
  private isPaused = false;
  private pausedUntil: number | null = null;
  private notSet: PersonalState['notSet'] = null;
  private work: Work | null = null;
  private readonly rev: PersonalState['rev'];
  private readonly listeners = new Set<(state: PersonalState) => void>();
  private readonly dirs: string[] = [];
  private readonly clock: NodeJS.Timeout;

  constructor(private readonly names: ReadonlySet<string>) {
    const start = Date.now();
    this.rev = { thread: start, messages: start, jobs: start, notes: start, activity: start, settings: start };
    this.saved.modelId = MODEL;
    this.problem = PROBLEMS.find((name) => names.has(name)) ?? null;
    const isFull = !names.has('empty') && !names.has('first-run') && this.problem === null;
    this.open(isFull);
    if (names.has('first-run')) this.on = this.isSetUp = false;
    if (names.has('off')) this.on = false;
    if (names.has('paused')) {
      this.isPaused = true;
      this.pausedUntil = start + 2 * HOUR;
    }
    if (isFull) this.tick(LONG_RUN_MS);
    this.clock = setInterval(() => this.tick(), TICK_MS);
    this.clock.unref();
  }

  // ---- Its store, its state

  private open(isFull: boolean): void {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-dev-personal-'));
    if (this.dirs.length === 0) {
      process.once('exit', () => {
        for (const path of this.dirs) rmSync(path, { recursive: true, force: true });
      });
    }
    this.dirs.push(dir);
    const zone = zoneOf(null);
    const clock = { now: Date.now(), isSeeding: isFull };
    const opened = openPersonalStore({
      dir,
      now: () => (clock.isSeeding ? clock.now : Date.now()),
      dayOf: (at) => dateIn(at, zone),
    });
    if ('problem' in opened) throw new Error(`the store of the fake Personal does not open: ${opened.problem}`);
    this.store = opened.store;
    this.sessions = new Map();
    const context: SeedContext = { store: this.store, clock, zone, sessions: this.sessions };
    if (isFull) seedPersonal(context);
    clock.isSeeding = false;
    this.store.onChange = (moved) => this.move(moved);
    this.thread_ = new FakeThread({
      store: this.store,
      sessions: this.sessions,
      zone: () => this.zone(),
      moved: () => this.move([]),
      notSet: (value) => {
        this.notSet = value;
        this.move([]);
      },
      tick: () => this.tick(),
    });
  }

  private zone(): string {
    return zoneOf(this.saved.timeZone);
  }

  private move(moved: Iterable<Rev>): void {
    for (const name of moved) this.rev[name] += 1;
    const state = this.state();
    for (const listener of this.listeners) listener(state);
  }

  private blocked(): WaitReason | null {
    return this.names.has('engine-off') ? 'engine-off' : this.names.has('no-model') ? 'no-model' : null;
  }

  state(): PersonalState {
    const works = this.on && this.problem === null;
    const run = works && this.work !== null ? this.store.run(this.work.runId) : null;
    const { turn, liveId } = this.thread_;
    const waiting = works ? this.store.openRuns().filter((item) => item.state === 'waiting').length : 0;
    return {
      on: this.on,
      isSetUp: this.isSetUp,
      problem: this.problem,
      agentName: this.saved.agentName,
      zone: this.zone(),
      isPaused: this.isPaused,
      pausedUntil: this.pausedUntil,
      conversationId: works ? liveId : null,
      now: {
        turn: turn === null || liveId === null ? null : { conversationId: liveId, startedAt: turn.startedAt },
        running:
          run === null
            ? null
            : {
                runId: run.id,
                jobId: run.jobId,
                kind: run.kind,
                title: run.title,
                startedAt: this.work!.startedAt,
                step: STEPS[Math.floor((Date.now() - this.work!.startedAt) / 4_000) % STEPS.length]!,
              },
        waiting: waiting === 0 ? null : { count: waiting, why: this.blocked() ?? 'busy' },
        next: works ? (this.coming()[0] ?? null) : null,
      },
      needs: works ? this.needs().length : 0,
      unread: works ? this.store.unread(50) : [],
      notSet: works ? this.notSet : null,
      engineElsewhere: null,
      rev: { ...this.rev },
    };
  }

  watch(send: (state: PersonalState) => void): () => void {
    this.listeners.add(send);
    send(this.state());
    return () => this.listeners.delete(send);
  }

  settings(): PersonalSettings {
    return structuredClone(this.saved);
  }

  setSettings(patch: Partial<PersonalSettings>): PersonalSettings {
    Object.assign(this.saved, patch);
    this.move(['settings']);
    return this.settings();
  }

  start(input: PersonalStart): PersonalState {
    Object.assign(this.saved, input);
    const isFirst = !this.isSetUp;
    this.on = this.isSetUp = true;
    if (isFirst) {
      const text = `I am ${this.saved.agentName}. I remember what you tell me, remind you, watch pages and prepare things.`;
      this.store.addMessage(message({ kind: 'hello', title: 'Hello', text }), Date.now());
    }
    this.move(['settings']);
    return this.state();
  }

  async power(on: boolean): Promise<PersonalState> {
    if (!on) this.stopWork('You turned Personal off.');
    this.on = on;
    this.move(['settings']);
    return this.state();
  }

  pause(until: When | null): PersonalState {
    this.isPaused = true;
    this.pausedUntil = until === null ? null : this.at(until);
    this.stopWork('You paused Personal.');
    this.move(['jobs']);
    return this.state();
  }

  resume(): PersonalState {
    this.isPaused = false;
    this.pausedUntil = null;
    this.move(['jobs']);
    return this.state();
  }

  async reset(what: 'memory' | 'all' | 'aside'): Promise<PersonalState> {
    if (what === 'aside') this.problem = null;
    if (what === 'memory') this.store.reset('memory');
    else {
      this.work = null;
      this.thread_.drop();
      this.store.close();
      this.open(false);
    }
    if (what === 'all') {
      this.on = this.isSetUp = this.isPaused = false;
      this.saved = { ...defaultPersonalSettings(), modelId: MODEL };
    }
    this.move(REVS);
    return this.state();
  }

  typing(): void {}

  today(): PersonalToday {
    const dayStart = startOfDay(dateIn(Date.now(), this.zone()), this.zone());
    const brief = this.store.messages({ limit: 200, since: dayStart }).find((item) => item.kind === 'brief');
    const monitors = this.store.jobs({ kinds: ['monitor'], states: ['on'] });
    const newest = (times: Array<number | null>): number | null => {
      const known = times.filter((at) => at !== null);
      return known.length === 0 ? null : Math.max(...known);
    };
    return {
      brief: brief === undefined ? null : this.wireMessage(brief),
      needs: this.needs(),
      comingUp: this.coming(true),
      watching: {
        count: monitors.length,
        checkedAt: newest(monitors.map((job) => job.checkedAt)),
        changedAt: newest(monitors.map((job) => job.changedAt)),
      },
    };
  }

  private needs(): NeedItem[] {
    const items: NeedItem[] = [];
    for (const job of this.store.jobs()) {
      const row = { title: job.title, at: job.updatedAt, jobId: job.id, messageId: null };
      if (job.state === 'draft') {
        items.push({ ...row, id: `draft:${job.id}`, kind: 'draft', detail: `Turn on this ${job.kind}?` });
      } else if (job.proposal !== null) {
        items.push({ ...row, id: `change:${job.id}`, kind: 'change', detail: 'Change this job?' });
      } else if (job.state === 'paused' && job.problem !== null) {
        items.push({ ...row, id: `problem:${job.id}`, kind: 'problem', detail: job.problem });
      }
    }
    for (const item of this.store.messages({ limit: 200, open: true })) {
      const isDue = item.actBy !== null && item.actBy > Date.now();
      if (item.question === null && !isDue && item.kind !== 'reminder') continue;
      items.push({
        id: `message:${item.id}`,
        kind: 'message',
        title: item.title,
        detail: item.question ?? item.text,
        at: item.at,
        jobId: item.jobId,
        messageId: item.id,
        asks: item.question !== null,
      });
    }
    return items.sort((a, b) => b.at - a.at);
  }

  /** `all`: with the messages that the user put off. They are not the next thing that the agent does. */
  private coming(all = false): ComingItem[] {
    const now = Date.now();
    const zone = this.zone();
    const items: ComingItem[] = [];
    for (const job of this.store.jobs({ kinds: ['routine', 'reminder', 'task'], states: ['on'] })) {
      if (job.nextAt !== null && job.nextAt > now) {
        items.push({ jobId: job.id, kind: job.kind, title: job.title, at: job.nextAt });
      }
    }
    if (this.saved.brief.on) {
      const today = momentAt(dateIn(now, zone), this.saved.brief.time, zone);
      const at = today > now ? today : momentAt(addDays(dateIn(now, zone), 1), this.saved.brief.time, zone);
      items.push({ jobId: null, kind: 'brief', title: 'Morning brief', at });
    }
    for (const { id, jobId, kind, title, laterUntil } of all ? this.store.messages({ limit: 200, later: true }) : []) {
      const shown = kind === 'problem' || kind === 'hello' ? 'reminder' : kind;
      items.push({ jobId, kind: shown, title, at: laterUntil!, messageId: id });
    }
    return items
      .filter((item) => item.at < now + 2 * DAY)
      .sort((a, b) => a.at - b.at)
      .slice(0, 8);
  }

  // ---- The thread

  thread(before?: string): PersonalThread {
    const { rows, hasMore } = paged(this.store.sessions(PAGE + 1, before), PAGE);
    return {
      parts: rows.map(({ sessionId, startedAt, endedAt, why, closedFiles }) => ({
        sessionId,
        startedAt,
        endedAt,
        why,
        closedFiles,
      })),
      hasMore,
    };
  }

  async threadPart(id: string): Promise<ThreadPartBody> {
    const all = this.store.sessions(500);
    const index = all.findIndex((part) => part.sessionId === id);
    if (index === -1) throw ApiError.notFound('This part of the conversation is gone.');
    const { sessionId, startedAt, endedAt, why, closedFiles } = all[index]!;
    const messages = this.store.messages({
      limit: 500,
      since: index === all.length - 1 ? 0 : startedAt,
      until: index === 0 ? undefined : all[index - 1]!.startedAt,
    });
    return {
      part: { sessionId, startedAt, endedAt, why, closedFiles },
      ...this.thread_.body(id),
      messages: messages.reverse().map((item) => this.wireMessage(item)),
      transcriptError: null,
    };
  }

  async deletePart(id: string): Promise<void> {
    if (!this.store.dropSession(id)) throw ApiError.notFound('This part of the conversation is gone.');
    this.sessions.delete(id);
    if (this.thread_.liveId === id) this.thread_.drop();
  }

  search(query: string, before?: number): { hits: ThreadHit[]; hasMore: boolean } {
    const { rows, hasMore } = paged(this.store.findSaid(query, { limit: PAGE + 1, before }), PAGE);
    return { hits: rows, hasMore };
  }

  async prompt(input: ThreadPrompt): ReturnType<PersonalApi['prompt']> {
    const why = this.blocked();
    if (why === 'engine-off') throw ApiError.conflict('The inference server is not running.', 'engine-stopped');
    if (why === 'no-model') throw ApiError.conflict('There is no chat model on this computer.', 'no-model');
    return this.thread_.prompt(input);
  }

  watchThread(sessionId: string, send: (event: ConversationEvent) => void): (() => void) | null {
    return this.thread_.watch(sessionId, send);
  }

  /** The chat routes that take the live session; null for every other call. */
  async threadCall(call: ApiCall): Promise<ApiResponse | null> {
    const [, api, chat, conversations, id, ...rest] = call.path.split('?')[0]!.split('/');
    if (api !== 'api' || chat !== 'chat' || conversations !== 'conversations') return null;
    if (id === undefined || !this.sessions.has(id)) return null;
    const does = `${call.method.toUpperCase()} ${rest.join('/')}`;
    const isLive = id === this.thread_.liveId;
    try {
      if (isLive && does === 'POST cancel') this.thread_.cancel();
      else if (isLive && does === 'POST queue/release') this.thread_.release();
      else if (isLive && does === 'DELETE queue') this.thread_.queueRemove(null);
      else if (isLive && rest[0] === 'queue' && rest.length === 2 && call.method.toUpperCase() === 'DELETE') {
        this.thread_.queueRemove(rest[1]!);
      } else if (isLive && rest[0] === 'queue' && rest.length === 2 && call.method.toUpperCase() === 'PATCH') {
        this.thread_.queueSet(rest[1]!, (call.body ?? {}) as { text?: unknown; editing?: unknown });
      } else throw ApiError.conflict('This chat belongs to Personal.', 'personal-session');
      return { ok: true, status: 200, body: {} };
    } catch (error) {
      return toFailure(error);
    }
  }

  // ---- Messages

  private wireMessage({ counts: _counts, notifiedAt: _notifiedAt, ...wire }: MessageRow): PersonalMessage {
    return wire;
  }

  private at(when: When): number {
    return whenAt(when, { now: Date.now(), zone: this.zone() }, this.saved.quiet);
  }

  messages({ limit = 30, before }: { limit?: number; before?: string }): ReturnType<PersonalApi['messages']> {
    const { rows, hasMore } = paged(this.store.messages({ limit: limit + 1, before }), limit);
    return { messages: rows.map((item) => this.wireMessage(item)), hasMore };
  }

  message(id: string): PersonalMessage {
    return this.wireMessage(found(this.store.message(id), 'This message is gone.'));
  }

  readMessages(ids: readonly string[]): void {
    this.store.readMessages(ids, Date.now());
  }

  answerMessage(id: string, answer: MessageAnswer, until?: When): PersonalMessage {
    const more = until === undefined ? {} : { until: this.at(until) };
    return this.wireMessage(found(this.store.answerMessage(id, answer, Date.now(), more), 'This message is gone.'));
  }

  doneMessages(ids: readonly string[]): void {
    for (const id of ids) this.store.answerMessage(id, 'done', Date.now());
  }

  // ---- Jobs and runs

  private wireJob({
    seen: _seen,
    addresses: _addresses,
    sessionId: _session,
    fails: _fails,
    ...job
  }: JobRow): PersonalJob {
    const now = Date.now();
    const zone = this.zone();
    const words = (input: JobInput): string =>
      input.plan.type === 'once' && input.plan.at === 0 ? 'At once' : planWords(input.plan, now, zone);
    const runs = this.store.runsOf(job.id, 20);
    const live = runs.find((run) => run.endedAt === null) ?? null;
    return {
      ...job,
      when: words(job),
      proposal: job.proposal === null ? null : { ...job.proposal, when: words(job.proposal.input) },
      live,
      waiting: live?.state === 'waiting' ? (this.blocked() ?? 'busy') : null,
      looksToday: this.store.looksOf(job.id, dateIn(now, zone)),
      last: runs.find((run) => run.endedAt !== null) ?? null,
      ticks: this.store.ticks(job.id),
    };
  }

  private row(id: string): JobRow {
    return found(this.store.job(id), NO_JOB);
  }

  jobs(): PersonalJob[] {
    const ended = this.store.endedJobs(PAGE).filter((job) => job.updatedAt >= Date.now() - 7 * DAY);
    return [...this.store.jobs({ states: ['draft', 'on', 'paused'] }), ...ended].map((job) => this.wireJob(job));
  }

  endedJobs(before?: string): { jobs: PersonalJob[]; hasMore: boolean } {
    const { rows, hasMore } = paged(this.store.endedJobs(PAGE + 1, before), PAGE);
    return { jobs: rows.map((job) => this.wireJob(job)), hasMore };
  }

  job(id: string): { job: PersonalJob; runs: PersonalRun[] } {
    return { job: this.wireJob(this.row(id)), runs: this.store.runsOf(id, 30) };
  }

  private check(input: JobInput): void {
    const problem = planProblem(input, Date.now(), this.zone());
    if (problem !== null) throw ApiError.unprocessable(problem);
  }

  async addJob(input: JobInput): Promise<PersonalJob> {
    this.check(input);
    const nextAt = firstTime(input, Date.now(), this.zone());
    const made = this.store.addJob({ ...input, state: 'on', by: 'person', quote: null, sessionId: null, nextAt });
    return this.wireJob(made);
  }

  async previewJob(input: JobInput): Promise<JobPreview> {
    const now = Date.now();
    const zone = this.zone();
    const problem = planProblem(input, now, zone);
    if (problem !== null) return { when: '', next: [], problem };
    const isAtOnce = input.plan.type === 'once' && input.plan.at <= now;
    const url = input.target !== null && 'url' in input.target ? input.target.url : null;
    return {
      when: isAtOnce ? 'At once' : planWords(input.plan, now, zone),
      next: isAtOnce ? [now] : nextTimes(input.plan, now, zone),
      problem: url === null || url.includes('.') ? null : 'This is not a web address.',
    };
  }

  async patchJob(id: string, patch: Partial<JobInput>): Promise<PersonalJob> {
    const job = this.row(id);
    if (patch.plan !== undefined) this.check({ ...job, ...patch });
    const nextAt =
      patch.plan === undefined || job.state !== 'on'
        ? job.nextAt
        : firstTime({ ...job, ...patch }, Date.now(), this.zone());
    return this.wireJob(found(this.store.patchJob(id, { ...patch, nextAt, problem: null }), NO_JOB));
  }

  setJobState(id: string, state: 'on' | 'paused' | 'ended', until?: When): PersonalJob {
    const job = this.row(id);
    if (state === 'on') this.check(job.kind === 'task' ? { ...job, plan: { type: 'once', at: 0 } } : job);
    const patched = this.store.patchJob(id, {
      state,
      pausedUntil: state === 'paused' && until !== undefined ? this.at(until) : null,
      nextAt: state === 'on' ? firstTime(job, Date.now(), this.zone()) : null,
      problem: null,
      fails: 0,
    });
    return this.wireJob(found(patched, NO_JOB));
  }

  answerProposal(id: string, accept: boolean, seen: number): PersonalJob {
    const job = this.row(id);
    if (job.updatedAt !== seen) throw ApiError.conflict('This changed since you opened it. Look again.', 'moved');
    if (job.state === 'draft') return this.setJobState(id, accept ? 'on' : 'ended');
    if (job.proposal === null) throw ApiError.conflict('This change was answered already.', 'moved');
    const change = accept
      ? { ...job.proposal.input, nextAt: firstTime(job.proposal.input, Date.now(), this.zone()) }
      : {};
    return this.wireJob(found(this.store.patchJob(id, { ...change, proposal: null }), NO_JOB));
  }

  deleteJob(id: string): void {
    this.row(id);
    if (this.store.runsOf(id, 5).some((run) => run.id === this.work?.runId)) this.work = null;
    this.store.deleteJob(id);
  }

  restoreJob(id: string): PersonalJob {
    return this.wireJob(found(this.store.restoreJob(id), NO_JOB));
  }

  runJob(id: string): PersonalRun {
    const job = this.row(id);
    const open = this.store.runsOf(id, 5).find((run) => run.endedAt === null);
    if (open !== undefined) return open;
    const run = found(this.claim(job, 'person'), NO_JOB);
    this.tick();
    return this.store.run(run.id) ?? run;
  }

  async run(id: string): ReturnType<PersonalApi['run']> {
    const run = found(this.store.run(id), NO_RUN);
    const message_ = run.messageId === null ? null : this.store.message(run.messageId);
    const session = run.sessionId === null ? undefined : this.sessions.get(run.sessionId);
    return {
      run,
      message: message_ === null ? null : this.wireMessage(message_),
      output: message_ === null ? storedOutput(this.store.runOutput(run.id)) : null,
      entries: session?.entries ?? [],
    };
  }

  stopRun(id: string): PersonalRun {
    const run = found(this.store.run(id), NO_RUN);
    if (run.endedAt !== null) return run;
    if (this.work?.runId === id) this.work = null;
    this.store.finishRun(
      id,
      { at: Date.now(), state: 'cancelled', result: 'cancelled', why: 'You stopped it.' },
      this.nextOf(run),
    );
    return found(this.store.run(id), NO_RUN);
  }

  private stopWork(why: string): void {
    if (this.work === null) return;
    const { runId } = this.work;
    this.work = null;
    this.store.finishRun(runId, { at: Date.now(), state: 'cancelled', result: 'cancelled', why });
  }

  private claim(job: JobRow, cause: PersonalRun['cause']): PersonalRun | null {
    const now = Date.now();
    const nextAt = cause === 'person' ? job.nextAt : timeAfter(job.plan, job.nextAt ?? now, now, this.zone());
    return this.store.claimRun(
      {
        jobId: job.id,
        kind: job.kind,
        title: job.title,
        cause,
        slot: `${cause}:${now}`,
        at: now,
        input: null,
        sources: [],
      },
      { nextAt },
    );
  }

  /** What happens to the job of a run that ended: a job that comes once is over. */
  private nextOf(run: PersonalRun): { job?: { state: 'ended'; nextAt: null } } {
    const job = run.jobId === null ? null : this.store.job(run.jobId);
    return job !== null && job.plan.type === 'once' ? { job: { state: 'ended', nextAt: null } } : {};
  }

  /** Once a second: what is due begins, and what worked long enough ends. */
  private tick(runMs = RUN_MS): void {
    const now = Date.now();
    if (!this.on || this.problem !== null) return;
    if (this.isPaused && this.pausedUntil !== null && this.pausedUntil <= now) this.resume();
    this.store.returnMessages(now);
    for (const job of this.store.dueJobs(now)) {
      if (this.isPaused && job.kind !== 'reminder') continue;
      if (job.kind === 'monitor') {
        const nextAt = timeAfter(job.plan, job.nextAt!, now, this.zone()) ?? now + HOUR;
        this.store.noteLook(job.id, { at: now, day: dateIn(now, this.zone()), seen: '{}', nextAt });
        this.move(['jobs']);
        continue;
      }
      const run = this.claim(job, 'time');
      if (job.kind === 'reminder' && run !== null) this.tell(run);
    }
    if (this.isPaused) return;
    if (this.work !== null) {
      if (this.work.endsAt <= now) this.finish(this.work.runId);
      return;
    }
    const waiting = this.store.openRuns()[0];
    if (waiting === undefined || this.blocked() !== null) return;
    this.work = { runId: waiting.id, startedAt: now, endsAt: now + runMs };
    this.store.startRun(waiting.id, { at: now, sessionId: `run-${waiting.id}`, model: MODEL });
    this.move([]);
  }

  private tell(run: PersonalRun): void {
    const now = Date.now();
    const words = message({ kind: 'reminder', title: run.title, text: 'It is time.', jobId: run.jobId, notifyAt: now });
    this.store.startRun(run.id, { at: now, sessionId: null, model: null });
    this.store.finishRun(
      run.id,
      { at: now, state: 'done', result: 'told', why: 'You asked for it.' },
      { message: words, ...this.nextOf(run) },
    );
  }

  private finish(runId: string): void {
    this.work = null;
    const run = this.store.run(runId);
    if (run === null) return;
    const now = Date.now();
    const job = run.jobId === null ? null : this.store.job(run.jobId);
    const isTask = run.kind === 'task';
    const text = isTask
      ? 'I found three that fit. The first one is the best start, because it needs the least time.'
      : 'Two new ones since the last time. The first one is worth ten minutes.';
    const why = run.kind === 'monitor' ? 'Nothing changed since the last look.' : 'It is done.';
    this.sessions.set(`run-${runId}`, runSession(now - RUN_MS, run.title, text, RUN_PAGES));
    const result =
      run.kind === 'monitor' || job?.delivery === 'log' ? 'quiet' : job?.delivery === 'brief' ? 'brief' : 'told';
    const words = message({
      kind: isTask ? 'task' : 'routine',
      title: run.title,
      text,
      report: `${text}\n\n1. **The short one.** Two hours, and a place to sleep near the station.\n2. **The quiet one.** Three hours, with one change.\n3. **The long one.** Almost four hours, and the best view.`,
      question: isTask ? 'Shall I look closer at the first one?' : null,
      sources: RUN_PAGES,
      jobId: run.jobId,
      notifyAt: now,
    });
    this.store.finishRun(
      runId,
      { at: now, state: 'done', result, why, sources: RUN_PAGES, tokens: 8_200 },
      { ...(result === 'told' ? { message: words } : {}), ...this.nextOf(run) },
    );
  }

  // ---- Notes and activity

  notes({ kind, query, limit = 100, before }: Parameters<PersonalApi['notes']>[0]): ReturnType<PersonalApi['notes']> {
    const all = this.store.notes({ kind, query });
    const from = before === undefined ? 0 : all.findIndex((note) => note.id === before) + 1;
    const { rows, hasMore } = paged(all.slice(from), limit);
    return { notes: rows, hasMore, total: all.length };
  }

  addNote(input: NoteInput): PersonalNote {
    const note = { expiresAt: null, ...input, quote: null, sessionId: null };
    return this.store.addNote(note, 'person').note;
  }

  patchNote(id: string, patch: Partial<NoteInput>): PersonalNote {
    return found(this.store.editNote(id, patch, 'person'), 'This note is gone.').note;
  }

  forgetNote(id: string): NoteChange {
    return found(this.store.forgetNote(id, 'person'), 'This note is gone.');
  }

  changes(before?: number): { changes: NoteChange[]; hasMore: boolean } {
    const { rows, hasMore } = paged(this.store.noteChanges({ limit: PAGE + 1, before }), PAGE);
    return { changes: rows, hasMore };
  }

  undoChange(id: number): PersonalNote | null {
    const note = this.store.undoChange(id);
    if (note === null) throw ApiError.notFound('This change is gone.');
    if (note === 'stale') throw ApiError.conflict('The note changed again after this.', 'moved');
    return note === 'gone' ? null : note;
  }

  undoBatch(batch: string): number {
    return this.store.undoBatch(batch);
  }

  exportNotes(): { name: string; text: string } {
    const lines = this.store.notes().map((note) => `- ${note.text}`);
    return { name: `personal-notes-${dateIn(Date.now(), this.zone())}.md`, text: `# Notes\n\n${lines.join('\n')}\n` };
  }

  activity({ before, filter }: { before?: number; filter?: ActivityFilter }): ReturnType<PersonalApi['activity']> {
    const items = this.store.activity({ limit: PAGE, before, filter });
    return { items, hasMore: items.length >= PAGE };
  }

  setPresence(): void {}
  command(): void {}
  busyChanged(): void {}

  async close(): Promise<void> {
    clearInterval(this.clock);
    this.store.close();
    for (const path of this.dirs) rmSync(path, { recursive: true, force: true });
  }
}

// ---- The runtime with a Personal ---------------------------------------------------------------------------------

const wait = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/** The state of the chat host as it is with this Personal. */
function hostState(state: ChatHostState, names: ReadonlySet<string>): ChatHostState {
  if (names.has('engine-off')) return { ...state, inference: 'stopped', resident: [], loading: [] };
  if (names.has('no-model')) return { ...state, models: [], resident: [], defaultModelId: null };
  return state;
}

function withPersonal(runtime: RpcRuntime, names: ReadonlySet<string>): RpcRuntime {
  const personal = names.has('none') ? undefined : new FakePersonal(names);
  const answer = async (call: ApiCall, signal?: AbortSignal): Promise<ApiResponse> => {
    const url = new URL(call.path, 'http://localhost');
    const method = call.method.toUpperCase();
    const isWrite = method !== 'GET' && !url.pathname.endsWith('/preview') && !url.pathname.endsWith('/typing');
    if (names.has('slow')) await wait(SLOW_MS);
    if (names.has('fail') && isWrite) {
      await wait(FAIL_MS);
      return toFailure(ApiError.internal('Personal did not answer.'));
    }
    if (names.has('broken') && method === 'GET' && !url.pathname.endsWith('/state')) {
      return toFailure(ApiError.internal('Personal did not answer.'));
    }
    return dispatchMain({ personal } as MainApiContext, {
      method,
      pathname: url.pathname,
      query: url.searchParams,
      body: call.body,
      ...(signal === undefined ? {} : { signal }),
    });
  };
  return {
    ...runtime,
    async call(call, signal) {
      if (call.path.startsWith('/api/personal/')) return answer(call, signal);
      return (await personal?.threadCall(call)) ?? runtime.call(call, signal);
    },
    watchChat(scope: ChatScope, send) {
      if (scope.scope === 'conversation') {
        const stop = personal?.watchThread(scope.conversationId, send);
        return stop ?? runtime.watchChat?.(scope, send) ?? ((): void => {});
      }
      let stopPersonal: (() => void) | null = null;
      const stopHost = runtime.watchChat?.(scope, (event) => {
        // The Personal of the real host is another one.
        if (event.type === 'personal') return;
        if (event.type !== 'state' || !('state' in event)) return send(event);
        send({ type: 'state', state: hostState(event.state, names) });
        stopPersonal ??= personal?.watch((state) => send({ type: 'personal', state } satisfies ChatHostEvent)) ?? null;
      });
      return () => {
        stopHost?.();
        stopPersonal?.();
      };
    },
  };
}

/**
 * The runtime with the Personal of a scenario, made at its first use. Names nobody knows are an error, so a wrong word
 * does not look like a start of its own.
 */
export function personalWorlds(runtime: RpcRuntime): (scenario: string) => RpcRuntime {
  const worlds = new Map<string, RpcRuntime>();
  return (scenario) => {
    const known = worlds.get(scenario);
    if (known !== undefined) return known;
    const names = scenario
      .split(':')[0]!
      .split(',')
      .map((name) => name.trim())
      .filter((name) => name !== '');
    const wrong = names.find((name) => !NAMES.includes(name) && !PROBLEMS.some((problem) => problem === name));
    if (wrong !== undefined) throw new Error(`dev harness: no Personal is called "${wrong}"`);
    const world = withPersonal(runtime, new Set(names));
    worlds.set(scenario, world);
    return world;
  };
}
