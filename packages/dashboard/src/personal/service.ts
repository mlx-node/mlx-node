/**
 * Personal as the rest of the app uses it: the routes, the agent host, the chat service and MAIN. It holds no rule of
 * its own: each part of `service/` has one job, and this puts them together.
 */

import { ApiError } from '../api/errors.js';
import type { SearchBudget } from './monitor/checker.js';
import { searchBudget } from './monitor/checker.js';
import { storedOutput } from './output.js';
import type {
  PersonalAgentSource,
  PersonalApi,
  PersonalCommand,
  Presence,
  ThreadEvents,
  ThreadPrompt,
} from './ports.js';
import { AgentSide } from './service/agent.js';
import { StateBoard } from './service/board.js';
import { PersonalCore, type PersonalDeps } from './service/core.js';
import { EngineDesk } from './service/engine.js';
import { JobDesk, NO_RUN } from './service/jobs.js';
import { MessageDesk } from './service/messages.js';
import { NoteDesk } from './service/notes.js';
import { PartDesk } from './service/parts.js';
import { Power } from './service/power.js';
import { openRoom } from './service/room.js';
import { wireMessage } from './service/rows.js';
import { ThreadDesk } from './service/thread.js';
import { TodayDesk } from './service/today.js';
import type {
  JobInput,
  MessageAnswer,
  NoteInput,
  PersonalRunBody,
  PersonalSettings,
  PersonalStart,
  PersonalState,
  When,
} from './types.js';
import { addDays, startOfDay } from './zone-time.js';

export type { PersonalDeps } from './service/core.js';

const SEARCHES_KEY = 'monitor.searches';

export class PersonalService implements PersonalApi {
  readonly agent: PersonalAgentSource;
  readonly events: ThreadEvents;
  private readonly core: PersonalCore;
  private readonly engine: EngineDesk;
  private readonly threads: ThreadDesk;
  private readonly parts: PartDesk;
  private readonly jobDesk: JobDesk;
  private readonly messageDesk: MessageDesk;
  private readonly noteDesk: NoteDesk;
  private readonly todayDesk: TodayDesk;
  private readonly board: StateBoard;
  private readonly switches: Power;
  private isOpen = false;

  constructor(deps: PersonalDeps) {
    const core = new PersonalCore(deps);
    const checker = deps.checker(budgetOf(core));
    const isThreadBusy = (): boolean => this.threads.isBusy();
    this.core = core;
    this.engine = new EngineDesk(core, isThreadBusy);
    this.threads = new ThreadDesk(core, this.engine);
    this.parts = new PartDesk(core);
    this.messageDesk = new MessageDesk(core);
    this.noteDesk = new NoteDesk(core);
    this.todayDesk = new TodayDesk(core);
    this.jobDesk = new JobDesk(
      core,
      this.engine,
      checker,
      () => this.threads.clearNotSet(),
      (sessionId) => this.threads.hasRead(sessionId),
    );
    this.board = new StateBoard(core, { thread: this.threads, today: this.todayDesk });
    const agent = new AgentSide(core, {
      engine: this.engine,
      thread: this.threads,
      jobs: this.jobDesk,
      next: () => this.todayDesk.next(),
      settings: {
        setSettings: (patch) => this.switches.change(patch),
        pause: (until) => this.switches.pause(until),
        resume: () => this.switches.resume(),
      },
    });
    this.switches = new Power(core, {
      openRoom: () =>
        openRoom(core, {
          engine: this.engine,
          checker,
          isThreadBusy,
          secrets: () => agent.secretNeedles(),
          onBeat: () => this.switches.beat(),
        }),
      engine: this.engine,
      thread: this.threads,
      agent,
      board: this.board,
    });
    core.openStore = () => this.switches.openStore();
    core.moved = (lists) => {
      const moved = [...(lists ?? [])];
      if (moved.includes('notes')) this.threads.noteMade();
      this.board.moved(moved);
    };
    this.threads.onReply = (...reply) => this.messageDesk.replied(...reply);
    this.agent = agent;
    this.events = this.threads.events;
  }

  // ---- Start and end ---------------------------------------------------------------------------------------------

  async open(): Promise<void> {
    if (this.isOpen) return;
    this.isOpen = true;
    // Before the first run asks: the computer may be on battery.
    this.core.deps.main?.onPresence((presence) => this.setPresence(presence));
    this.switches.open();
    this.core.deps.main?.onCommand((command) => this.command(command));
  }

  close(): Promise<void> {
    return this.switches.close();
  }

  // ---- The switches ----------------------------------------------------------------------------------------------

  state(): PersonalState {
    return this.board.state();
  }

  watch(send: (state: PersonalState) => void): () => void {
    return this.board.watch(send);
  }

  /** They are in a file of their own, so they are there when the store does not open. */
  settings(): PersonalSettings {
    return structuredClone(this.core.saved.settings);
  }

  setSettings(patch: Partial<PersonalSettings>): PersonalSettings {
    this.switches.change(patch);
    return this.settings();
  }

  start(input: PersonalStart): PersonalState {
    this.switches.start(input);
    return this.state();
  }

  async power(on: boolean): Promise<PersonalState> {
    await this.switches.power(on);
    return this.state();
  }

  pause(until: When | null): PersonalState {
    this.switches.pause(until);
    return this.state();
  }

  resume(): PersonalState {
    this.switches.resume();
    return this.state();
  }

  async reset(what: 'memory' | 'all' | 'aside'): Promise<PersonalState> {
    await this.switches.reset(what);
    return this.state();
  }

  typing(): void {
    this.core.live();
    this.engine.typing();
  }

  today(): ReturnType<PersonalApi['today']> {
    return this.todayDesk.today();
  }

  // ---- The thread ------------------------------------------------------------------------------------------------

  thread(before?: string): ReturnType<PersonalApi['thread']> {
    return this.parts.list(before);
  }

  threadPart(id: string): ReturnType<PersonalApi['threadPart']> {
    return this.parts.one(id);
  }

  deletePart(id: string): Promise<void> {
    return this.threads.deletePart(id);
  }

  search(query: string, before?: number): ReturnType<PersonalApi['search']> {
    return this.parts.search(query, before);
  }

  async prompt(input: ThreadPrompt, peer: boolean): ReturnType<PersonalApi['prompt']> {
    this.core.live();
    // A session that is ending, as after "Delete my notes", takes no message.
    if (!this.core.isAtWork) await this.switches.settled();
    return this.threads.prompt(input, peer);
  }

  // ---- Messages --------------------------------------------------------------------------------------------------

  messages(options: { limit?: number; before?: string }): ReturnType<PersonalApi['messages']> {
    return this.messageDesk.list(options);
  }

  message(id: string): ReturnType<PersonalApi['message']> {
    return this.messageDesk.one(id);
  }

  readMessages(ids: readonly string[]): void {
    this.messageDesk.read(ids);
  }

  answerMessage(id: string, answer: MessageAnswer, until?: When): ReturnType<PersonalApi['answerMessage']> {
    return this.messageDesk.answer(id, answer, until);
  }

  doneMessages(ids: readonly string[]): void {
    this.messageDesk.done(ids);
  }

  // ---- Jobs ------------------------------------------------------------------------------------------------------

  jobs(): ReturnType<PersonalApi['jobs']> {
    return this.jobDesk.list();
  }

  endedJobs(before?: string): ReturnType<PersonalApi['endedJobs']> {
    return this.jobDesk.ended(before);
  }

  job(id: string): ReturnType<PersonalApi['job']> {
    return this.jobDesk.one(id);
  }

  addJob(input: JobInput): ReturnType<PersonalApi['addJob']> {
    return this.jobDesk.add(input);
  }

  async previewJob(input: JobInput, jobId?: string): ReturnType<PersonalApi['previewJob']> {
    return this.jobDesk.preview(input, this.jobDesk.targetBy(input, jobId));
  }

  patchJob(id: string, patch: Partial<JobInput>): ReturnType<PersonalApi['patchJob']> {
    return this.jobDesk.change(id, patch);
  }

  setJobState(id: string, state: 'on' | 'paused' | 'ended', until?: When): ReturnType<PersonalApi['setJobState']> {
    return this.jobDesk.setState(id, state, until);
  }

  answerProposal(id: string, accept: boolean, seen: number): ReturnType<PersonalApi['answerProposal']> {
    return this.jobDesk.answer(id, accept, seen);
  }

  deleteJob(id: string): void {
    this.jobDesk.delete(id);
  }

  restoreJob(id: string): ReturnType<PersonalApi['restoreJob']> {
    return this.jobDesk.restore(id);
  }

  runJob(id: string): ReturnType<PersonalApi['runJob']> {
    return this.jobDesk.runNow(id);
  }

  /** "What it did": the run with what it said and its steps, while the agent still has them. */
  async run(id: string): ReturnType<PersonalApi['run']> {
    const { store } = this.core.live();
    const run = store.run(id);
    if (run === null) throw ApiError.notFound(NO_RUN);
    const message = run.messageId === null ? null : store.message(run.messageId);
    const { sessionId } = run;
    const read = async (): Promise<PersonalRunBody['entries']> =>
      sessionId === null ? [] : (await this.core.deps.thread.entries(sessionId)).entries;
    const said =
      message === null
        ? { message: null, output: storedOutput(store.runOutput(id)) }
        : { message: wireMessage(message), output: null };
    return { run, ...said, entries: await read().catch(() => []) };
  }

  stopRun(id: string): ReturnType<PersonalApi['stopRun']> {
    return this.jobDesk.stopRun(id);
  }

  // ---- Memory and activity ---------------------------------------------------------------------------------------

  notes(options: Parameters<PersonalApi['notes']>[0]): ReturnType<PersonalApi['notes']> {
    return this.noteDesk.list(options);
  }

  addNote(input: NoteInput): ReturnType<PersonalApi['addNote']> {
    return this.noteDesk.add(input);
  }

  patchNote(id: string, patch: Partial<NoteInput>): ReturnType<PersonalApi['patchNote']> {
    return this.noteDesk.change(id, patch);
  }

  forgetNote(id: string): ReturnType<PersonalApi['forgetNote']> {
    return this.noteDesk.forget(id);
  }

  changes(before?: number): ReturnType<PersonalApi['changes']> {
    return this.noteDesk.changes(before);
  }

  undoChange(id: number): ReturnType<PersonalApi['undoChange']> {
    return this.noteDesk.undo(id);
  }

  undoBatch(batch: string): number {
    return this.noteDesk.undoBatch(batch);
  }

  exportNotes(): ReturnType<PersonalApi['exportNotes']> {
    return this.noteDesk.export();
  }

  activity(options: Parameters<PersonalApi['activity']>[0]): ReturnType<PersonalApi['activity']> {
    return this.noteDesk.activity(options);
  }

  // ---- From MAIN and the chat service ----------------------------------------------------------------------------

  setPresence(presence: Presence): void {
    const { woke, hasPower } = this.engine.setPresence(presence);
    if (woke) {
      this.core.readZoneAgain();
      if (this.core.isAtWork) this.core.room?.clock.tick();
      this.core.moved();
    } else if (hasPower) this.engine.freed();
  }

  /** A button of the menu bar or of a notification. It can come late, when there is nothing left to do. */
  command(command: PersonalCommand): void {
    this.core.attempt('command', () => {
      if (command.action === 'pause') this.pause(command.until);
      else if (command.action === 'resume') this.resume();
      else this.answerMessage(command.messageId, command.answer);
    });
  }

  busyChanged(models: readonly string[] = []): void {
    if (models.length > 0) this.engine.userWorks(models);
    else this.engine.freed();
  }

  /** The user wants all of the engine, for a picture. */
  engineWanted(): void {
    this.engine.userWorks([]);
  }

  /** Another engine answers the app now, or this one came back with other models. */
  engineChanged(): void {
    this.core.moved();
    this.engine.freed();
  }
}

/** The searches of monitors count in the store that is open. */
function budgetOf(core: PersonalCore): SearchBudget {
  return searchBudget({
    read: () => core.room?.store.meta(SEARCHES_KEY) ?? null,
    write: (value) => core.room?.store.setMeta(SEARCHES_KEY, value),
    day: () => core.day(),
    nextDay: () => startOfDay(addDays(core.day(), 1), core.zone()),
  });
}
