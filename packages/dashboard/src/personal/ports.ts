/**
 * The seams inside Personal: what the store, the agent host, the engine and the clock give each other. Types only.
 * Each part is written and tested against these, never against another part's class.
 */

import type { AttachmentInput } from '../chat/attachment-rule.js';
import type { PromptReply } from '../chat/service.js';
import type { ThinkingLevel, TurnOutcome } from '../chat/types.js';
import type {
  ActivityFilter,
  ActivityItem,
  JobInput,
  JobKind,
  JobPreview,
  JobReads,
  JobState,
  MessageAnswer,
  MessageKind,
  MessagePoint,
  MonitorTarget,
  NoteAuthor,
  NoteChange,
  NoteInput,
  NoteKind,
  PersonalJob,
  PersonalMessage,
  PersonalNote,
  PersonalRun,
  PersonalRunBody,
  PersonalSettings,
  PersonalSource,
  PersonalStart,
  PersonalState,
  PersonalThread,
  PersonalToday,
  RunResult,
  RunTick,
  ThreadHit,
  ThreadPart,
  ThreadPartBody,
  When,
} from './types.js';

// ---- Store -----------------------------------------------------------------------------------------------------

export interface SessionRow extends ThreadPart {
  lastAt: number;
  /** The notes the agent got at its start. `PersonalNote.inPrompt` reads the newest row. */
  noteIds: string[];
  /** Web search was on when it began. */
  web: boolean;
  /** The note for the session after it, and the last `SaidRow.seq` it covers. Model text. */
  handover: string | null;
  handoverSeq: number | null;
}

/** One typed message or one answer of the thread: what search and the memory writer read. */
export interface SaidRow {
  /** Grows with each row. */
  seq: number;
  sessionId: string;
  who: 'user' | 'agent';
  at: number;
  /** Without the parts that were pasted. */
  text: string;
  /** What it was about, in words: "GPU prices". */
  about: string | null;
  /** It holds the words of a forgotten note: search, the writer and the next session do not get it. */
  hidden: boolean;
}

export interface NewNote {
  kind: NoteKind;
  text: string;
  quote: string | null;
  sessionId: string | null;
  expiresAt: number | null;
  pinned?: boolean;
}

export interface NotePatch {
  kind?: NoteKind;
  text?: string;
  quote?: string | null;
  expiresAt?: number | null;
  pinned?: boolean;
}

export interface JobRow extends JobInput {
  id: string;
  state: JobState;
  by: 'person' | 'agent';
  quote: string | null;
  sessionId: string | null;
  createdAt: number;
  updatedAt: number;
  nextAt: number | null;
  pausedUntil: number | null;
  /** `fromPage`: as in `PersonalJob`. */
  proposal: { input: JobInput; at: number; fromPage?: true } | null;
  answers: Array<{ question: string; reply: string; at: number }>;
  /** The addresses its runs may open from the start: typed by the user, or known to the session it was made in. */
  addresses: string[];
  /** Failed runs or checks in a row. */
  fails: number;
  problem: string | null;
  /** What a monitor saw last, JSON of its own checker. Null before the first look. */
  seen: string | null;
  checkedAt: number | null;
  changedAt: number | null;
  /** The agent proposed it, and it ended before the user ever turned it on. */
  neverOn: boolean;
}

export type NewJob = JobInput &
  Pick<JobRow, 'state' | 'by' | 'quote' | 'sessionId' | 'nextAt'> & { addresses?: string[] };

export type JobPatch = Partial<
  JobInput &
    Pick<
      JobRow,
      | 'state'
      | 'quote'
      | 'nextAt'
      | 'pausedUntil'
      | 'proposal'
      | 'answers'
      | 'addresses'
      | 'fails'
      | 'problem'
      | 'seen'
      | 'checkedAt'
      | 'changedAt'
    >
>;

export interface NewRun {
  jobId: string | null;
  kind: PersonalRun['kind'];
  title: string;
  cause: PersonalRun['cause'];
  /** The planned time or the change it is for. One job never runs twice for one slot. */
  slot: string;
  at: number;
  /** What `job_data` gives the run: the change a monitor saw, the lines of a brief. Never a prompt. */
  input: string | null;
  /** Pages the input comes from. */
  sources: PersonalSource[];
}

export interface RunEnd {
  at: number;
  state: 'done' | 'failed' | 'cancelled';
  result: RunResult;
  why: string;
  sources?: PersonalSource[];
  tokens?: number | null;
  /** The checked output of the model, JSON, for `activity_read` and the run page. */
  output?: string | null;
}

export interface NewMessage {
  kind: MessageKind;
  title: string;
  text: string;
  report: string | null;
  points: MessagePoint[];
  question: string | null;
  actBy: number | null;
  sources: PersonalSource[];
  jobId: string | null;
  runId: string | null;
  /** When it may notify: now, or the end of the quiet hours. Null: never. */
  notifyAt: number | null;
  /** It counts against the day's limit of notifications. */
  counts: boolean;
}

export interface MessageRow extends PersonalMessage {
  counts: boolean;
  /** When a notification went out for it. */
  notifiedAt: number | null;
}

/** One line kept for the next brief. */
export interface BriefItem {
  id: number;
  at: number;
  text: string;
  actBy: number | null;
  sources: PersonalSource[];
  jobId: string | null;
  /** The run that kept it, for all that it said. */
  runId?: string | null;
}

export type Rev = 'thread' | 'messages' | 'jobs' | 'notes' | 'activity' | 'settings';

/** Every method is synchronous and short. A write that changes a list calls `onChange` once with the lists it moved. */
export interface PersonalStore {
  onChange: ((moved: ReadonlySet<Rev>) => void) | null;

  // Thread
  openSession(session: Pick<SessionRow, 'sessionId' | 'startedAt' | 'why' | 'closedFiles' | 'noteIds' | 'web'>): void;
  touchSession(id: string, at: number): void;
  endSession(id: string, at: number): void;
  setHandover(id: string, text: string | null, upTo: number): void;
  /** The newest one that has not ended. */
  currentSession(): SessionRow | null;
  session(id: string): SessionRow | null;
  /** Newest first, before the session `before`. */
  sessions(limit: number, before?: string): SessionRow[];
  /** Its row and its said rows. The caller deletes the agent's files. */
  dropSession(id: string): boolean;
  /** 0, with nothing written, when the session is gone: its last answer can come after the user deleted it. */
  addSaid(row: Omit<SaidRow, 'seq' | 'hidden'>): number;
  /** Oldest first. Hidden rows only with `hidden`. */
  said(options: { sessionId?: string; after?: number; limit: number; last?: boolean; hidden?: boolean }): SaidRow[];
  /** Best match first. */
  searchSaid(query: string, max: number): SaidRow[];
  /** What was said and what the messages say, newest first, for the page's search. */
  findSaid(query: string, options: { limit: number; before?: number }): ThreadHit[];

  // Notes
  /** Rules first, then pinned ones, then by last use. `query`: every word is in it, for a search box. */
  notes(options?: { kind?: NoteKind; query?: string }): PersonalNote[];
  note(id: string): PersonalNote | null;
  addNote(note: NewNote, by: NoteAuthor, batch?: string): { note: PersonalNote; change: NoteChange };
  editNote(
    id: string,
    patch: NotePatch,
    by: NoteAuthor,
    batch?: string,
  ): { note: PersonalNote; change: NoteChange } | null;
  /**
   * Hides the said rows that hold its quote and clears the hand-over notes written after them. Undo brings them back.
   * `asked`: the rows in which the user asked for it, which go with it.
   */
  forgetNote(id: string, by: NoteAuthor, batch?: string, asked?: readonly number[]): NoteChange | null;
  /** The note's day passed, or a newer one says something else. `merge`: another note says all of it. */
  endNote(id: string, by: NoteAuthor, batch?: string, op?: 'end' | 'merge'): NoteChange | null;
  /** Best match first. Marks nothing. */
  searchNotes(query: string, max: number): PersonalNote[];
  usedNotes(ids: readonly string[], at: number): void;
  noteChanges(options: { limit: number; before?: number; since?: number }): NoteChange[];
  /** `stale`: the note changed again after it. Null: no such change, or undone already. */
  undoChange(id: number): PersonalNote | 'gone' | 'stale' | null;
  undoBatch(batch: string): number;

  // Jobs
  addJob(job: NewJob): JobRow;
  job(id: string): JobRow | null;
  jobs(options?: { kinds?: readonly JobKind[]; states?: readonly JobState[] }): JobRow[];
  /** Ended ones, newest first. */
  endedJobs(limit: number, before?: string): JobRow[];
  /** A patch of `seen`, `checkedAt` or `nextAt` alone moves no `rev`. */
  patchJob(id: string, patch: JobPatch): JobRow | null;
  /** Hides it at once; `restoreJob` works for a day, then `dropDeleted` or `trim` removes it. */
  deleteJob(id: string): boolean;
  restoreJob(id: string): JobRow | null;
  /** `on` jobs with `nextAt <= now`, oldest first. */
  dueJobs(now: number): JobRow[];
  /** A look that saw no change. Counts it for the day; moves no `rev`. */
  noteLook(jobId: string, look: { at: number; day: string; seen: string; nextAt: number }): void;
  /** All its looks of the day, also those that saw a change. */
  looksOf(jobId: string, day: string): number;

  // Runs
  /**
   * The run and the job's change land together. Null when the job already has a run for this slot; the job's change
   * lands then too, so its time moves on.
   */
  claimRun(run: NewRun, job?: JobPatch): PersonalRun | null;
  /** A newer change for a run that still waits. */
  replaceInput(runId: string, input: string, sources: PersonalSource[], job?: JobPatch): void;
  runInput(id: string): { input: string | null; sources: PersonalSource[]; slot: string } | null;
  startRun(id: string, input: { at: number; sessionId: string | null; model: string | null }): void;
  /** Back to `waiting` in the same slot. `cut`: the app ended under it; the second time it answers null and has failed. */
  requeueRun(id: string, cut: boolean): PersonalRun | null;
  /**
   * The run's end, its message, its job's change and its brief lines land together. Null, with nothing written, when
   * the run or its job is gone. `also.job` is left out when the job changed after the run was claimed.
   */
  finishRun(
    id: string,
    end: RunEnd,
    also?: { message?: NewMessage; job?: JobPatch; brief?: Array<Omit<BriefItem, 'id' | 'at'>> },
  ): { run: PersonalRun; message: MessageRow | null } | null;
  run(id: string): PersonalRun | null;
  runOutput(id: string): string | null;
  /** The job changed after this run was claimed, so the run's result changes nothing in it any more. */
  hasJobChanged(id: string): boolean;
  /** Waiting and running ones, oldest first. */
  openRuns(): PersonalRun[];
  runsOf(jobId: string, limit: number): PersonalRun[];
  /** Runs started since `since`, by the kinds, without those the user started by hand. */
  countRuns(options: { since: number; jobId?: string; kinds?: ReadonlyArray<PersonalRun['kind']> }): number;
  ticks(jobId: string): RunTick[];

  // Messages and the brief
  /** Closes the open message of the same job, and the brief before a new brief. */
  addMessage(message: NewMessage, at: number): MessageRow;
  message(id: string): MessageRow | null;
  /**
   * Whether the next run of its job may hear of this message. With the web it hears nothing from before the job had
   * the web: the runs of that time could read the notes.
   */
  mayRepeat(messageId: string): boolean;
  /** The same for a run, also one that told nothing. */
  mayRepeatRun(runId: string): boolean;
  /**
   * Newest first, without their reports. `open`: only those that nobody has dealt with. `later`: only those that the user
   * put off and that come back.
   */
  messages(options: {
    limit: number;
    before?: string;
    since?: number;
    until?: number;
    open?: boolean;
    later?: boolean;
  }): MessageRow[];
  readMessages(ids: readonly string[], at: number): void;
  answerMessage(
    id: string,
    answer: MessageAnswer | 'answered',
    at: number,
    more?: { until?: number; reply?: string },
  ): MessageRow | null;
  /** `later` messages whose time came, open and unread again at `now`. */
  returnMessages(now: number): MessageRow[];
  /** Messages whose notification is due and has not gone out. */
  dueNotices(now: number): MessageRow[];
  /** `joined`: they went out as one notification, so they count as one. */
  notified(ids: readonly string[], at: number, joined?: boolean): void;
  /** Notifications since `since` that count against the day's limit. */
  countNotified(since: number): number;
  unread(limit: number): string[];
  addBriefItems(items: Array<Omit<BriefItem, 'id'>>): void;
  briefItems(): BriefItem[];
  dropBriefItems(ids: readonly number[]): void;

  // Activity
  addEvent(event: { at: number; title: string; detail: string }): void;
  /** Newest first. It can be longer than `limit`: rows with the time of the last one come too, so `before` skips none. */
  activity(options: { limit: number; before?: number; filter?: ActivityFilter }): ActivityItem[];

  // Small values: the memory writer's place, the last brief's day, the last tidy
  meta(key: string): string | null;
  setMeta(key: string, value: string | null): void;

  /** Deletes the notes and jobs that the user deleted a day ago: the time for Undo is over. */
  dropDeleted(now: number): void;
  /**
   * Deletes what is past its keeping time, once a day. The answer: agent sessions whose files go too. Each is named by
   * two trims, in case the app ended before its files were gone.
   */
  trim(now: number, keep: { saidDays: number }): { sessions: string[] };
  /** `memory`: notes, their changes, said rows and hand-over notes. `all`: every row, and the file is made small. */
  reset(what: 'memory' | 'all'): { sessions: string[] };
  close(): void;
}

// ---- The agent host ----------------------------------------------------------------------------------------------

/** `thread`: the user's chat. `run`: one background run. The host decides it when it makes the key. */
export type KeyKind = 'thread' | 'run';

/** What the agent host of the Personal mode needs from Personal. Every member but `fresh` reads memory only. */
export interface PersonalAgentSource {
  /** Personal is on and its store works: `mlx_personal` goes into new and loaded sessions. */
  serves(): boolean;
  /** The socket path or pipe of the host's side; '' until it listens. */
  readonly endpoint: string;
  issueKey(kind: KeyKind, runId?: string | null): string | null;
  bindKey(key: string, sessionId: string): void;
  revokeKey(key: string | null): void;
  /** Before a session starts or loads: the endpoint is up. Bounded, never throws. */
  fresh(): Promise<void>;
  /**
   * The system prompt of a thread session. The same bytes for each session with the same name, `web` and `sources`.
   * `sources`: the accounts whose server the session gets.
   */
  threadSystem(input: { web: string | null; sources: PersonalState['sources'] }): string;
  /** The accounts that a new or loaded session of the thread may read now. */
  sources(): PersonalState['sources'];
  /** A session of the thread did not start with their servers: they stay out for a while. */
  sourcesFailed(): void;
  /**
   * Before text of an account goes to the model of a thread session. `isPrivate`: the session is sealed with it until
   * it ends. False: the store did not take the mark, so the text must not go out.
   */
  readsAccount(input: { sessionId: string; isPrivate: boolean }): boolean;
  /**
   * The hidden block of the message that is about to go to `sessionId`: the clock, what happened since, and for the
   * first message of a session what the agent knows about the user. `addresses` go into the session's ledger.
   */
  note(input: {
    sessionId: string;
    first: boolean;
    prompt: ThreadPrompt;
  }): { text: string; addresses: string[] } | null;
  /** What the user typed in the session, without the pasted parts: a session that loads again takes its addresses. */
  typed(sessionId: string): readonly string[];
  /** Null: a message may go to the agent in this session now. A sentence for the user: it may not, and stays here. */
  refuseSend(sessionId: string): string | null;
  /** A web call of the thread: null lets it go, a sentence for the model refuses it. */
  refuseWeb(input: {
    sessionId: string;
    tool: 'web_search' | 'web_fetch';
    value: string;
    /** `web_fetch`: a search of this session listed the address. */
    listed: boolean;
  }): string | null;
  secretNeedles(): string[];
  /**
   * A message of the user needs a new agent process: the background run on the old one stops and waits again. Resolves
   * once it is over; never throws.
   */
  makeWay(): Promise<void>;
}

/** One background run on the agent, from a new hidden session to its end. */
export interface HostRunInput {
  runId: string;
  modelId: string;
  /** The whole system prompt. */
  system: string;
  /** No address in it may be opened, and no path in it is read. */
  prompt: string;
  /** The only addresses `web_fetch` may open beside those that web tools of this run return. */
  addresses: readonly string[];
  /** The one thing beside `job_data` that the session has a server or tools for. */
  reads: JobReads;
  schema: Record<string, unknown>;
  /** Sent once into the same session when the turn ended without a fitting value and nobody stopped it. */
  askAgain: string;
  maxTurns: number;
  maxMs: number;
  thinking: ThinkingLevel;
  signal: AbortSignal;
  /** The session is made: before the first token. */
  onSession(sessionId: string): void;
  /** A message goes to the model, which is in memory now. */
  onPrompt(): void;
  /** The model writes text: its first words since that message or the last tool call. */
  onText(): void;
  /** A tool call starts, by its tool name. */
  onStep(tool: string): void;
}

export interface HostRunEnd {
  sessionId: string | null;
  outcome: TurnOutcome | 'not-started';
  /** The `StructuredOutput` value as the agent gave it: check it again. */
  value: unknown;
  /** The last answer as text, when no fitting value came. */
  text: string | null;
  /** The limit that ended the run, or the turn that `text` is from. */
  cut: 'steps' | 'time' | null;
  /** A fixed code of a failure, never words of a model. */
  error: string | null;
  /** Pages a web tool of this run listed or read, with their titles, in order. */
  pages: PersonalSource[];
  /** Only those that it read. */
  opened: PersonalSource[];
  tokens: number | null;
}

export interface RunHost {
  /** Never rejects. It closes the session before it resolves. */
  run(input: HostRunInput): Promise<HostRunEnd>;
}

export interface ThreadPrompt {
  text: string;
  /** Parts of `text` that were pasted. */
  pasted: string[];
  attachments?: AttachmentInput[];
  /** `message:<id>` or `job:<id>`. */
  about: string | null;
}

/** The chat service, as the thread needs it. */
/** Accounts of the user. `mail`: the addresses. */
export interface AccountsOn {
  mail: readonly string[];
  messages: boolean;
  github: boolean;
}

export interface ThreadHost {
  /** `addresses`: what `web_fetch` may open from the start. */
  create(input: {
    modelId: string | null;
    thinking: ThinkingLevel;
    addresses: readonly string[];
    /** A paired device sent the message it is for: the session start asks 1Password for nothing. */
    peer?: boolean;
  }): Promise<{ conversationId: string }>;
  /** Queues while a turn runs. `modelId`: the model to answer with; null keeps the session's. */
  prompt(conversationId: string, input: ThreadPrompt, modelId: string | null, peer: boolean): Promise<PromptReply>;
  /** The tokens the session holds and the window they must fit; null while not known. */
  context(conversationId: string): { used: number; window: number } | null;
  /** A turn runs, a message waits in the queue, or a card is open. */
  busy(conversationId: string): boolean;
  /** The turn that runs or starts now; null for none, also when messages are held in the queue. */
  turn(conversationId: string): { startedAt: number } | null;
  /** The session's address ledger. */
  addresses(conversationId: string): readonly string[];
  /** The accounts that the session has servers for; null while the agent does not hold it: it gets them as it loads. */
  accounts(conversationId: string): AccountsOn | null;
  /** The session has text of somebody else, until it ends: a page, a search result, a file or a pasted part. */
  hasRead(conversationId: string): boolean;
  entries(sessionId: string): Promise<Pick<ThreadPartBody, 'entries' | 'turns' | 'transcriptError'>>;
  /** Ends the session on the agent; its files stay. */
  close(conversationId: string): Promise<void>;
  /** Deletes the sessions' files and all the app keeps for them: ended thread sessions and sessions of runs. */
  remove(sessionIds: readonly string[]): Promise<void>;
  /** Ends the turn and the agent's process; every file and the queue stay. A session that is used again starts it. */
  stop(): Promise<void>;
  /** Stops the agent and empties its home, its ledgers and its uploads. */
  wipe(): Promise<void>;
}

/** What the chat service tells Personal about the thread. */
export interface ThreadEvents {
  /** The message goes to the agent now, after its queue. */
  sent(input: { conversationId: string; prompt: ThreadPrompt; at: number }): void;
  answered(input: { conversationId: string; text: string; outcome: TurnOutcome; at: number }): void;
  /** `busy` of the live session may have changed. */
  moved(conversationId: string): void;
}

// ---- The engine --------------------------------------------------------------------------------------------------

export type AskWhy =
  | 'not-free'
  | 'yielded'
  | 'too-long'
  | 'cut-off'
  | 'not-json'
  | 'engine'
  | 'busy'
  | 'timeout'
  | 'closed';
export type AskResult<T> = { ok: true; value: T; model: string } | { ok: false; why: AskWhy };

/** One question to the chat model, without tools: a JSON object back. */
export interface AskInput<T> {
  /** `quiet`: no turn runs and nobody types. `away`: also nobody at the computer, and on power. */
  need: 'quiet' | 'away';
  /** With no model in memory: load one. Only the nightly tidy. */
  mayLoad?: boolean;
  system: string;
  user: string;
  maxTokens: number;
  maxMs?: number;
  /** Checks the shape and copies each field; null: not the asked form. */
  read(raw: Record<string, unknown>): T | null;
  signal?: AbortSignal;
}

export interface Asker {
  ask<T>(input: AskInput<T>): Promise<AskResult<T>>;
}

/** Whether a run may start now, and on which model. `loads`: no model is in memory, so the run loads this one. */
export type RunGate =
  | { free: true; modelId: string; loads: boolean }
  | { free: false; why: 'engine-off' | 'no-model' | 'busy' | 'memory' | 'battery' | 'other-computer' };

// ---- Monitors ----------------------------------------------------------------------------------------------------

export interface MonitorNews {
  /** A key of the change, for the run's slot. */
  slot: string;
  /** One line for the Activity page. */
  summary: string;
  /** What a run reads through `job_data`: the change, then what was there before. Text of a page. */
  data: string;
  sources: PersonalSource[];
}

export type MonitorLook =
  /** The first look: nothing to compare yet. `now`: what is there, for a job with a condition. */
  | { type: 'first'; seen: string; title: string | null; now: MonitorNews }
  /** `ignored`: parts of a page that change at each look and are left out from this look on. Names for the user. */
  /** `unsettled`: a file came, went or was written a moment ago, and counts from the next look on. */
  | { type: 'same'; seen: string; ignored?: string[]; unsettled?: true }
  | { type: 'news'; seen: string; news: MonitorNews; ignored?: string[] }
  /** `retryAt`: the site or the provider asked to wait. `code`: `offline`, `blocked`, `limit`, `http-404`, … */
  | { type: 'failed'; code: string; reason: string; retryAt: number | null };

/** Looks once. Never throws, never opens a permission window, never writes. */
export interface MonitorChecker {
  look(target: MonitorTarget, seen: string | null, signal: AbortSignal): Promise<MonitorLook>;
  /**
   * A sentence when the target can never work here; null when it can. For a target the agent wrote only code decides:
   * nothing is sent before the user turned it on.
   */
  problem(target: MonitorTarget, by: 'person' | 'agent'): Promise<string | null>;
}

// ---- The tools ---------------------------------------------------------------------------------------------------

/** One call of `mlx_personal`, from a live key. */
export interface ToolCall {
  kind: KeyKind;
  sessionId: string;
  /** The run of a `run` key. */
  runId: string | null;
  /** Without the server's prefix. */
  tool: string;
  args: Record<string, string | number>;
}

/** What `job_data` answers. The runner makes it, and remembers that the run asked. */
export interface RunDataSource {
  /** `part` counts from 1; each part is under 15,000 bytes. Null: this run does not work now, or has no such part. */
  jobData(runId: string, part: number): { text: string; part: number; parts: number } | null;
}

export interface PersonalTools {
  /** The result text of the call, or `PERSONAL_ERROR …`. Never rejects. */
  call(call: ToolCall, signal: AbortSignal): Promise<string>;
}

// ---- MAIN --------------------------------------------------------------------------------------------------------

/** What only the desktop's main process knows. */
export interface Presence {
  asleep: boolean;
  onBattery: boolean;
  locked: boolean;
  /** Seconds since the last key or click. */
  idleSeconds: number;
}

/** Personal tells MAIN. */
export type PersonalControl =
  | {
      action: 'state';
      on: boolean;
      paused: boolean;
      until: number | null;
      /** The title of the run now, at most 60 characters. */
      running: string | null;
      needs: number;
    }
  /** Keep the computer awake while a run works. */
  | { action: 'awake'; on: boolean };

/** MAIN tells Personal: the menu bar and the buttons of a notification. */
export type PersonalCommand =
  | { action: 'pause'; until: When | null }
  | { action: 'resume' }
  | { action: 'answer'; messageId: string; answer: 'done' | 'later' };

/** MAIN, as the Control Panel process reaches it. The three never throw. */
export interface PersonalMainPort {
  control(control: PersonalControl): void;
  /** One listener. The commands that came before it are handed over at once, in their order. */
  onCommand(listener: (command: PersonalCommand) => void): void;
  /** One listener. It is told at once what MAIN said last, if it said anything. */
  onPresence(listener: (presence: Presence) => void): void;
}

/** The notice side of Personal. */
export interface PersonalNotices {
  /** `kind` picks the fixed words. `needsPerson`: a reminder, a problem or a question. */
  tell(message: { id: string; kind: MessageKind; title: string; text: string; needsPerson: boolean; at: number }): void;
  /** Several messages at once, such as those of a night: fixed words with their number. `messageIds`: the notice ends when one of them is over. */
  tellMany(count: number, at: number, messageIds?: readonly string[]): void;
  /** Read, done, later or answered somewhere. */
  over(messageIds: readonly string[]): void;
}

// ---- The routes --------------------------------------------------------------------------------------------------

/** One method for each route of docs/personal-agent.md. A refusal is a thrown route error. */
export interface PersonalApi {
  state(): PersonalState;
  watch(send: (state: PersonalState) => void): () => void;
  settings(): PersonalSettings;
  setSettings(patch: Partial<PersonalSettings>): PersonalSettings;
  start(input: PersonalStart): PersonalState;
  power(on: boolean): Promise<PersonalState>;
  pause(until: When | null): PersonalState;
  resume(): PersonalState;
  /** `aside`: only when the store is `unreadable`. Its file gets another name, and Personal starts with a new one. */
  reset(what: 'memory' | 'all' | 'aside'): Promise<PersonalState>;
  typing(): void;
  today(): PersonalToday;

  thread(before?: string): PersonalThread;
  threadPart(id: string): Promise<ThreadPartBody>;
  deletePart(id: string): Promise<void>;
  search(query: string, before?: number): { hits: ThreadHit[]; hasMore: boolean };
  prompt(input: ThreadPrompt, peer: boolean): Promise<{ conversationId: string; reply: PromptReply }>;

  messages(options: { limit?: number; before?: string }): { messages: PersonalMessage[]; hasMore: boolean };
  message(id: string): PersonalMessage;
  readMessages(ids: readonly string[]): void;
  answerMessage(id: string, answer: MessageAnswer, until?: When): PersonalMessage;
  doneMessages(ids: readonly string[]): void;

  jobs(): PersonalJob[];
  endedJobs(before?: string): { jobs: PersonalJob[]; hasMore: boolean };
  job(id: string): { job: PersonalJob; runs: PersonalRun[] };
  addJob(input: JobInput): Promise<PersonalJob>;
  /** `jobId`: the job whose card or form asks. A target of the agent that nobody accepted yet gets no request. */
  previewJob(input: JobInput, jobId?: string): Promise<JobPreview>;
  patchJob(id: string, patch: Partial<JobInput>): Promise<PersonalJob>;
  setJobState(id: string, state: 'on' | 'paused' | 'ended', until?: When): PersonalJob;
  /** `seen`: the `updatedAt` of the job as the user saw it. */
  answerProposal(id: string, accept: boolean, seen: number): PersonalJob;
  deleteJob(id: string): void;
  restoreJob(id: string): PersonalJob;
  runJob(id: string): PersonalRun;
  run(id: string): Promise<PersonalRunBody>;
  stopRun(id: string): PersonalRun;

  notes(options: { kind?: NoteKind; query?: string; limit?: number; before?: string }): {
    notes: PersonalNote[];
    hasMore: boolean;
    total: number;
  };
  addNote(input: NoteInput): PersonalNote;
  patchNote(id: string, patch: Partial<NoteInput>): PersonalNote;
  forgetNote(id: string): NoteChange;
  changes(before?: number): { changes: NoteChange[]; hasMore: boolean };
  undoChange(id: number): PersonalNote | null;
  undoBatch(batch: string): number;
  exportNotes(): { name: string; text: string };
  activity(options: { before?: number; filter?: ActivityFilter }): { items: ActivityItem[]; hasMore: boolean };

  // From MAIN and the chat service
  setPresence(presence: Presence): void;
  command(command: PersonalCommand): void;
  /** Work of the user started or ended somewhere in the app. `models`: what answers them in Chat and Work now. */
  busyChanged(models?: readonly string[]): void;
  close(): Promise<void>;
}

export type { JobReads };
