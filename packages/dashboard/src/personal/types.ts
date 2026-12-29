/**
 * Wire shapes of Personal, the agent that remembers, watches and reminds. Types and plain values only, with no Node
 * import: the page imports this file as it is, and the iPhone app reads the same field names. See
 * docs/personal-agent.md.
 */

import type { TranscriptEntry, TurnMetric } from '../agent-sessions/types.js';

/** Times are epoch ms unless a comment says otherwise. A `string` clock is 24-hour `HH:MM` in the user's zone. */

/**
 * A moment the host works out in the user's zone. `hour`: 60 minutes from now. `evening`: today 19:00, after 18:00 in
 * two hours. `tomorrow`: the end of the next day's quiet hours, 08:00 when they are off. A number is epoch ms.
 */
export type When = 'hour' | 'evening' | 'tomorrow' | number;

// ---- Notes -------------------------------------------------------------------------------------------------------

export const NOTE_KINDS = ['rule', 'preference', 'person', 'fact', 'plan'] as const;
/** `rule`: always or never, in the user's own words. `plan`: something with a date. */
export type NoteKind = (typeof NOTE_KINDS)[number];

/** Who wrote a note or a change: the user on a page, the agent in the chat, the memory writer, the nightly tidy. */
export type NoteAuthor = 'person' | 'agent' | 'writer' | 'tidy';

export interface PersonalNote {
  id: string;
  kind: NoteKind;
  text: string;
  /** The user's own words it comes from; null for a note the user typed on the Memory page. */
  quote: string | null;
  by: NoteAuthor;
  /** The thread session the quote is in. */
  sessionId: string | null;
  createdAt: number;
  updatedAt: number;
  /** The end of the last day a plan matters. */
  expiresAt: number | null;
  /** Goes to the agent before every other note but a rule. */
  pinned: boolean;
  /** The agent has it in the current session. */
  inPrompt: boolean;
}

/** One change of a note, with what Undo needs. */
export interface NoteChange {
  id: number;
  noteId: string;
  at: number;
  by: NoteAuthor;
  op: 'add' | 'edit' | 'forget' | 'restore' | 'merge' | 'end';
  /**
   * The note's text after the change; the text before it for `forget`, `end` and `merge`. Empty once a forgotten note
   * is gone.
   */
  text: string;
  /** The text before an edit. */
  before: string | null;
  /** The changes of one nightly tidy share a batch. */
  batch: string | null;
  undone: boolean;
  /** An undo would work now: the change is not undone, and nothing newer has changed the note. */
  canUndo?: boolean;
}

export interface NoteInput {
  kind: NoteKind;
  text: string;
  expiresAt?: number | null;
  pinned?: boolean;
}

// ---- Jobs --------------------------------------------------------------------------------------------------------

export const JOB_KINDS = ['routine', 'monitor', 'reminder', 'task'] as const;
/**
 * `routine`: a run at a time. `monitor`: looks at one thing and runs when it changed. `reminder`: tells the user its
 * title at a time and needs no model. `task`: one run in the background, now or later.
 */
export type JobKind = (typeof JOB_KINDS)[number];

/** `draft`: made by the agent and off until the user turns it on. */
export type JobState = 'draft' | 'on' | 'paused' | 'ended';

export const WEEKDAYS = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'] as const;
export type Weekday = (typeof WEEKDAYS)[number];

export type Plan =
  /** `at` 0, for a task: at once. */
  | { type: 'once'; at: number }
  /** `every`: each week or each second one, counted from the week that holds the local date `from` (`YYYY-MM-DD`). */
  | { type: 'week'; days: Weekday[]; time: string; every: 1 | 2; from: string }
  /** A day past the month's end is its last day. */
  | { type: 'month'; day: number; time: string }
  /** 29 February is 28 February in other years. `month` counts from 1. */
  | { type: 'year'; month: number; day: number; time: string }
  | { type: 'every'; minutes: number };

export type MonitorTarget =
  /** `lookFor`: words that pick the part of the page to compare; null compares all of it. */
  | { type: 'page'; url: string; lookFor: string | null }
  | { type: 'search'; query: string }
  | { type: 'feed'; url: string }
  /** Names, sizes and times only. */
  | { type: 'folder'; path: string };

/** The accounts of the user that Personal can read, each with a switch of its own. */
export const ACCOUNT_SOURCES = ['mail', 'messages', 'github'] as const;
export type AccountSource = (typeof ACCOUNT_SOURCES)[number];

export const JOB_READS = ['web', 'private', ...ACCOUNT_SOURCES, 'nothing'] as const;
/**
 * What a run may read beside its own data, one thing only: public pages, the user's notes and records (`private`), one
 * of their accounts, or nothing. A monitor of a page, a search or a feed takes `web` or `nothing`; one of a folder
 * takes `nothing`; so does a reminder.
 */
export type JobReads = (typeof JOB_READS)[number];

export function isAccountSource(value: string): value is AccountSource {
  return (ACCOUNT_SOURCES as readonly string[]).includes(value);
}

/** False for a value that a newer version of the app wrote: it is never run. */
export function isJobReads(value: string): value is JobReads {
  return (JOB_READS as readonly string[]).includes(value);
}

/** Where a result goes: a message, the next brief, or the Activity page only. */
export type JobDelivery = 'message' | 'brief' | 'log';

/**
 * Why due work has not started. `no-model`: no chat model on this computer. `limit`: the day's runs are used up.
 * `retry`: it could not start, and tries again soon.
 */
export type WaitReason =
  | 'engine-off'
  | 'no-model'
  | 'busy'
  | 'memory'
  | 'battery'
  | 'offline'
  | 'other-computer'
  | 'limit'
  | 'retry';

export interface PersonalSource {
  title: string;
  /** Null for a source that is no page: a file name, a note. */
  url: string | null;
}

/** `told`: a message. `brief`: kept for the brief. `quiet`: nothing to tell. `missed`: it did not run in its time. */
export type RunResult = 'told' | 'brief' | 'quiet' | 'failed' | 'cancelled' | 'missed';

export interface RunTick {
  id: string;
  at: number;
  /** Null while it runs or waits. For a monitor a tick is one day: `quiet` when it saw no change. */
  result: RunResult | null;
}

export interface PersonalRun {
  id: string;
  jobId: string | null;
  /** What ran: a job of the user, or the app's own work. */
  kind: JobKind | 'brief' | 'tidy';
  title: string;
  /** `late`: later than planned; the app does not know the reason. `change`: a monitor saw something new. */
  cause: 'time' | 'late' | 'change' | 'person';
  state: 'waiting' | 'running' | 'done' | 'failed' | 'cancelled';
  createdAt: number;
  startedAt: number | null;
  endedAt: number | null;
  result: RunResult | null;
  /** One sentence for the user: why it told, stayed quiet or failed. Empty while it runs. */
  why: string;
  messageId: string | null;
  /** The hidden session, for "What it did". Null when no model ran or its files are gone. */
  sessionId: string | null;
  model: string | null;
  tokens: number | null;
  sources: PersonalSource[];
}

/** `GET /api/personal/runs/:id`: "What it did". */
export interface PersonalRunBody {
  run: PersonalRun;
  message: PersonalMessage | null;
  /** What the model wrote, when the run told no message: it was kept for the brief or for this page only. Else null. */
  output: RunText | null;
  /** The steps, while the agent has them. */
  entries: TranscriptEntry[];
}

/** Markdown without links, as in a message. */
export interface RunText {
  message: string;
  report: string | null;
  question: string | null;
}

/** What a person may set when they make or change a job. */
export interface JobInput {
  kind: JobKind;
  /** For a reminder it is what the user is told. */
  title: string;
  /** What to do, for a reader who has not seen the chat. Empty for a reminder, and allowed empty for a monitor. */
  task: string;
  /** What is worth a message. Empty: tell each time. */
  tellWhen: string;
  /** Ends the job. Empty: the user stops it. */
  stopWhen: string;
  reads: JobReads;
  delivery: JobDelivery;
  plan: Plan;
  /** Monitors only. */
  target: MonitorTarget | null;
  /** Its notification comes in the quiet hours too. A reminder always does. */
  atNight: boolean;
}

/** The start of what a look at a page compares, so a person sees if it is their page. Text of the page. */
export interface LastRead {
  title: string | null;
  text: string;
  /** The page does not have the words to look for, so all of it is compared. */
  lacksWords: boolean;
}

export interface PersonalJob extends JobInput {
  id: string;
  state: JobState;
  /** The user's own words; null for a job made on a page. */
  quote: string | null;
  /** The plan in words: "Weekdays at 08:00", "Every hour". */
  when: string;
  nextAt: number | null;
  /** A paused job goes on by itself then; null: when the user resumes it. */
  pausedUntil: number | null;
  /** A change the agent proposes to a job that is on. The job goes on as it is until the user accepts it. */
  proposal: { input: JobInput; when: string; at: number } | null;
  /** The run that waits or runs now. */
  live: PersonalRun | null;
  waiting: WaitReason | null;
  /** A full sentence when the app paused the job or its last run failed. */
  problem: string | null;
  /** What the user answered to questions of its runs, oldest first, at most 5. */
  answers: Array<{ question: string; reply: string; at: number }>;
  by: 'person' | 'agent';
  createdAt: number;
  updatedAt: number;
  /** Monitors: the last look, the last change, and the looks of today. */
  checkedAt: number | null;
  changedAt: number | null;
  looksToday: number;
  /** Monitors of a page, from the first look that ended well. */
  lastRead?: LastRead;
  /** The newest finished run. */
  last: PersonalRun | null;
  /** At most 14, oldest first. */
  ticks: RunTick[];
  /** The agent proposed it, and it ended before the user ever turned it on. */
  neverOn?: boolean;
  /** The draft or the change that waits was written in a chat with text of somebody else, so its words can be from there. */
  fromPage?: true;
}

/**
 * `POST /api/personal/jobs/preview` with a {@link JobInput}. `jobId` in the body: the job whose card or form this is. A
 * target that the agent chose for it is then checked without a word to the site, until the user accepts it.
 */
export interface JobPreview {
  when: string;
  /** The next three times. */
  next: number[];
  /** A full sentence when the plan or target cannot work; null when it can. */
  problem: string | null;
}

// ---- Messages ----------------------------------------------------------------------------------------------------

export type MessageKind = 'reminder' | 'routine' | 'monitor' | 'task' | 'brief' | 'problem' | 'hello';

/** One line of a brief. */
export interface MessagePoint {
  text: string;
  actBy: number | null;
  jobId: string | null;
  source: PersonalSource | null;
  /** The run it came from, for all that the run said. Missing in a point of an older version. */
  runId?: string | null;
}

/** Something Personal says without being asked. It is in the thread from the moment it exists. */
export interface PersonalMessage {
  id: string;
  kind: MessageKind;
  title: string;
  /** At most a few sentences, Markdown without links. */
  text: string;
  /** The long form, Markdown without links. Null in lists: `hasReport` says that `GET …/messages/:id` has one. */
  report: string | null;
  hasReport: boolean;
  /** A brief's lines, at most 5; else empty. */
  points: MessagePoint[];
  /** One question the user has to decide. */
  question: string | null;
  /** By when the user has to act. */
  actBy: number | null;
  /** The only things in a message that open a page. */
  sources: PersonalSource[];
  jobId: string | null;
  runId: string | null;
  /** Its place in the thread: when the user was told. A `later` message moves to the time it comes back. */
  at: number;
  state: 'open' | 'later' | 'done';
  /** When a `later` message comes back. */
  laterUntil: number | null;
  /** The user's reply, when they answered it with a message. */
  reply: string | null;
  read: boolean;
  /** When its notification comes, while it waits for the end of the quiet hours. */
  notifyAt: number | null;
  /** It came without a notification: the day's limit was reached, or nothing in it needs the user. */
  silent: boolean;
  /** This message ended its job by the condition of the job, and the job is over still: "Turn on again" fits. */
  jobEnded?: boolean;
  /** Its job was deleted. */
  jobGone?: boolean;
}

/** `quieter`: "Less of this". The job's results go to the brief from now on; for a routine or a monitor only. */
export type MessageAnswer = 'done' | 'later' | 'quieter';

// ---- Today -------------------------------------------------------------------------------------------------------

/** One thing that waits for the user. */
export interface NeedItem {
  /** `draft:<job id>`, `change:<job id>`, `message:<message id>` or `problem:<job id>`. */
  id: string;
  /** `change`: a proposal for a job that is on. `message`: open, with a question, a date to act by, or a due reminder. */
  kind: 'draft' | 'change' | 'message' | 'problem';
  title: string;
  detail: string;
  at: number;
  jobId: string | null;
  messageId: string | null;
  /** A message with a question that has no answer yet. */
  asks?: boolean;
}

export interface ComingItem {
  jobId: string | null;
  /** `brief` is the next morning brief and has no job. */
  kind: JobKind | 'brief';
  title: string;
  at: number;
  /** A message that the user put off and that comes back then. */
  messageId?: string;
}

export interface PersonalToday {
  /** The brief of today; null before it. */
  brief: PersonalMessage | null;
  needs: NeedItem[];
  /** The next 48 hours, at most 8. */
  comingUp: ComingItem[];
  watching: { count: number; checkedAt: number | null; changedAt: number | null };
}

// ---- State -------------------------------------------------------------------------------------------------------

export interface PersonalNow {
  /** The thread answers now. */
  turn: { conversationId: string; startedAt: number } | null;
  running: {
    runId: string;
    jobId: string | null;
    kind: PersonalRun['kind'];
    title: string;
    startedAt: number;
    /** What it does, in a few words. */
    step: string;
  } | null;
  waiting: { count: number; why: WaitReason } | null;
  next: ComingItem | null;
}

/** Pushed with each change. A client loads a list again when its `rev` moved and the list is on the screen. */
export interface PersonalState {
  /** The user has switched Personal on. */
  on: boolean;
  /** The first run is done. It stays true when Personal is off. */
  isSetUp: boolean;
  /** The store does not open: another copy of the app has it, it is damaged, or a newer app wrote it. */
  problem: 'locked' | 'unreadable' | 'newer' | null;
  agentName: string;
  /** The IANA zone that every time of Personal is in: the one of the settings, else the computer's. */
  zone: string;
  isPaused: boolean;
  /** With `isPaused`: when it goes on by itself; null is "until I resume". */
  pausedUntil: number | null;
  /** The live session of the thread; null before the first message. */
  conversationId: string | null;
  now: PersonalNow;
  /** The number of {@link PersonalToday.needs}. */
  needs: number;
  /** Ids of messages nobody opened, newest first, at most 50. */
  unread: string[];
  /**
   * The user asked for a reminder or a note, and the answer made no record. Null after the next message or record.
   * `wish`: what they asked for; a reminder when the words ask for both.
   */
  notSet: { sessionId: string; text: string; at: number; wish?: 'reminder' | 'note' } | null;
  /** The engine of another computer answers the thread, and the notes stay away from it until the user allows it. */
  engineElsewhere: { allowed: boolean } | null;
  /** The accounts that Personal may read: connected, and their switch for Personal is on. */
  sources: Record<AccountSource, boolean>;
  /** They start at a time stamp, so a restart never repeats a number. Today is read again when any but `activity` moved. */
  rev: { thread: number; messages: number; jobs: number; notes: number; activity: number; settings: number };
}

export const WRITING_STYLES = ['short', 'warm', 'thorough'] as const;
export type WritingStyle = (typeof WRITING_STYLES)[number];

export interface PersonalSettings {
  agentName: string;
  /** What the agent calls the user; empty: no name. */
  userName: string;
  style: WritingStyle;
  /** The user's own line on how to write to them. */
  styleNote: string;
  /** The language of messages nobody asked for, as a tag (`de`, `en-GB`); null: the computer's. */
  language: string | null;
  brief: { on: boolean; time: string; days: 'daily' | 'weekdays'; wishes: string };
  quiet: { on: boolean; from: string; to: string };
  /**
   * Notifications a day from routines and monitors; 0: no limit. Past it a message comes without one. A task, Run now
   * and a reminder do not count.
   */
  perDay: number;
  /** An IANA zone; null: the computer's. */
  timeZone: string | null;
  /** Off: no memory writer, and the agent saves a note only when the user asks for it. */
  learn: boolean;
  /** Null: the model that Chat starts on. */
  modelId: string | null;
  /** Runs that need the model may start on battery. */
  onBattery: boolean;
  /** The notes may go to the engine of another computer. */
  notesElsewhere: boolean;
}

/** `POST /api/personal/start`: the answers of the first run. */
export interface PersonalStart {
  userName: string;
  language: string | null;
  style: WritingStyle;
  brief: PersonalSettings['brief'];
  quiet: PersonalSettings['quiet'];
  learn: boolean;
}

// ---- Thread ------------------------------------------------------------------------------------------------------

/** One session of the thread. An ended one is read only. */
export interface ThreadPart {
  sessionId: string;
  startedAt: number;
  endedAt: number | null;
  /**
   * Why it began: the first one, a new day, the last one was full, a note was forgotten, web search or an integration
   * went on or off.
   */
  why: 'first' | 'day' | 'full' | 'forgot' | 'web';
  /** Names of files of the part before it that are no longer open here. */
  closedFiles: string[];
}

/** `GET /api/personal/thread`, newest first. */
export interface PersonalThread {
  parts: ThreadPart[];
  hasMore: boolean;
}

/** `GET /api/personal/thread/:id`. The live part's entries also come by its conversation stream. */
export interface ThreadPartBody {
  part: ThreadPart;
  entries: TranscriptEntry[];
  turns: TurnMetric[];
  /** Told from the part's start until the next part's; the oldest part also has those before it. */
  messages: PersonalMessage[];
  /** What a message of the user was about, by its place among the user's messages of this part, from 0. */
  about: Record<string, string>;
  transcriptError: string | null;
}

/** `POST /api/personal/prompt`. A busy thread queues it. */
export interface PersonalPromptBody {
  text: string;
  /** Parts of `text` that came by paste or drop and are longer than 80 characters, exactly as they stand in it. */
  pasted?: string[];
  /** As in Chat. */
  attachments?: unknown[];
  /** `message:<id>` or `job:<id>`: what the user answers or wants to change. */
  about?: string;
}

/** `GET /api/personal/search`. */
export interface ThreadHit {
  sessionId: string;
  at: number;
  who: 'user' | 'agent';
  /** The words around the match. */
  text: string;
  /** The match stands in this message, a card of the thread. */
  messageId?: string;
}

// ---- Activity ----------------------------------------------------------------------------------------------------

export type ActivityFilter = 'all' | 'told' | 'quiet' | 'failed' | 'memory';

export interface ActivityItem {
  /** `run:<id>`, `note:<change id>`, `looks:<job id>:<day>` or `event:<id>`. */
  id: string;
  at: number;
  /** `looks`: the checks of one monitor on one day that saw no change. */
  type: 'run' | 'note' | 'looks' | 'event';
  title: string;
  detail: string;
  run: PersonalRun | null;
  change: NoteChange | null;
  looks: { jobId: string; count: number } | null;
}

// ---- Limits ------------------------------------------------------------------------------------------------------

export const PERSONAL_LIMITS = {
  notes: 2_000,
  /** Jobs that are on, paused or a draft. */
  jobs: 100,
  monitors: 30,
  /** Of them the drafts, which wait on a card: a page that asks for more and more leaves room for the user's own. */
  drafts: 20,
  title: 80,
  task: 4_000,
  condition: 400,
  noteText: 400,
  quote: 500,
  message: 600,
  report: 12_000,
  wishes: 1_000,
  styleNote: 200,
  name: 40,
} as const;

/** The shortest check interval in minutes, by what a monitor looks at. */
export const MONITOR_MIN_MINUTES: Record<MonitorTarget['type'], number> = { page: 15, search: 60, feed: 15, folder: 1 };
export const MONITOR_DEFAULT_MINUTES: Record<MonitorTarget['type'], number> = {
  page: 60,
  search: 360,
  feed: 60,
  folder: 5,
};
/** The shortest repeat of a reminder and of a routine, in minutes. */
export const REMINDER_MIN_MINUTES = 15;
export const ROUTINE_MIN_MINUTES = 60;
