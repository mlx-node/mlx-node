// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.

export type RoutineKind = 'routine' | 'monitor' | 'reminder' | 'task';
export type RoutineState = 'draft' | 'on' | 'paused' | 'ended';
export type RoutineDay = 'mon' | 'tue' | 'wed' | 'thu' | 'fri' | 'sat' | 'sun';

export type RoutinePlan =
  /** `at` {@link AT_ONCE}: as soon as it is saved. */
  | { type: 'once'; at: number }
  /** `every`: each week or each second one, counted from the week that holds the local date `from` (`YYYY-MM-DD`). */
  | { type: 'week'; days: RoutineDay[]; time: string; every: 1 | 2; from: string }
  /** A day past the month's end is its last day. */
  | { type: 'month'; day: number; time: string }
  /** `month` counts from 1. */
  | { type: 'year'; month: number; day: number; time: string }
  | { type: 'every'; minutes: number };

/** `at` of a `once` plan with no time of its own. It never becomes a past time while the form is open. */
export const AT_ONCE = 0;

export type RoutineTarget =
  /** `lookFor`: words that pick the part of the page to compare; null compares all of it. */
  | { type: 'page'; url: string; lookFor: string | null }
  | { type: 'search'; query: string }
  | { type: 'feed'; url: string }
  | { type: 'folder'; path: string };

export type RoutineReads = 'web' | 'private' | 'mail' | 'messages' | 'github' | 'nothing';
/** The accounts of the user that a routine or a task can read. */
export type RoutineSources = Readonly<Record<'mail' | 'messages' | 'github', boolean>>;
export type RoutineDelivery = 'message' | 'brief' | 'log';
/** Where a result ends up. `silent`: the brief is off, so what was for it comes as a message without a notification. */
export type RoutinePlace = RoutineDelivery | 'silent';

/** Why a due run has not started. `limit`: the day's runs are used up. */
export type RoutineWait =
  | 'engine-off'
  | 'no-model'
  | 'busy'
  | 'memory'
  | 'battery'
  | 'offline'
  | 'other-computer'
  | 'limit'
  | 'retry';

/** `told`: a message. `brief`: held for the brief. `quiet`: nothing to tell. `missed`: the computer was off or asleep. */
export type RoutineResult = 'told' | 'brief' | 'quiet' | 'failed' | 'cancelled' | 'missed';

export interface RoutineTick {
  id: string;
  at: number;
  /** Null while it runs or waits. For a monitor a tick is one day: `quiet` when it saw no change. */
  result: RoutineResult | null;
}

export interface RoutineRun {
  id: string;
  /** `late`: later than planned. `change`: a monitor saw something new. */
  cause: 'time' | 'late' | 'change' | 'person';
  state: 'waiting' | 'running' | 'done' | 'failed' | 'cancelled';
  createdAt: number;
  startedAt: number | null;
  endedAt: number | null;
  result: RoutineResult | null;
  /** One sentence: why it told, stayed quiet or failed. Empty while it runs. */
  why: string;
  /** Null when no model ran, so there is nothing to look into. */
  sessionId: string | null;
}

export interface RoutineAnswer {
  question: string;
  reply: string;
  at: number;
}

/** How long a pause of one of them is. The host works out the time. Null: until the user turns it on. */
export type RoutinePauseUntil = 'hour' | 'evening' | 'tomorrow' | null;

export interface RoutineItem {
  id: string;
  kind: RoutineKind;
  state: RoutineState;
  title: string;
  /** What to do. Empty for a plain reminder. */
  task: string;
  /** The user's own words; null when it was made on a page. */
  quote: string | null;
  /** What is worth a message. Empty: each time. */
  tellWhen: string;
  /** What ends it. Empty: the user does. */
  stopWhen: string;
  reads: RoutineReads;
  delivery: RoutineDelivery;
  plan: RoutinePlan;
  /** Monitors only. */
  target: RoutineTarget | null;
  /** Its notification comes in the quiet hours too. */
  atNight: boolean;
  /** The plan in words: "Weekdays at 08:00". */
  when: string;
  nextAt: number | null;
  /** A paused one goes on by itself then; null: when the user turns it on. */
  pausedUntil: number | null;
  /** The run that waits or runs now. */
  live: RoutineRun | null;
  waiting: RoutineWait | null;
  /** A full sentence when it was paused for a fault or its last run failed. */
  problem: string | null;
  /** A change waits for the user's answer: the row says so. The page shows it in `notice`. */
  proposal?: object | null;
  /** Monitors: the last look, the last change, and how often it looked today. */
  checkedAt?: number | null;
  changedAt?: number | null;
  looksToday?: number;
  /** What the user answered to its questions, oldest first. The next run reads it. */
  answers?: readonly RoutineAnswer[];
  /** The newest finished run. */
  last: RoutineRun | null;
  /** Oldest first. The row draws the last 14. */
  ticks: readonly RoutineTick[];
  /** The agent proposed it, and it ended before the user ever turned it on. */
  neverOn?: boolean;
}

/** What a person sets when they make or change one. */
export interface RoutineDraft {
  kind: RoutineKind;
  /** For a reminder it is what the user is told. */
  title: string;
  task: string;
  tellWhen: string;
  stopWhen: string;
  reads: RoutineReads;
  delivery: RoutineDelivery;
  plan: RoutinePlan;
  target: RoutineTarget | null;
  /** Its notification comes in the quiet hours too. A reminder always does. */
  atNight: boolean;
}
