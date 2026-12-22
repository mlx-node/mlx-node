// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { formatClock, formatDay, formatDayLong } from '../../../lib/format';
import type {
  RoutineDay,
  RoutineDelivery,
  RoutineKind,
  RoutineReads,
  RoutineResult,
  RoutineTarget,
  RoutineWait,
} from './routine-types';

const MINUTE = 60_000;

/** Every fixed word of the list, the open row and the form. */
export const ROUTINES = {
  list: 'Routines',
  groups: {
    routine: 'Routines',
    monitor: 'Monitors',
    reminder: 'Reminders',
    task: 'Tasks',
  } satisfies Record<RoutineKind, string>,
  one: {
    routine: 'Routine',
    monitor: 'Monitor',
    reminder: 'Reminder',
    task: 'Task',
  } satisfies Record<RoutineKind, string>,
  on: (on: number, all: number) => `${on} of ${all} on`,

  next: 'Next',
  dueNow: 'due now',
  running: 'Running',
  draft: 'Waits for you to turn it on',
  paused: 'Paused',
  pausedUntil: (time: string) => `Paused until ${time}`,
  ended: 'Ended',
  waits: {
    'engine-off': 'Waits for the engine',
    'no-model': 'Waits for a model',
    loading: 'Waits while the model loads',
    busy: 'Waits for the model',
    memory: 'Waits for free memory',
    battery: 'Waits for power',
    offline: 'Waits for a connection',
    'other-computer': 'Waits for the other computer',
    limit: 'Waits for tomorrow, today is full',
  } satisfies Record<RoutineWait, string>,
  waitsTurn: 'Waits for its turn',
  proposal: 'Change suggested',
  proposalShort: 'Change',
  noRuns: 'No runs yet',
  lastRun: (time: string) => `Last run ${time}`,
  noLooks: 'Not looked yet',
  lastLook: (time: string) => `Looked ${time}`,
  looksToday: (count: number) => (count === 1 ? '1 look today' : `${count} looks today`),

  switchName: (title: string) => `${title} is on`,
  run: 'Run now',
  runName: (title: string) => `Run ${title} now`,
  stop: 'Stop',
  stopName: (title: string) => `Stop ${title}`,
  more: (title: string) => `More for ${title}`,
  change: 'Change',
  changeName: (title: string) => `Change ${title}`,
  remove: 'Delete',
  pause: 'Pause',
  pauseName: (title: string) => `Pause ${title}`,
  pauseChoice: {
    hour: 'For an hour',
    evening: 'Until this evening',
    tomorrow: 'Until tomorrow',
    open: 'Until I turn it on',
  },
  again: 'Turn on again',
  setAgain: 'Set again',

  results: {
    told: 'Told you',
    brief: 'Kept for the brief',
    quiet: 'Nothing to tell',
    failed: 'Failed',
    cancelled: 'Stopped',
    missed: 'Missed',
  } satisfies Record<RoutineResult, string>,
  /** A monitor's quiet day or run. */
  noChange: 'No change',
  live: 'Running',
  liveWaits: 'Waiting',
  ticks: (title: string, count: number, unit: 'run' | 'day', parts: string) =>
    `${title}, last ${count === 1 ? unit : `${count} ${unit}s`}: ${parts}`,

  /** The marks of a row, as one sentence for a screen reader. */
  readsLine: { web: 'Reads the web', private: 'Reads your own records', nothing: '' } satisfies Record<
    RoutineReads,
    string
  >,
  goesLine: {
    message: 'Sends a message',
    brief: 'Goes in the brief',
    log: 'Shows in Activity only',
  } satisfies Record<RoutineDelivery, string>,
  goesShort: { message: 'Message', brief: 'Brief', log: 'Activity' } satisfies Record<RoutineDelivery, string>,
  watches: (what: string) => `Watches ${what}`,

  result: 'Last result',
  task: 'What it does',
  reminds: (title: string) => `Reminds you: ${title}`,
  facts: {
    quote: 'In your words',
    target: 'Watches',
    lookFor: 'Looks for',
    reads: 'Reads',
    tells: 'Tells you',
    goes: 'Goes to',
    night: 'At night',
    looked: 'Last look',
    changed: 'Last change',
    stops: 'Stops',
  },
  reads: {
    web: 'The web',
    private: 'Your own notes and records',
    nothing: 'Only its own data',
  } satisfies Record<RoutineReads, string>,
  goes: {
    message: 'A message in the chat',
    brief: 'Your next brief',
    log: 'Activity only',
  } satisfies Record<RoutineDelivery, string>,
  tellsAlways: 'Each time',
  tellsChange: 'At each change',
  tellsDone: 'When it is done',
  stopsNever: 'When you turn it off',
  nightAlso: 'Notifies in the quiet hours too',
  noChangeYet: 'None yet',
  allPage: 'The whole page',
  readMore: 'Show more',
  readLess: 'Show less',

  runs: 'Last runs',
  runsNone: 'No runs yet. Each run shows here with its reason.',
  runsLoading: 'Loading the last runs',
  runsMore: (count: number) => (count === 1 ? 'Show 1 more run' : `Show ${count} more runs`),
  runsLess: 'Show fewer runs',
  answers: 'Your answers',
  causes: { late: 'late', change: 'after a change', person: 'started by you' },
  runOpen: 'What it did',
  runOpenName: (time: string) => `What it did, ${time}`,
} as const;

export const DAY_NAMES: Record<RoutineDay, { short: string; long: string }> = {
  mon: { short: 'Mon', long: 'Monday' },
  tue: { short: 'Tue', long: 'Tuesday' },
  wed: { short: 'Wed', long: 'Wednesday' },
  thu: { short: 'Thu', long: 'Thursday' },
  fri: { short: 'Fri', long: 'Friday' },
  sat: { short: 'Sat', long: 'Saturday' },
  sun: { short: 'Sun', long: 'Sunday' },
};

/** Local midnight of the day `days` after the one that holds `ms`. */
export function dayStart(ms: number, days = 0): number {
  const day = new Date(ms);
  return new Date(day.getFullYear(), day.getMonth(), day.getDate() + days).getTime();
}

/** A coming time as it reads inside a sentence: "in 25 min", "today at 17:00", "Fri, Dec 25 at 08:00". */
export function nextText(at: number, now: number): string {
  const left = at - now;
  if (left <= 0) return ROUTINES.dueNow;
  if (left < 60 * MINUTE) return `in ${Math.max(1, Math.round(left / MINUTE))} min`;
  return clockText(at, now);
}

/** Like {@link nextText}, always with the clock: "today at 17:00", "tomorrow at 08:00". */
export function clockText(at: number, now: number): string {
  const day = dayStart(at);
  const name =
    day === dayStart(now)
      ? 'today'
      : day === dayStart(now, 1)
        ? 'tomorrow'
        : day === dayStart(now, -1)
          ? 'yesterday'
          : formatDayLong(at);
  return `${name} at ${formatClock(at)}`;
}

/** A past time inside a sentence: "just now", "12 min ago", "today at 08:00", "Dec 20 at 08:00". */
export function pastText(at: number, now: number): string {
  const gone = now - at;
  if (gone < MINUTE) return 'just now';
  if (gone < 60 * MINUTE) return `${Math.floor(gone / MINUTE)} min ago`;
  return at >= dayStart(now, -1) ? clockText(at, now) : `${formatDay(at)} at ${formatClock(at)}`;
}

export function capital(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Words that have a capital letter only at the start of a sentence. A name keeps its own. */
const STARTS = new Set([
  'a',
  'all',
  'an',
  'any',
  'at',
  'each',
  'it',
  'more',
  'new',
  'no',
  'one',
  'only',
  'something',
  'the',
  'there',
  'they',
]);

/** A whole sentence as the rest of another one: "There is a new article." reads "there is a new article". */
export function clause(text: string): string {
  const end = text.endsWith('.') && !text.endsWith('..') ? text.length - 1 : text.length;
  const space = text.indexOf(' ');
  const first = text.slice(0, space === -1 ? end : space).toLowerCase();
  return STARTS.has(first) ? text.charAt(0).toLowerCase() + text.slice(1, end) : text.slice(0, end);
}

/** The address, words or folder a monitor looks at. */
export function targetText(target: RoutineTarget): string {
  if (target.type === 'page' || target.type === 'feed') return target.url;
  return target.type === 'search' ? target.query : target.path;
}

/** The day of a tick that stands for a whole day: "today", "yesterday", "Dec 20". */
export function pastDay(at: number, now: number): string {
  const day = dayStart(at);
  if (day === dayStart(now)) return 'today';
  return day === dayStart(now, -1) ? 'yesterday' : formatDay(at);
}

/** Words of the form. A chip's value is lower case; the first one of a sentence is drawn with a capital. */
export const ROUTINE_FORM = {
  kind: 'Kind',
  title: 'Name',
  titlePlaceholder: {
    routine: 'Morning reading',
    monitor: 'Tickets for Friday',
    task: 'Compare three routers',
  },
  submit: {
    routine: 'Add routine',
    monitor: 'Add monitor',
    reminder: 'Set reminder',
    task: 'Start task',
    taskLater: 'Plan task',
  },
  cancel: 'Cancel',

  often: 'How often',
  oftenValue: {
    now: 'now',
    once: 'once',
    day: 'every day',
    weekday: 'every weekday',
    days: 'every week',
    weeks: 'every 2 weeks',
    month: 'every month',
    year: 'every year',
    every: 'every',
  },
  oftenChoice: {
    now: 'Now',
    once: 'Once',
    day: 'Every day',
    weekday: 'Every weekday',
    days: 'Every week, on chosen days',
    weeks: 'Every 2 weeks',
    month: 'Every month',
    year: 'Every year',
    every: 'Every few hours',
  },
  later: 'later',
  laterChoice: 'Later',

  days: 'Days',
  firstWeek: 'First week',
  thisWeek: 'this week',
  nextWeek: 'next week',
  monthDay: 'Day of the month',
  monthDayNote: 'A shorter month uses its last day.',
  month: 'Month',
  interval: 'Time between two runs',
  date: 'Day',
  otherDate: 'Another day',
  time: 'Time',

  remind: 'Remind me',
  remindTo: 'to',
  reminder: 'What to remind you of',
  reminderPlaceholder: 'call the school',
  start: 'Start',
  andDo: 'and do this:',
  doThis: 'do this:',
  task: 'What to do',
  taskPlaceholder: {
    routine: 'Find three good articles on battery research from the last day. Give each one line and a link.',
    task: 'Compare three routers under 200 euros and say which one fits a small flat.',
  },

  watch: 'Watch',
  watchKind: 'What to watch',
  watchValue: { page: 'a page', search: 'a web search', feed: 'the posts of a site', folder: 'a folder' },
  watchNote: {
    page: 'New, gone or changed text',
    search: 'New results for some words',
    feed: 'New entries of its feed',
    folder: 'New, changed or gone files',
  },
  watchField: { page: 'Address', search: 'Words to search for', feed: 'Address of the site or feed', folder: 'Folder' },
  watchPlaceholder: {
    page: 'https://example.com/tickets',
    search: 'new e-ink tablets',
    feed: 'https://example.com/blog',
    folder: '~/Documents/Invoices',
  },
  pickFolder: 'Choose',
  compare: 'Compare',
  compareLabel: 'What to compare',
  wholePage: 'the whole page',
  lookFor: (words: string) => `the part about “${words}”`,
  lookForChoice: 'Only the part about',
  lookForField: 'Words on the page',
  lookForPlaceholder: 'price, in stock',
  onChange: 'What to do with a change (optional)',
  onChangePlaceholder: 'Say what is new and if it matters to me.',

  reads: 'What it reads',
  itReads: 'It reads',
  readsValue: { web: 'the web', private: 'my notes and records', nothing: 'nothing else' },
  readsMonitor: { web: 'the change and the web', private: 'my notes and records', nothing: 'only the change' },
  readsNote: {
    web: 'Searches and opens public pages',
    private: 'Notes, earlier talks and jobs. No web',
    nothing: 'Works from the text above only',
  },
  readsMonitorNote: {
    web: 'Can look up more about it',
    private: '',
    nothing: 'What is new, gone or changed',
  },

  tell: 'When it tells you',
  itTells: 'It tells me',
  andTells: 'and tells me',
  tellAlways: 'each time',
  tellChange: 'at each change',
  tellIf: (words: string) => `when ${clause(words)}`,
  tellChoice: 'Only when',
  tellField: 'Tell me when',
  tellPlaceholder: 'the price is under 300 euros',

  goes: 'Where it tells you',
  goesValue: { message: 'in a message', brief: 'in the brief', log: 'in Activity only' },
  goesNote: {
    message: 'A message in the chat, with a notification',
    brief: 'Kept for the next morning brief',
    log: 'No message, only a line in Activity',
  },
  night: 'Quiet hours',
  nightValue: { wait: 'after quiet hours', also: 'at any hour' },
  nightNote: { wait: 'A notification waits until they end', also: 'It can notify you at night' },

  stops: 'When it stops',
  itStops: 'It stops',
  stopNever: 'when I turn it off',
  stopIf: (words: string) => `when ${clause(words)}`,
  stopChoice: 'By itself, when',
  stopField: 'Stop when',
  stopPlaceholder: 'the tickets are sold out',

  next: 'Next:',
  atOnce: 'Starts as soon as you add it.',
  missing: {
    title: 'Give it a name.',
    reminder: 'Say what to remind you of.',
    task: 'Say what to do.',
    page: 'Give the address of the page.',
    search: 'Give the words to search for.',
    feed: 'Give the address of the site.',
    folder: 'Choose a folder.',
  },
} as const;

export const MONTHS = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
] as const;

/** An interval after "every": "hour", "2 hours", "15 minutes". */
export function intervalText(minutes: number): string {
  if (minutes % 60 !== 0) return minutes === 1 ? 'minute' : `${minutes} minutes`;
  return minutes === 60 ? 'hour' : `${minutes / 60} hours`;
}
