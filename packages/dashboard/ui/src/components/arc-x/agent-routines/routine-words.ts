// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { momentWords } from '../../../lib/personal/moment-words';
import { PERSONAL } from '../../../lib/personal/personal-strings';
import type {
  RoutineDay,
  RoutineItem,
  RoutineKind,
  RoutinePlace,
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

  // With its colon: "Next Friday" would be the one of the week after.
  next: 'Next:',
  dueNow: 'due now',
  running: 'Running',
  draft: 'Waits for you to turn it on',
  paused: 'Paused',
  pausedUntil: (time: string) => `Paused until ${time}`,
  ended: 'Ended',
  /** A proposal that the user refused: it never ran. */
  notOn: 'Not turned on',
  /** The same words as in the conversation. */
  waits: PERSONAL.waiting satisfies Record<RoutineWait, string>,
  waitsTurn: 'Waits for its turn',
  proposal: 'Change suggested',
  proposalShort: 'Change',
  noRuns: 'Has not run yet',
  lastRun: (time: string) => `Ran ${time}`,
  missedRun: (time: string) => `Missed ${time}`,
  noLooks: 'Not looked yet',
  lastLook: (time: string) => `Looked ${time}`,
  looksToday: (count: number) => (count === 1 ? '1 look today' : `${count} looks today`),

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
  turnOn: 'Turn on',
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
  /** A quiet day of a monitor. When it runs there was a change. */
  noChange: 'No change',
  live: 'Running',
  liveWaits: 'Waiting',
  ticks: (title: string, count: number, unit: 'time' | 'day', parts: string) =>
    `${title}, last ${count === 1 ? unit : `${count} ${unit}s`}: ${parts}`,

  /** The marks of a row, as one sentence for a screen reader. */
  readsLine: {
    web: 'Reads the web',
    private: 'Reads your notes and records',
    mail: 'Reads your mail',
    messages: 'Reads your messages',
    github: 'Reads GitHub',
    nothing: '',
  } satisfies Record<RoutineReads, string>,
  goesLine: {
    message: 'Sends a message',
    brief: 'Goes in the brief',
    log: 'Shows in Activity only',
    silent: 'Sends a message without a notification',
  } satisfies Record<RoutinePlace, string>,
  goesShort: { message: 'Message', brief: 'Brief', log: 'Activity', silent: 'Message' } satisfies Record<
    RoutinePlace,
    string
  >,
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
    web: 'The web, not your notes',
    private: 'Your notes and records, not the web',
    mail: 'Your mail, not the web',
    messages: 'Your messages, not the web',
    github: 'GitHub, not the web',
    nothing: 'Only this text',
  } satisfies Record<RoutineReads, string>,
  /** For `nothing` with a target. */
  readsTarget: 'Only what it looks at',
  goes: {
    message: 'A message in Personal',
    brief: 'Your next brief',
    log: 'Activity only',
    silent: 'A message without a notification, the brief is off',
  } satisfies Record<RoutinePlace, string>,
  tellsAlways: 'Each time',
  tellsChange: 'At each change',
  tellsDone: 'When it is done',
  stopsNever: 'When you turn it off',
  nightAlso: 'Notifies in the quiet hours too',
  noChangeYet: 'None yet',
  allPage: 'The whole page',
  readMore: 'Show more',
  readLess: 'Show less',

  runs: 'History',
  runsNone: 'Nothing yet. What it does shows here, with the reason.',
  runsLoading: 'Loading the history',
  runsMore: (count: number) => `Show ${count} more`,
  runsLess: 'Show fewer',
  answers: 'Your answers',
  causes: { late: 'later than planned', change: 'after a change', person: 'started by you' },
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

/** A coming time as it reads inside a sentence: "in 25 min", "today at 17:00", "Friday at 08:00". */
export function nextText(at: number, now: number): string {
  const left = at - now;
  if (left <= 0) return ROUTINES.dueNow;
  if (left < 60 * MINUTE) return `in ${Math.max(1, Math.round(left / MINUTE))} min`;
  return momentWords(at, now);
}

/** A past time inside a sentence: "just now", "12 min ago", "today at 08:00", "Friday at 08:00". */
export function pastText(at: number, now: number): string {
  const gone = now - at;
  if (gone < MINUTE) return 'just now';
  if (gone < 60 * MINUTE) return `${Math.floor(gone / MINUTE)} min ago`;
  return momentWords(at, now);
}

export function capital(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Words that have a capital letter only at the start of a sentence. Any other keeps its own: it can be a name. */
const STARTS = new Set(
  (
    'a all an another any anyone anything articles at each every everything files he it its more my new news no nothing ' +
    'one only our people posts price prices she some someone something that the there these they this those tickets we ' +
    'you your'
  ).split(' '),
);
const JOINS = new Set(['when', 'whenever', 'if', 'until']);
const SOON = 'as soon as ';

/** The first word in small letters, up to a space or an apostrophe: "It's sold out" begins with "it". */
function firstWord(text: string): string {
  let end = 0;
  while (end < text.length && !" '’".includes(text.charAt(end))) end += 1;
  return text.slice(0, end).toLowerCase();
}

/** A condition without the word that joins it: "Only if it rains" gives "it rains". */
function withoutJoin(text: string): string {
  if (text.toLowerCase().startsWith(SOON)) return text.slice(SOON.length).trim();
  const word = firstWord(text);
  const rest = text.slice(word.length).trim();
  if (rest === '') return text;
  if (JOINS.has(word)) return rest;
  return word === 'only' && JOINS.has(firstWord(rest)) ? withoutJoin(rest) : text;
}

/** A condition of the user as the rest of a sentence: "There is a new article." reads "when there is a new article". */
export function whenText(condition: string): string {
  const text = withoutJoin(condition.trim());
  const end = text.endsWith('.') && !text.endsWith('..') ? text.length - 1 : text.length;
  const isSmall = STARTS.has(firstWord(text.slice(0, end)));
  return `when ${isSmall ? text.charAt(0).toLowerCase() : text.charAt(0)}${text.slice(1, end)}`;
}

/** When it tells, for a line of its own: "Each time", "When there is a new article". */
export function tellsText(item: Pick<RoutineItem, 'kind' | 'tellWhen'>): string {
  if (item.tellWhen !== '') return capital(whenText(item.tellWhen));
  if (item.kind === 'task') return ROUTINES.tellsDone;
  return item.kind === 'monitor' ? ROUTINES.tellsChange : ROUTINES.tellsAlways;
}

/** What ends it: "When you turn it off", "When the tickets are sold out". */
export function stopsText({ stopWhen }: Pick<RoutineItem, 'stopWhen'>): string {
  return stopWhen === '' ? ROUTINES.stopsNever : capital(whenText(stopWhen));
}

/** What it may read. A monitor without the web reads only what it looks at. */
export function readsText({ reads, target }: Pick<RoutineItem, 'reads' | 'target'>): string {
  return reads === 'nothing' && target !== null ? ROUTINES.readsTarget : ROUTINES.reads[reads];
}

/** Where a result ends up. A task and a reminder always tell, whatever they were given. */
export function placeOf(item: Pick<RoutineItem, 'kind' | 'delivery'>, isBriefOff: boolean): RoutinePlace {
  if (item.kind === 'task' || item.kind === 'reminder') return 'message';
  return item.delivery === 'brief' && isBriefOff ? 'silent' : item.delivery;
}

/** The address, words or folder a monitor looks at. */
export function targetText(target: RoutineTarget): string {
  if (target.type === 'page' || target.type === 'feed') return target.url;
  return target.type === 'search' ? target.query : target.path;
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
  /** `every` of a monitor. */
  oftenLooks: 'Every few minutes or hours',
  later: 'later',
  laterChoice: 'Later',

  days: 'Days',
  firstWeek: 'First week',
  thisWeek: 'this week',
  nextWeek: 'next week',
  monthDay: 'Day of the month',
  monthDayNote: 'A shorter month uses its last day.',
  month: 'Month',
  interval: 'Time in between',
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
    routine: 'Find three good articles on battery research from the last day. Give each one line and name the site.',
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
  lookForPlaceholder: 'such as the name of the product',
  onChange: 'What to do with a change (optional)',
  onChangePlaceholder: 'Say what is new and if it matters to me.',

  reads: 'What it reads',
  itReads: 'It reads',
  readsValue: {
    web: 'the web',
    private: 'my notes and records',
    mail: 'my mail',
    messages: 'my messages',
    github: 'GitHub',
    nothing: 'only this text',
  },
  readsMonitor: {
    web: 'what it looks at and the web',
    private: 'my notes and records',
    mail: 'my mail',
    messages: 'my messages',
    github: 'GitHub',
    nothing: 'only what it looks at',
  },
  readsNote: {
    web: 'Searches and opens public pages',
    private: 'Notes, earlier conversations and routines. No web',
    mail: 'Searches and reads mail. No web, no notes',
    messages: 'Searches and reads messages. No web, no notes',
    github: 'Reviews, pull requests, issues and checks. No web, no notes',
    nothing: 'No web, no notes',
  },
  readsMonitorNote: {
    web: 'Can look up more about it',
    private: '',
    mail: '',
    messages: '',
    github: '',
    nothing: 'What is new, gone or changed',
  },

  tell: 'When it tells you',
  itTells: 'It tells me',
  andTells: 'and tells me',
  tellAlways: 'each time',
  tellChange: 'at each change',
  tellDone: 'when it is done',
  tellChoice: 'Only when',
  tellField: 'Tell me when',
  tellPlaceholder: 'the price is under 300 euros',

  goes: 'Where it tells you',
  goesChoice: { message: 'In a message', brief: 'In the brief', log: 'In Activity only' },
  goesValue: {
    message: 'in a message',
    brief: 'in the brief',
    log: 'in Activity only',
    silent: 'in a message without a notification',
  } satisfies Record<RoutinePlace, string>,
  goesNote: {
    message: 'A message in Personal, with a notification',
    brief: 'Kept for the next morning brief',
    log: 'No message, only a line in Activity',
    silent: 'A message without a notification, the brief is off',
  } satisfies Record<RoutinePlace, string>,
  night: 'Quiet hours',
  nightValue: { wait: 'but not in quiet hours', also: 'also in quiet hours' },
  nightNote: { wait: 'A notification waits until they end', also: 'It can notify you at night' },

  stops: 'When it stops',
  itStops: 'It stops',
  stopNever: 'when I turn it off',
  stopChoice: 'By itself, when',
  stopField: 'Stop when',
  stopPlaceholder: 'the tickets are sold out',

  next: 'Next:',
  atOnce: 'Starts as soon as you add it.',
  /** Before the next times of a new monitor. */
  looksAtOnce: 'It looks as soon as you add it.',
  /** Under a text that comes near its limit. */
  length: (length: number, max: number) => `${length} of ${max} characters`,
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

/** An interval after "every": "hour", "2 hours", "15 minutes", "3 days". */
export function intervalText(minutes: number): string {
  if (minutes % 1440 === 0) return minutes === 1440 ? 'day' : `${minutes / 1440} days`;
  if (minutes % 60 !== 0) return minutes === 1 ? 'minute' : `${minutes} minutes`;
  return minutes === 60 ? 'hour' : `${minutes / 60} hours`;
}
