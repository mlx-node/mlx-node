/**
 * The morning brief: at most three points from the app's own records and from what routines and monitors kept for it.
 * The app writes a short one itself. With more to choose from a run picks by number, and what it did not pick stands
 * in the brief's long form, so nothing is lost.
 */

import type { DayClock } from './day-words.js';
import { BRIEF_POINTS, POINT_CHARS, shownLine, type BriefOutput } from './output.js';
import { DAY_MINUTES, nextTime } from './plan.js';
import type { NewMessage, PersonalStore } from './ports.js';
import { hasRelativeDay } from './said-time.js';
import type { MessagePoint, PersonalNote, PersonalSettings, PersonalSource, Plan } from './types.js';
import { addDays, dateIn, endOfDay, isClock, localOf, momentLabel, partsOf, shortDay } from './zone-time.js';

const LINES_MAX = 40;
const DAY_MS = 86_400_000;
/** An older question or kept line is no news: the brief was off, or the computer. */
const FRESH_MS = 14 * DAY_MS;
/** A brief later than this is not made up for. */
export const BRIEF_LATE_MAX_MS = DAY_MS / 6;

/** What an earlier day left open can still need the user: the brief says only what it knows. */
export const NOTHING_TODAY = 'Nothing new for today.';

/** One thing a brief can be about. Its place in the list, from 1, is its number. */
export interface BriefLine {
  text: string;
  /** What a reader must not miss: the time of a reminder, the last day of a plan, a date to act by. */
  actBy: number | null;
  jobId: string | null;
  source: PersonalSource | null;
  /** The kept line it comes from. */
  itemId: number | null;
  /** The run that said it: its page has the whole text. */
  runId: string | null;
  /** The text begins with its time: it stays as it is, and no date stands beside it. */
  hasTime: boolean;
}

export function briefPlan({ days, time }: PersonalSettings['brief']): Plan {
  const all = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'] as const;
  return { type: 'week', days: days === 'weekdays' ? all.slice(0, 5) : [...all], time, every: 1, from: '1970-01-01' };
}

/** The next time of the brief after `after`; null when it is off. */
export function nextBriefAt(brief: PersonalSettings['brief'], after: number, zone: string): number | null {
  return brief.on && isClock(brief.time) ? nextTime(briefPlan(brief), after, zone) : null;
}

/** Everything the brief can be about now, the most pressing first. */
export function collectBrief(store: PersonalStore, clock: DayClock): BriefLine[] {
  const { now, zone } = clock;
  const today = dateIn(now, zone);
  const soon = endOfDay(addDays(today, 1), zone);
  const kept = keptLines(store, now);
  // A run can have both a message and a kept line: it stands here once, and the line is used with it.
  const messages = openMessages(store, now, soon).map((message) => ({
    ...message,
    itemId: kept.find((item) => item.runId !== null && item.runId === message.runId)?.itemId ?? null,
  }));
  const lines = [
    ...messages,
    ...remindersOf(store, clock, today),
    ...plansUntil(store, clock, endOfDay(addDays(today, 2), zone)),
    ...pausedJobs(store),
    ...kept.filter((item) => !messages.some((message) => message.itemId === item.itemId)),
  ];
  const presses = (line: BriefLine): number => (line.actBy !== null && line.actBy <= soon ? line.actBy : Infinity);
  // A stable sort: without a near date the order above stays.
  return lines.sort((a, b) => compare(presses(a), presses(b))).slice(0, LINES_MAX);
}

function compare(a: number, b: number): number {
  return a === b ? 0 : a < b ? -1 : 1;
}

function line(text: string, rest: Partial<BriefLine>): BriefLine {
  return {
    text: shownLine(text, POINT_CHARS),
    actBy: null,
    jobId: null,
    source: null,
    itemId: null,
    runId: null,
    hasTime: false,
    ...rest,
  };
}

function openMessages(store: PersonalStore, now: number, soon: number): BriefLine[] {
  return store
    .messages({ limit: 100, since: now - FRESH_MS, open: true })
    .filter((message) => message.kind !== 'brief')
    .filter(
      (message) =>
        message.question !== null || (message.actBy !== null && message.actBy > now && message.actBy <= soon),
    )
    .map((message) =>
      line(`${message.title}: ${message.question ?? message.text}`, {
        actBy: message.actBy !== null && message.actBy > now ? message.actBy : null,
        jobId: message.jobId,
        source: message.sources[0] ?? null,
        runId: message.runId,
      }),
    );
}

/** What still comes on this day. */
function remindersOf(store: PersonalStore, { now, zone }: DayClock, day: string): BriefLine[] {
  const until = endOfDay(day, zone);
  return store
    .jobs({ kinds: ['reminder'], states: ['on'] })
    .filter(({ plan }) => plan.type !== 'every' || plan.minutes >= DAY_MINUTES)
    .filter((job) => job.nextAt !== null && job.nextAt > now && job.nextAt <= until)
    .sort((a, b) => a.nextAt! - b.nextAt!)
    .map((job) =>
      line(`${localOf(job.nextAt!, zone).time} ${job.title}`, { actBy: job.nextAt, jobId: job.id, hasTime: true }),
    );
}

function plansUntil(store: PersonalStore, clock: DayClock, until: number): BriefLine[] {
  const { now } = clock;
  return store
    .notes({ kind: 'plan' })
    .filter((note) => note.expiresAt !== null && note.expiresAt > now && note.expiresAt <= until)
    .sort((a, b) => a.expiresAt! - b.expiresAt!)
    .map((note) => line(planText(note, clock), { actBy: note.expiresAt }));
}

/** A "tomorrow" of another day comes with the day it was said, so it stays true. */
function planText({ text, updatedAt }: PersonalNote, { now, zone }: DayClock): string {
  const [said, today] = [dateIn(updatedAt, zone), dateIn(now, zone)];
  if (said === today || !hasRelativeDay(text)) return text;
  return `Said on ${shortDay(said, partsOf(today).year)}: ${text}`;
}

function pausedJobs(store: PersonalStore): BriefLine[] {
  return store
    .jobs({ states: ['paused'] })
    .filter((job) => job.problem !== null)
    .map((job) => line(`${job.title} is paused. ${job.problem}`, { jobId: job.id }));
}

function keptLines(store: PersonalStore, now: number): BriefLine[] {
  const fresh = store.briefItems().filter((item) => item.at > now - FRESH_MS);
  return fresh.map((item) => {
    const title = item.jobId === null ? null : (store.job(item.jobId)?.title ?? null);
    return line(title === null ? item.text : `${title}: ${item.text}`, {
      actBy: item.actBy !== null && item.actBy > now ? item.actBy : null,
      jobId: item.jobId,
      source: item.sources[0] ?? null,
      itemId: item.id,
      runId: item.runId ?? null,
    });
  });
}

/**
 * The brief is off: what was kept for it, as one message. Null when nothing was kept, or only what is too old to tell.
 */
export function keptMessage(
  store: PersonalStore,
  now: number,
): Pick<NewMessage, 'text' | 'report' | 'points' | 'sources'> | null {
  const lines = keptLines(store, now).slice(-LINES_MAX);
  if (lines.length === 0) return null;
  return { ...briefMessage(lines, null), text: 'The brief is off. This was kept for it.' };
}

/** The numbered lines, for the run that picks. */
export function briefData(lines: readonly BriefLine[], zone: string): string {
  const rows = lines.map((item, i) => {
    const by = item.actBy === null ? '' : ` (${momentLabel(item.actBy, zone)})`;
    return `${i + 1}. ${item.text}${by}`;
  });
  return ['Items:', ...rows].join('\n');
}

/**
 * The brief as a message. Without `picked` the app takes the first three. Dates, jobs and sources come from the
 * records, never from the model, and so do the words of a line that has its time in them.
 */
export function briefMessage(
  lines: readonly BriefLine[],
  picked: BriefOutput['points'] | null,
): Pick<NewMessage, 'text' | 'report' | 'points' | 'sources'> {
  const chosen = (picked ?? lines.slice(0, BRIEF_POINTS).map((item, i) => ({ item: i + 1, text: item.text })))
    .filter((point) => lines[point.item - 1] !== undefined)
    .slice(0, BRIEF_POINTS);
  const points: MessagePoint[] = chosen.map(({ item, text }) => {
    const { text: own, hasTime, actBy, jobId, source, runId } = lines[item - 1]!;
    return { text: hasTime ? own : text, actBy: hasTime ? null : actBy, jobId, source, runId };
  });
  const rest = lines.filter((_line, i) => !chosen.some((point) => point.item === i + 1));
  return {
    text:
      points.length === 0
        ? NOTHING_TODAY
        : points.length === 1
          ? 'One thing for today.'
          : `${points.length} things for today.`,
    report: rest.length === 0 ? null : ['Also:', ...rest.map((item) => `- ${item.text}`)].join('\n'),
    points,
    sources: points.flatMap((point) => (point.source === null ? [] : [point.source])),
  };
}
