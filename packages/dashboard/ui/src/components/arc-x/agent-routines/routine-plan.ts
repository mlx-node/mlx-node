// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import {
  AT_ONCE,
  type RoutineDay,
  type RoutineDraft,
  type RoutineKind,
  type RoutinePlan,
  type RoutineReads,
  type RoutineSources,
  type RoutineTarget,
} from './routine-types';
import { dayStart } from './routine-words';

const ACCOUNTS = ['mail', 'messages', 'github'] as const;

export const DAYS: readonly RoutineDay[] = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'];
const WORKDAYS: readonly RoutineDay[] = DAYS.slice(0, 5);
/** `Date.getDay()` order. */
const BY_DATE: readonly RoutineDay[] = ['sun', ...DAYS.slice(0, 6)];

const HOUR = 3_600_000;
const MORNING = '08:00';

/** Characters of each text. */
export const DRAFT_LIMITS = { title: 80, task: 4_000, condition: 400 } as const;

/** The first part of the sentence: how a plan repeats. */
export type Often = 'now' | 'once' | 'day' | 'weekday' | 'days' | 'weeks' | 'month' | 'year' | 'every';

const OFTEN: Record<RoutineKind, readonly Often[]> = {
  routine: ['day', 'weekday', 'days', 'weeks', 'month', 'every'],
  monitor: ['every', 'day', 'weekday', 'days'],
  reminder: ['once', 'day', 'weekday', 'days', 'weeks', 'month', 'year', 'every'],
  task: ['now', 'once'],
};

/** What a kind can choose, in the order of the list, and always what the plan is now. */
export function oftenChoices(kind: RoutineKind, plan: RoutinePlan): Often[] {
  const now = oftenOf(plan);
  return OFTEN[kind].includes(now) ? [...OFTEN[kind]] : [...OFTEN[kind], now];
}

export function oftenOf(plan: RoutinePlan): Often {
  if (plan.type === 'once') return plan.at === AT_ONCE ? 'now' : 'once';
  if (plan.type !== 'week') return plan.type;
  if (plan.every === 2) return 'weeks';
  if (plan.days.length === DAYS.length) return 'day';
  return plan.days.length === WORKDAYS.length && WORKDAYS.every((day) => plan.days.includes(day)) ? 'weekday' : 'days';
}

/** Any pick of days also is a pick of days: choosing Monday to Friday one by one does not change the sentence. */
export function fitsOften(often: Often, plan: RoutinePlan): boolean {
  return often === oftenOf(plan) || (often === 'days' && plan.type === 'week' && plan.every === 1);
}

const two = (value: number): string => String(value).padStart(2, '0');

/** `HH:MM` of a local time. */
export function timeOf(at: number): string {
  const date = new Date(at);
  return `${two(date.getHours())}:${two(date.getMinutes())}`;
}

/** The local time `HH:MM` on the day that holds `day`. */
export function atOf(day: number, time: string): number {
  const date = new Date(day);
  const [hours, minutes] = time.split(':').map(Number);
  return new Date(date.getFullYear(), date.getMonth(), date.getDate(), hours, minutes).getTime();
}

/** `YYYY-MM-DD` of the local day, the value of a date field. */
export function dateValue(at: number): string {
  const date = new Date(at);
  return `${date.getFullYear()}-${two(date.getMonth() + 1)}-${two(date.getDate())}`;
}

/** The local midnight of a date field's value; null while it is not a whole date. */
export function dayOfValue(value: string): number | null {
  const [year, month, day] = value.split('-').map(Number);
  if (year === undefined || month === undefined || day === undefined || year < 1000) return null;
  const at = new Date(year, month - 1, day).getTime();
  return Number.isFinite(at) ? at : null;
}

/** Local midnight of the Monday of the week that holds `ms`. */
function weekStart(ms: number): number {
  return dayStart(ms, -DAYS.indexOf(BY_DATE[new Date(ms).getDay()]!));
}

/** Of a plan for each second week: true when the week that holds `now` is one of them. */
export function isThisWeek(from: string, now: number): boolean {
  const start = dayOfValue(from);
  if (start === null) return true;
  // Rounded, because a week with a clock change is an hour longer or shorter.
  return Math.round((weekStart(now) - weekStart(start)) / (7 * 24 * HOUR)) % 2 === 0;
}

/** The next whole hour that is at least an hour away. */
function soon(now: number): number {
  return Math.ceil((now + HOUR) / HOUR) * HOUR;
}

/** The days of a pick, in week order. A pick is never empty: taking the last day off keeps it. */
export function pickDays(before: readonly RoutineDay[], picked: readonly string[]): RoutineDay[] {
  const next = DAYS.filter((day) => picked.includes(day));
  return next.length === 0 ? DAYS.filter((day) => before.includes(day)) : next;
}

function week(days: readonly RoutineDay[], time: string, now: number, every: 1 | 2 = 1): RoutinePlan {
  return { type: 'week', days: [...days], time, every, from: dateValue(now) };
}

/** `plan` as the new way to repeat, with the time and the day it already had. */
export function planFor(often: Often, plan: RoutinePlan, now: number): RoutinePlan {
  if (often === oftenOf(plan)) return plan;
  const at = plan.type === 'once' && plan.at !== AT_ONCE ? plan.at : null;
  const time = plan.type === 'every' || plan.type === 'once' ? (at === null ? MORNING : timeOf(at)) : plan.time;
  const date = new Date(at ?? now);
  switch (often) {
    case 'now':
      return { type: 'once', at: AT_ONCE };
    case 'once': {
      if (plan.type === 'every' || plan.type === 'once') return { type: 'once', at: soon(now) };
      const today = atOf(now, time);
      return { type: 'once', at: today > now ? today : atOf(dayStart(now, 1), time) };
    }
    case 'every':
      return { type: 'every', minutes: 120 };
    case 'month':
      return { type: 'month', day: plan.type === 'year' ? plan.day : date.getDate(), time };
    case 'year':
      return {
        type: 'year',
        month: date.getMonth() + 1,
        day: plan.type === 'month' ? plan.day : date.getDate(),
        time,
      };
    case 'day':
      return week(DAYS, time, now);
    case 'weekday':
      return week(WORKDAYS, time, now);
    case 'days':
    case 'weeks': {
      const isPick = plan.type === 'week' && plan.days.length < WORKDAYS.length;
      return week(isPick ? plan.days : [BY_DATE[date.getDay()]!], time, now, often === 'weeks' ? 2 : 1);
    }
  }
}

const EVERY_MINUTES = [1, 5, 10, 15, 30, 60, 120, 180, 240, 360, 480, 720] as const;

/** The default and the shortest interval of a look, in minutes. */
export const LOOK_MINUTES: Record<RoutineTarget['type'], { usual: number; least: number }> = {
  page: { usual: 60, least: 15 },
  search: { usual: 360, least: 60 },
  feed: { usual: 60, least: 15 },
  folder: { usual: 5, least: 1 },
};
/** The shortest repeat of the others. */
export const LEAST_MINUTES = { routine: 60, reminder: 15, task: 60 } as const;

export function leastMinutes(draft: Pick<RoutineDraft, 'kind' | 'target'>): number {
  if (draft.kind === 'monitor') return LOOK_MINUTES[draft.target?.type ?? 'page'].least;
  return LEAST_MINUTES[draft.kind];
}

/** The intervals to choose from: no shorter one than `least`, and always the one the plan has. */
export function intervals(current: number, least: number): number[] {
  const all = EVERY_MINUTES.filter((minutes) => minutes >= least);
  return [...new Set<number>([...all, current])].sort((a, b) => a - b);
}

function emptyTarget(type: RoutineTarget['type']): RoutineTarget {
  if (type === 'page') return { type, url: '', lookFor: null };
  if (type === 'search') return { type, query: '' };
  return type === 'feed' ? { type, url: '' } : { type, path: '' };
}

/** Another thing to watch, with an interval that fits it. An address stays between a page and a feed. */
export function retarget(draft: RoutineDraft, type: RoutineTarget['type']): RoutineDraft {
  const { plan, target: before } = draft;
  if (before?.type === type) return draft;
  const target = emptyTarget(type);
  if ((target.type === 'page' || target.type === 'feed') && (before?.type === 'page' || before?.type === 'feed')) {
    target.url = before.url;
  }
  const { usual, least } = LOOK_MINUTES[type];
  const isUsual = plan.type === 'every' && (before === null || plan.minutes === LOOK_MINUTES[before.type].usual);
  const isShort = plan.type === 'every' && plan.minutes < least;
  return {
    ...draft,
    target,
    reads: type === 'folder' ? 'nothing' : draft.reads,
    plan: isUsual || isShort ? { type: 'every', minutes: usual } : plan,
  };
}

/**
 * What the form offers as the thing to read. A monitor reads what it looks at, with or without the web. An account is
 * offered while Personal can read it, and stays as a choice where the draft has it.
 */
export function readsChoices(kind: RoutineKind, chosen: RoutineReads, sources: RoutineSources): RoutineReads[] {
  if (kind === 'monitor') return ['nothing', 'web'];
  const accounts = ACCOUNTS.filter((account) => sources[account] || chosen === account);
  return ['web', 'private', ...accounts, 'nothing'];
}

/** A new, empty one of `kind`. */
export function emptyRoutineDraft(kind: RoutineKind, now: number): RoutineDraft {
  const plan: RoutinePlan =
    kind === 'routine'
      ? week(WORKDAYS, MORNING, now)
      : kind === 'monitor'
        ? { type: 'every', minutes: LOOK_MINUTES.page.usual }
        : { type: 'once', at: kind === 'task' ? AT_ONCE : soon(now) };
  return {
    kind,
    title: '',
    task: '',
    tellWhen: '',
    stopWhen: '',
    reads: kind === 'routine' || kind === 'task' ? 'web' : 'nothing',
    delivery: 'message',
    plan,
    target: kind === 'monitor' ? emptyTarget('page') : null,
    atNight: false,
  };
}

/** The plan is still the one that a new draft of its kind begins with: nobody chose it. */
function isFreshPlan({ kind, plan }: RoutineDraft, now: number): boolean {
  return JSON.stringify(plan) === JSON.stringify(emptyRoutineDraft(kind, now).plan);
}

/** `draft` as another kind: the words stay, a plan that the user chose stays when the new kind can have it. */
export function changeKind(draft: RoutineDraft, kind: RoutineKind, now: number): RoutineDraft {
  if (draft.kind === kind) return draft;
  const fresh = emptyRoutineDraft(kind, now);
  const isPlanFit =
    kind !== 'monitor' &&
    draft.kind !== 'monitor' &&
    !isFreshPlan(draft, now) &&
    OFTEN[kind].includes(oftenOf(draft.plan)) &&
    (draft.plan.type !== 'every' || draft.plan.minutes >= LEAST_MINUTES[kind]);
  const keepsRules = (it: RoutineKind): boolean => it === 'routine' || it === 'task';
  return {
    ...fresh,
    title: draft.title,
    task: draft.task,
    tellWhen: kind === 'routine' || kind === 'monitor' ? draft.tellWhen : '',
    reads: keepsRules(kind) && keepsRules(draft.kind) ? draft.reads : fresh.reads,
    delivery: hasPlace(kind) ? draft.delivery : 'message',
    plan: isPlanFit ? draft.plan : fresh.plan,
  };
}

/** A task and a reminder always come as a message. */
function hasPlace(kind: RoutineKind): boolean {
  return kind === 'routine' || kind === 'monitor';
}

export type DraftField = 'title' | 'task' | 'target';

/** The first part that is still empty; null when the draft is whole. */
export function missingField(draft: RoutineDraft): DraftField | null {
  if (draft.kind !== 'reminder' && draft.title.trim() === '') return 'title';
  const { target } = draft;
  if (target !== null) {
    const text = target.type === 'search' ? target.query : target.type === 'folder' ? target.path : target.url;
    if (text.trim() === '') return 'target';
  }
  if ((draft.kind === 'routine' || draft.kind === 'task') && draft.task.trim() === '') return 'task';
  return draft.title.trim() === '' ? 'title' : null;
}

/** The draft as it is saved: no space around a text, and nothing that its kind does not have. */
export function tidyDraft(draft: RoutineDraft): RoutineDraft {
  const trim = (target: RoutineTarget): RoutineTarget => {
    if (target.type === 'search') return { ...target, query: target.query.trim() };
    if (target.type === 'folder') return { ...target, path: target.path.trim() };
    if (target.type === 'feed') return { ...target, url: target.url.trim() };
    const lookFor = target.lookFor?.trim() ?? '';
    return { ...target, url: target.url.trim(), lookFor: lookFor === '' ? null : lookFor };
  };
  // Field by field: the page may give a whole job as the draft.
  return {
    kind: draft.kind,
    title: draft.title.trim(),
    task: draft.kind === 'reminder' ? '' : draft.task.trim(),
    tellWhen: draft.tellWhen.trim(),
    stopWhen: draft.plan.type === 'once' ? '' : draft.stopWhen.trim(),
    reads: draft.reads,
    delivery: hasPlace(draft.kind) ? draft.delivery : 'message',
    plan: draft.plan,
    target: draft.target === null ? null : trim(draft.target),
    atNight: draft.kind !== 'task' && draft.atNight,
  };
}
