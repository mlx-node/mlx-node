/**
 * What the job tools share, and the two that work at once: `reminder_set` and `task_start`. Where the user did not
 * plainly ask for it, in a chat with text of somebody else, both make a card, and nothing is set before the press.
 */

import { isDeepStrictEqual } from 'node:util';

import type { PersonalArgs, PersonalToolName } from '../chat/personal/args.js';
import { capChars } from '../chat/web/normalize.js';
import { privateForWeb, withoutUserName } from './evidence.js';
import { firstTime, isEveryDays, nextTime, planLabel, planProblem } from './plan.js';
import type { JobRow, NewJob, PersonalStore } from './ports.js';
import { isAllTyped } from './sealed-web.js';
import { addressesOf, knownAddresses } from './tool-addresses.js';
import {
  answer,
  mayNotShow,
  numberArg,
  refuse,
  refuseCall,
  textArg,
  typedNow,
  type ToolContext,
} from './tool-context.js';
import { changedPlan, isRefusal, readOnce, readRepeated, repeats, type Planned, type PlanWords } from './tool-plan.js';
import { quoted } from './tool-text.js';
import { wantsChange, wantsReminder, wantsTask } from './tool-wish.js';
import {
  isAccountSource,
  PERSONAL_LIMITS,
  type JobInput,
  type JobKind,
  type JobReads,
  type PersonalRun,
  type Plan,
} from './types.js';
import { dateIn, localOf, momentLabel } from './zone-time.js';

/** Jobs that count against the limit. */
export const LIVE_STATES = ['on', 'paused', 'draft'] as const;

const NO_JOB = 'No job has that id. Call jobs_list and use an id from its result.';
const TOO_MANY = 'There are as many jobs as there can be. Tell the user to stop some on the Routines page.';
const TOO_MANY_CARDS = `Nothing was made: ${PERSONAL_LIMITS.drafts} cards wait for the user already, and that is the most. Tell the user to answer them first. All of them are on the Routines page.`;

// ---- Finding a job -----------------------------------------------------------------------------------------------

/** The id as a model writes it back: `j_12`, `J_12`, `"j_12"`, `12`. */
export function jobOf(store: PersonalStore, id: string): JobRow | null {
  const plain = id.replace(/^[\s"'[(#]+|[\s"'\]).,]+$/g, '');
  return store.job(plain) ?? store.job(plain.toLowerCase()) ?? store.job(`j_${plain}`);
}

export function sameWords(a: string, b: string): boolean {
  const flat = (text: string): string => text.trim().toLowerCase().replace(/\s+/g, ' ');
  return flat(a) === flat(b);
}

const CHANGES_WITH: Readonly<Record<Exclude<JobKind, 'task'>, PersonalToolName>> = {
  reminder: 'reminder_set',
  routine: 'routine_draft',
  monitor: 'monitor_draft',
};

/** The job a call wants to change, or the refusal as text. */
export function jobToChange(ctx: ToolContext, id: string, kind: JobKind): JobRow | string {
  const job = jobOf(ctx.store, id);
  if (job === null) return refuse('not-found', NO_JOB);
  // The answer has its title.
  const kept = mayNotShow(ctx, { jobs: [job.id] });
  if (kept !== null) return kept;
  if (job.kind === kind) return job;
  const how =
    job.kind === 'task'
      ? 'A task cannot be changed. Stop it with job_set and start a new one.'
      : `Change it with ${CHANGES_WITH[job.kind]}.`;
  return refuse('other-kind', `${job.id} is a ${job.kind}. ${how}`);
}

export function inputOf(job: JobInput): JobInput {
  const { kind, title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight } = job;
  return { kind, title, task, tellWhen, stopWhen, reads, delivery, plan, target, atNight };
}

/** A change that waits for the user. */
export function proposalOf({ clock, hasRead }: ToolContext, input: JobInput): JobRow['proposal'] {
  return { input, at: clock.now, ...(hasRead ? { fromPage: true } : {}) };
}

/** The job as the user sees it on the card: with a change that still waits. */
export function baseOf(job: JobRow): JobInput {
  return job.proposal?.input ?? inputOf(job);
}

// ---- New jobs ----------------------------------------------------------------------------------------------------

/** The host's part of a job the agent makes. */
export function newJob(
  ctx: ToolContext,
  input: JobInput,
  more: Pick<NewJob, 'state' | 'nextAt' | 'addresses'>,
): JobRow {
  const quote = capChars(typedNow(ctx).trim(), PERSONAL_LIMITS.quote);
  return ctx.store.addJob({
    ...input,
    ...more,
    by: 'agent',
    quote: quote === '' ? null : quote,
    sessionId: ctx.sessionId,
  });
}

/** The first time that a card keeps: only a plan of whole days needs it, for its day and its hour. */
export function cardTime(plan: Plan, nextAt: number | null): number | null {
  return isEveryDays(plan) ? nextAt : null;
}

/** The refusal when no more jobs fit. `isCard`: it would wait for the user as a draft. */
export function limitProblem(ctx: ToolContext, kind: JobKind, isCard: boolean): string | null {
  const jobs = ctx.store.jobs({ states: LIVE_STATES });
  if (jobs.length >= PERSONAL_LIMITS.jobs) return refuse('too-many', TOO_MANY);
  if (isCard && jobs.filter((job) => job.state === 'draft').length >= PERSONAL_LIMITS.drafts) {
    return refuse('too-many', TOO_MANY_CARDS);
  }
  if (kind === 'monitor' && jobs.filter((job) => job.kind === 'monitor').length >= PERSONAL_LIMITS.monitors) {
    return refuse('too-many', `There can be ${PERSONAL_LIMITS.monitors} monitors. Tell the user to stop one first.`);
  }
  return null;
}

export function planWordsOf(args: PersonalArgs): PlanWords {
  return {
    day: textArg(args, 'day'),
    time: textArg(args, 'time'),
    inMinutes: numberArg(args, 'in_minutes'),
    repeat: textArg(args, 'repeat'),
  };
}

export function hasPlanWords(words: PlanWords): boolean {
  return Object.values(words).some((value) => value !== undefined);
}

/** All of them as one text; '' without any. */
export function timeWords(words: PlanWords): string {
  return Object.values(words)
    .filter((value) => value !== undefined)
    .join(' ');
}

/** `"Bins", every Monday at 07:00, next Monday 2026-12-28 07:00`. */
export function whenLine(ctx: ToolContext, title: string, plan: Plan, nextAt: number | null): string {
  const { now, zone } = ctx.clock;
  const next = plan.type === 'once' || nextAt === null ? '' : `, next ${momentLabel(nextAt, zone)}`;
  return `${quoted(title, PERSONAL_LIMITS.title)}, ${lowerFirst(planLabel(plan, now, zone))}${next}.`;
}

/** `Every Monday` inside a line; a day name keeps its capital letter. */
function lowerFirst(words: string): string {
  return /^(?:Every|Weekdays|Weekends|On|Monthly)\b/.test(words) ? words[0]!.toLowerCase() + words.slice(1) : words;
}

export function localText(ctx: ToolContext, at: number): string {
  const { date, time } = localOf(at, ctx.clock.zone);
  return `${date}T${time}`;
}

/** Without a search provider a run cannot read the web, and no run reads an account that is off for Personal. */
export function readsProblem(ctx: ToolContext, reads: JobReads): string | null {
  if (isAccountSource(reads)) {
    const why = ctx.deps.sourceProblem?.(reads) ?? null;
    return why === null ? null : refuse('source-off', why);
  }
  if (reads !== 'web' || ctx.deps.webOn()) return null;
  return refuse(
    'no-web',
    'Web search is off, so a run cannot read the web. Tell the user to choose a provider on the Web Search page.',
  );
}

/** Why a run that reads the web may not have this text without the user's yes; null when it may. */
export function privateText(ctx: ToolContext, text: string): string | null {
  if (ctx.isSealed && !isUsersOwn(ctx, text)) {
    return "words that the user did not type here, and this chat has text of the user's accounts";
  }
  const known = knownAddresses(ctx);
  const why = privateForWeb({ text: addressesOf(text, known).rest, typed: ctx.typed, notes: ctx.store.notes() });
  if (why === null) return null;
  const what = {
    number: 'a long number that the user did not type here',
    email: 'an email address that the user did not type here',
    note: 'words of a note about the user',
  };
  return what[why];
}

/** Only an address that the user typed counts here: which link of a page the agent picks can say something too. */
function isUsersOwn(ctx: ToolContext, text: string): boolean {
  const { rest } = addressesOf(text, knownAddresses({ typed: ctx.typed, addresses: [] }));
  return isAllTyped(rest, ctx.typed, dateIn(ctx.clock.now, ctx.clock.zone));
}

export const CLOSED_ADDRESS =
  'The text has an address that the user did not type and no search listed here. The run cannot open it.';

// ---- reminder_set ------------------------------------------------------------------------------------------------

export function reminderSet(ctx: ToolContext, args: PersonalArgs): string {
  const id = textArg(args, 'id');
  const title = textArg(args, 'title');
  const words = planWordsOf(args);
  if (id !== undefined) return changeReminder(ctx, id, title, words);
  if (title === undefined) return refuseCall('reminder_set', '"title" is missing.');
  if (!hasPlanWords(words)) return refuseCall('reminder_set', 'It needs a day, a time or "in_minutes".');
  const planned = repeats(words) ? readRepeated(words, ctx.clock) : readOnce(words, ctx.clock);
  const nextAt = checked(ctx, planned);
  if (typeof nextAt === 'string') return nextAt;
  return newReminder(ctx, title, (planned as Planned).plan, nextAt);
}

function newReminder(ctx: ToolContext, title: string, plan: Plan, nextAt: number): string {
  const isPlain = wantsReminder(ctx, title);
  const twin = ctx.store
    .jobs({ kinds: ['reminder'], states: ['on', 'draft'] })
    .find((job) => sameWords(job.title, title) && isSamePlan(job.plan, plan));
  if (twin?.state === 'on') return reminderAnswer(ctx, twin, twin.nextAt ?? nextAt, 'It was set already.');
  if (twin !== undefined && isPlain) return setNow(ctx, twin, { title, plan }, nextAt);
  const first = cardTime(plan, nextAt);
  if (twin !== undefined) return reminderCard(ctx, ctx.store.patchJob(twin.id, { nextAt: first }));
  const full = limitProblem(ctx, 'reminder', !isPlain);
  if (full !== null) return full;
  const input: JobInput = {
    kind: 'reminder',
    title,
    task: '',
    tellWhen: '',
    stopWhen: '',
    reads: 'nothing',
    delivery: 'message',
    plan,
    target: null,
    atNight: true,
  };
  if (!isPlain) return reminderCard(ctx, newJob(ctx, input, { state: 'draft', nextAt: first }));
  return reminderAnswer(ctx, newJob(ctx, input, { state: 'on', nextAt }), nextAt, null);
}

function changeReminder(ctx: ToolContext, id: string, title: string | undefined, words: PlanWords): string {
  const job = jobToChange(ctx, id, 'reminder');
  if (typeof job === 'string') return job;
  const isOver = job.state === 'ended';
  // What the user never turned on is as good as new.
  const isNew = job.state === 'draft' || job.neverOn;
  const name = title ?? job.title;
  const isPlain = isNew ? wantsReminder(ctx, name) : wantsChange(ctx, job.title, name, timeWords(words));
  const base = isPlain ? job : baseOf(job);
  let plan = base.plan;
  let nextAt: number;
  if (hasPlanWords(words)) {
    const planned = changedPlan(base.plan, words, ctx.clock, job.nextAt);
    const at = checked(ctx, planned);
    if (typeof at === 'string') return at;
    nextAt = at;
    plan = (planned as Planned).plan;
  } else {
    if (isOver) return refuse('past', 'That reminder is over. Give a new day or time with its id.');
    if (title === undefined) return refuse('nothing-new', 'Give what changes: "title", "day", "time" or "repeat".');
    const next = job.nextAt ?? nextTime(plan, ctx.clock.now, ctx.clock.zone);
    if (next === null) return refuse('past', 'Its time has passed. Give a new day or time with its id.');
    nextAt = next;
  }
  const input = { ...inputOf(base), title: title ?? base.title, plan };
  if (isPlain) return setNow(ctx, job, input, nextAt);
  if (isOver) return newReminder(ctx, input.title, plan, nextAt);
  if (job.state === 'draft') {
    return reminderCard(ctx, ctx.store.patchJob(job.id, { ...input, nextAt: cardTime(plan, nextAt) }));
  }
  if (isDeepStrictEqual(input, inputOf(job))) {
    if (job.proposal === null && plan.type === 'every' && nextAt !== job.nextAt) return noCard(job);
    return reminderAnswer(ctx, ctx.store.patchJob(job.id, { proposal: null }), nextAt, 'It is so already.');
  }
  if (losesTime(ctx, job, plan, nextAt, words)) return noCard(job);
  return changeCard(ctx, ctx.store.patchJob(job.id, { proposal: proposalOf(ctx, input) }), input);
}

/**
 * A change that waits does not keep its first time, so a plan of whole days goes on from the old one. True when that is
 * another hour than the call means, or another day than it names.
 */
export function losesTime({ clock }: ToolContext, job: JobRow, plan: Plan, nextAt: number, words: PlanWords): boolean {
  const first = isEveryDays(plan) ? firstTime({ ...job, plan }, clock.now, clock.zone) : nextAt;
  if (first === nextAt) return false;
  const hour = (at: number): string => localOf(at, clock.zone).time;
  return first === null || words.day !== undefined || hour(first) !== hour(nextAt);
}

/** A change that waits has no place for the next time, and in a plan of minutes nothing else would change. */
export function noCard({ kind }: JobRow): string {
  return refuse(
    'not-asked',
    `Nothing was changed, and a card cannot say this change. Tell the user to stop this ${kind} on the Routines page and to ask for a new one.`,
  );
}

/** The user's plain word counts at once: it turns a card on, and it takes the place of a change that waits. */
function setNow(
  ctx: ToolContext,
  job: JobRow,
  { title, plan }: Pick<JobInput, 'title' | 'plan'>,
  nextAt: number,
): string {
  const isOff = job.state === 'draft' || job.state === 'ended';
  const now = ctx.store.patchJob(job.id, {
    title,
    plan,
    proposal: null,
    ...(isOff || plan.type === 'every' || !isDeepStrictEqual(plan, job.plan) ? { nextAt } : {}),
    ...(isOff ? { state: 'on', pausedUntil: null, problem: null, fails: 0 } : {}),
  });
  return reminderAnswer(ctx, now, nextAt, job.state === 'paused' ? IS_PAUSED : null);
}

/** The first time of a reminder's plan, or the refusal as text. */
function checked(ctx: ToolContext, planned: Planned | { code: string; sentence: string }): number | string {
  if (isRefusal(planned)) return refuse(planned.code, planned.sentence);
  const { now, zone } = ctx.clock;
  const problem = planProblem({ kind: 'reminder', plan: planned.plan }, now, zone);
  if (problem !== null || planned.nextAt === null) return refuse('plan', problem ?? 'This plan has no next time.');
  return planned.nextAt;
}

const IS_PAUSED = 'It is paused and does not come before job_set turns it on.';

/** For the model, beside a card for something that a page may have asked for. */
const NOT_PLAIN = 'This chat has text of a page, a file or somebody else, so the user decides about it.';

/** A reminder that is a draft: the clock leaves it alone. */
export function reminderCard(ctx: ToolContext, job: JobRow | null): string {
  if (job === null) return refuse('not-found', NO_JOB);
  return answer(
    { kind: 'draft', job: 'reminder', id: job.id },
    whenLine(ctx, job.title, job.plan, job.nextAt),
    `Nothing is set yet. ${NOT_PLAIN}`,
    'The app shows a card for it under your answer, and it comes only after the user pressed Turn on there. Say that in one sentence. Do not say that it is set. To change the card, call reminder_set with its id.',
  );
}

function changeCard(ctx: ToolContext, job: JobRow | null, input: JobInput): string {
  if (job === null) return refuse('not-found', NO_JOB);
  return answer(
    { kind: 'draft', job: 'reminder', id: job.id },
    `The change: ${whenLine(ctx, input.title, input.plan, null)}`,
    `Nothing has changed yet. ${NOT_PLAIN}`,
    'The app shows a card for it under your answer. The reminder stays as it is until the user accepts the change there. Say that in one sentence. Do not say that it is changed.',
  );
}

function reminderAnswer(ctx: ToolContext, job: JobRow | null, nextAt: number, line: string | null): string {
  if (job === null) return refuse('not-found', NO_JOB);
  return answer(
    { kind: 'reminder', id: job.id, at: localText(ctx, nextAt) },
    whenLine(ctx, job.title, job.plan, nextAt),
    line,
    'Tell the user the weekday, the date and the time.',
  );
}

/** A call that comes twice has moments a few seconds apart when it said "in 20 minutes". */
const TWIN_MS = 120_000;

function isSamePlan(a: Plan, b: Plan): boolean {
  return a.type === 'once' && b.type === 'once' ? Math.abs(a.at - b.at) < TWIN_MS : isDeepStrictEqual(a, b);
}

// ---- task_start --------------------------------------------------------------------------------------------------

const NOW_WORDS = ['now', 'today', 'immediately'];

export function taskStart(ctx: ToolContext, args: PersonalArgs): string {
  const title = textArg(args, 'title')!;
  const reads = textArg(args, 'reads') as JobReads;
  const task = taskFor(ctx, reads, textArg(args, 'task')!);
  const unread = readsProblem(ctx, reads);
  if (unread !== null) return unread;
  const at = startTime(ctx, args);
  if (typeof at === 'string') return at;
  const twin = ctx.store
    .jobs({ kinds: ['task'], states: ['on', 'draft'] })
    .find((job) => job.sessionId === ctx.sessionId && job.reads === reads && job.title === title && job.task === task);
  const why = notAtOnce(ctx, title, task, reads);
  if (twin !== undefined && (twin.state === 'on' || why !== null)) {
    const first = twin.state === 'draft' ? null : twin.nextAt;
    return taskAnswer(ctx, twin, first, 'You called this already. It is one task, not two.');
  }
  const full = twin === undefined ? limitProblem(ctx, 'task', why !== null) : null;
  if (full !== null) return full;
  const { open, hasOther } = addressesOf(task, knownAddresses(ctx));
  const input: JobInput = {
    kind: 'task',
    title,
    task,
    tellWhen: '',
    stopWhen: '',
    reads,
    delivery: 'message',
    plan: { type: 'once', at: at ?? ctx.clock.now },
    target: null,
    atNight: false,
  };
  if (why !== null) {
    const draft = newJob(ctx, input, { state: 'draft', nextAt: null, addresses: open });
    return taskAnswer(ctx, draft, null, `It has not started. ${why}`);
  }
  const more = { state: 'on', nextAt: at, addresses: open } as const;
  const card = twin === undefined ? null : ctx.store.patchJob(twin.id, { ...input, ...more });
  const job = card ?? newJob(ctx, input, more);
  if (at === null) startNow(ctx, job.id);
  return taskAnswer(ctx, job, at, hasOther && reads === 'web' ? CLOSED_ADDRESS : null);
}

/** A run that reads the web gets the user's name only when the user typed it in this message: it can be what they look for. */
export function taskFor(ctx: ToolContext, reads: JobReads, task: string): string {
  const { userName } = ctx.settings;
  const typed = typedNow(ctx);
  const isTheirs = withoutUserName(typed, userName) !== typed;
  return reads !== 'web' || isTheirs ? task : withoutUserName(task, userName);
}

/** Why the user has to press first; null when the task may start. */
function notAtOnce(ctx: ToolContext, title: string, task: string, reads: JobReads): string | null {
  const what = reads === 'web' ? privateText(ctx, `${title}\n${task}`) : null;
  if (what !== null) return `The text has ${what}, and this run reads the web.`;
  return wantsTask(ctx, title, task) ? null : NOT_PLAIN;
}

/** Without a run the clock starts the task: it is saved, and the user is told that it starts. */
function startNow(ctx: ToolContext, jobId: string): void {
  let run: PersonalRun | null = null;
  try {
    run = ctx.deps.startRun(jobId);
  } catch {
    // The clock has it.
  }
  if (run === null) ctx.store.patchJob(jobId, { nextAt: ctx.clock.now });
}

/** The time of a later task; null for now; a refusal as text. */
function startTime(ctx: ToolContext, args: PersonalArgs): number | null | string {
  const { day, time, inMinutes } = planWordsOf(args);
  const isNow = (word: string | undefined): boolean => word === undefined || NOW_WORDS.includes(word.toLowerCase());
  if (inMinutes === undefined && isNow(day) && isNow(time)) return null;
  const planned = readOnce(
    { day: day?.toLowerCase() === 'now' ? undefined : day, time: isNow(time) ? undefined : time, inMinutes },
    ctx.clock,
  );
  return isRefusal(planned) ? refuse(planned.code, planned.sentence) : planned.nextAt;
}

function taskAnswer(ctx: ToolContext, job: JobRow, at: number | null, line: string | null): string {
  const title = quoted(job.title, PERSONAL_LIMITS.title);
  if (job.state === 'draft') {
    return answer(
      { kind: 'draft', job: 'task', id: job.id },
      line,
      `The app shows a card for ${title} under your answer. Say that the user starts it there.`,
    );
  }
  const starts = at === null ? `${title} starts after this answer.` : whenLine(ctx, job.title, job.plan, at);
  return answer(
    { kind: 'task', id: job.id, at: at === null ? null : localText(ctx, at) },
    starts,
    line,
    'The user gets a message with the result. Do not do the work here as well, and do not guess the result.',
  );
}
