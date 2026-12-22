/** What the job tools share, and the two that work at once: `reminder_set` and `task_start`. */

import { isDeepStrictEqual } from 'node:util';

import type { PersonalArgs, PersonalToolName } from '../chat/personal/args.js';
import { capChars } from '../chat/web/normalize.js';
import { privateForWeb } from './evidence.js';
import { nextTime, planLabel, planProblem } from './plan.js';
import type { JobRow, NewJob, PersonalStore } from './ports.js';
import { addressesOf, knownAddresses } from './tool-addresses.js';
import { answer, numberArg, refuse, refuseCall, textArg, typedNow, type ToolContext } from './tool-context.js';
import { changedPlan, isRefusal, readOnce, readRepeated, repeats, type Planned, type PlanWords } from './tool-plan.js';
import { quoted } from './tool-text.js';
import { PERSONAL_LIMITS, type JobInput, type JobKind, type JobReads, type PersonalRun, type Plan } from './types.js';
import { localOf, momentLabel } from './zone-time.js';

/** Jobs that count against the limit. */
export const LIVE_STATES = ['on', 'paused', 'draft'] as const;

const NO_JOB = 'No job has that id. Call jobs_list and use an id from its result.';
const TOO_MANY = 'There are as many jobs as there can be. Tell the user to stop some on the Routines page.';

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
  if (job.kind === kind) return job;
  const how =
    job.kind === 'task'
      ? 'A task cannot be changed. Stop it with job_set and start a new one.'
      : `Change it with ${CHANGES_WITH[job.kind]}.`;
  return refuse('other-kind', `${job.id} is a ${job.kind}. ${how}`);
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

/** The refusal when no more jobs fit. */
export function limitProblem(ctx: ToolContext, kind: JobKind): string | null {
  const jobs = ctx.store.jobs({ states: LIVE_STATES });
  if (jobs.length >= PERSONAL_LIMITS.jobs) return refuse('too-many', TOO_MANY);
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

/** Without a search provider a run cannot read the web. */
export function webProblem(ctx: ToolContext, reads: JobReads): string | null {
  if (reads !== 'web' || ctx.deps.webOn()) return null;
  return refuse(
    'no-web',
    'Web search is off, so a run cannot read the web. Tell the user to choose a provider on the Web Search page.',
  );
}

/** Why a run that reads the web may not have this text without the user's yes; null when it may. */
export function privateText(ctx: ToolContext, text: string): string | null {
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
  const { plan } = planned as Planned;
  const twin = ctx.store
    .jobs({ kinds: ['reminder'], states: ['on'] })
    .find((job) => sameWords(job.title, title) && isSamePlan(job.plan, plan));
  if (twin !== undefined) return reminderAnswer(ctx, twin, twin.nextAt ?? nextAt, 'It was set already.');
  const full = limitProblem(ctx, 'reminder');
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
  return reminderAnswer(ctx, newJob(ctx, input, { state: 'on', nextAt }), nextAt, null);
}

function changeReminder(ctx: ToolContext, id: string, title: string | undefined, words: PlanWords): string {
  const job = jobToChange(ctx, id, 'reminder');
  if (typeof job === 'string') return job;
  const isOver = job.state === 'ended';
  if (!hasPlanWords(words)) {
    if (isOver) return refuse('past', 'That reminder is over. Give a new day or time with its id.');
    if (title === undefined) return refuse('nothing-new', 'Give what changes: "title", "day", "time" or "repeat".');
    const next = job.nextAt ?? nextTime(job.plan, ctx.clock.now, ctx.clock.zone);
    if (next === null) return refuse('past', 'Its time has passed. Give a new day or time with its id.');
    return reminderAnswer(ctx, ctx.store.patchJob(job.id, { title }), next, pausedLine(job));
  }
  const planned = changedPlan(job.plan, words, ctx.clock);
  const nextAt = checked(ctx, planned);
  if (typeof nextAt === 'string') return nextAt;
  const again = isOver ? ({ state: 'on', pausedUntil: null, problem: null, fails: 0 } as const) : {};
  const patch = { plan: (planned as Planned).plan, nextAt, ...(title === undefined ? {} : { title }), ...again };
  return reminderAnswer(ctx, ctx.store.patchJob(job.id, patch), nextAt, isOver ? null : pausedLine(job));
}

/** The first time of a reminder's plan, or the refusal as text. */
function checked(ctx: ToolContext, planned: Planned | { code: string; sentence: string }): number | string {
  if (isRefusal(planned)) return refuse(planned.code, planned.sentence);
  const { now, zone } = ctx.clock;
  const problem = planProblem({ kind: 'reminder', plan: planned.plan }, now, zone);
  if (problem !== null || planned.nextAt === null) return refuse('plan', problem ?? 'This plan has no next time.');
  return planned.nextAt;
}

function pausedLine(job: JobRow): string | null {
  return job.state === 'paused' ? 'It is paused and does not come before job_set turns it on.' : null;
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
  const task = textArg(args, 'task')!;
  const reads = textArg(args, 'reads') as JobReads;
  const noWeb = webProblem(ctx, reads);
  if (noWeb !== null) return noWeb;
  const at = startTime(ctx, args);
  if (typeof at === 'string') return at;
  const twin = ctx.store
    .jobs({ kinds: ['task'], states: ['on', 'draft'] })
    .find((job) => job.sessionId === ctx.sessionId && job.reads === reads && job.title === title && job.task === task);
  if (twin !== undefined) {
    const first = twin.state === 'draft' ? null : twin.nextAt;
    return taskAnswer(ctx, twin, first, 'You called this already. It is one task, not two.');
  }
  const full = limitProblem(ctx, 'task');
  if (full !== null) return full;
  const { open, hasOther } = addressesOf(task, knownAddresses(ctx));
  const closed = hasOther && reads === 'web' ? CLOSED_ADDRESS : null;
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
  const why = reads === 'web' ? privateText(ctx, `${title}\n${task}`) : null;
  if (why !== null) {
    const draft = newJob(ctx, input, { state: 'draft', nextAt: null, addresses: open });
    return taskAnswer(ctx, draft, null, `It has not started: the text has ${why}, and this run reads the web.`);
  }
  const job = newJob(ctx, input, { state: 'on', nextAt: at, addresses: open });
  if (at === null) startNow(ctx, job.id);
  return taskAnswer(ctx, job, at, closed);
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
  const { day, time } = planWordsOf(args);
  const isNow = (word: string | undefined): boolean => word === undefined || NOW_WORDS.includes(word.toLowerCase());
  if (isNow(day) && isNow(time)) return null;
  const planned = readOnce(
    { day: day?.toLowerCase() === 'now' ? undefined : day, time: isNow(time) ? undefined : time },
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
