/**
 * `routine_draft` and `monitor_draft`. A new job is a card and stays off until the user turns it on. A change of a job
 * that is on counts at once for its times and its title; anything else waits on the card, and the job goes on as it is.
 */

import { homedir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';

import type { PersonalArgs } from '../chat/personal/args.js';
import { fetchAllowed } from '../chat/web/url-policy.js';
import { firstTime, isEveryDays, planProblem } from './plan.js';
import type { JobPatch, JobRow } from './ports.js';
import { addressesOf, isKnownAddress, knownAddresses } from './tool-addresses.js';
import { answer, numberArg, refuse, refuseCall, textArg, type ToolContext } from './tool-context.js';
import {
  baseOf,
  cardTime,
  CLOSED_ADDRESS,
  hasPlanWords,
  inputOf,
  jobToChange,
  limitProblem,
  LIVE_STATES,
  losesTime,
  newJob,
  noCard,
  planWordsOf,
  privateText,
  proposalOf,
  readsProblem,
  sameWords,
  taskFor,
  timeWords,
  whenLine,
} from './tool-jobs.js';
import { changedPlan, isRefusal, readRepeated, repeats } from './tool-plan.js';
import { quoted } from './tool-text.js';
import { wantsChange } from './tool-wish.js';
import {
  MONITOR_DEFAULT_MINUTES,
  MONITOR_MIN_MINUTES,
  type JobDelivery,
  type JobInput,
  type JobReads,
  type MonitorTarget,
  type Plan,
} from './types.js';

type DraftKind = 'routine' | 'monitor';

/** At most this many addresses of a job are kept when its text changes. */
const ADDRESSES_MAX = 50;
const MINUTE_MS = 60_000;

const ALWAYS = /^(?:always|every ?time|each ?time|everything|all|yes)[.!]?$/i;
const NEVER = /^(?:never|no|nothing|does not end)[.!]?$/i;

/** What the two tools make of a call: the job as it should be. */
interface Wanted {
  input: JobInput;
  /** The first time of the plan the call names; undefined when it names none. */
  nextAt?: number | null;
  /** Lines for the model about what was changed in its call. */
  lines: string[];
}

const isRefused = (value: Wanted | string): value is string => typeof value === 'string';

// ---- routine_draft -----------------------------------------------------------------------------------------------

export async function routineDraft(ctx: ToolContext, args: PersonalArgs): Promise<string> {
  const id = textArg(args, 'id');
  if (id !== undefined) {
    const job = jobToChange(ctx, id, 'routine');
    if (typeof job === 'string') return job;
    const wanted = changedRoutine(ctx, args, job);
    return isRefused(wanted) ? wanted : changeJob(ctx, job, args, wanted);
  }
  const wanted = newRoutine(ctx, args);
  return isRefused(wanted) ? wanted : draftJob(ctx, 'routine', wanted);
}

function newRoutine(ctx: ToolContext, args: PersonalArgs): Wanted | string {
  for (const name of ['title', 'task', 'reads']) {
    if (args[name] === undefined) return refuseCall('routine_draft', `"${name}" is missing.`);
  }
  const words = planWordsOf(args);
  if (!repeats(words)) {
    return refuseCall('routine_draft', '"repeat" is missing. For a run that comes once, call task_start.');
  }
  const planned = readRepeated(words, ctx.clock);
  if (isRefusal(planned)) return refuse(planned.code, planned.sentence);
  const reads = textArg(args, 'reads') as JobReads;
  const input: JobInput = {
    kind: 'routine',
    title: textArg(args, 'title')!,
    task: taskFor(ctx, reads, textArg(args, 'task')!),
    tellWhen: '',
    stopWhen: '',
    reads,
    delivery: 'message',
    plan: planned.plan,
    target: null,
    atNight: false,
  };
  return { input: { ...input, ...conditions(args) }, nextAt: planned.nextAt, lines: [] };
}

function changedRoutine(ctx: ToolContext, args: PersonalArgs, job: JobRow): Wanted | string {
  const base = baseOf(job);
  const input: JobInput = { ...base, ...conditions(args) };
  input.title = textArg(args, 'title') ?? base.title;
  input.reads = (textArg(args, 'reads') as JobReads | undefined) ?? base.reads;
  const task = textArg(args, 'task');
  if (task !== undefined) input.task = taskFor(ctx, input.reads, task);
  const words = planWordsOf(args);
  if (!hasPlanWords(words)) return { input, lines: [] };
  const planned = changedPlan(base.plan, words, ctx.clock, job.nextAt);
  if (isRefusal(planned)) return refuse(planned.code, planned.sentence);
  return { input: { ...input, plan: planned.plan }, nextAt: planned.nextAt, lines: [] };
}

/** The conditions a call names. "always" and "never" are how a model says that there is none. */
function conditions(args: PersonalArgs): Partial<JobInput> {
  const tell = textArg(args, 'tell_when');
  const stop = textArg(args, 'stop_when');
  const to = textArg(args, 'to') as JobDelivery | undefined;
  return {
    ...(tell === undefined ? {} : { tellWhen: ALWAYS.test(tell) ? '' : tell }),
    ...(stop === undefined ? {} : { stopWhen: NEVER.test(stop) ? '' : stop }),
    ...(to === undefined ? {} : { delivery: to }),
  };
}

// ---- monitor_draft -----------------------------------------------------------------------------------------------

export async function monitorDraft(ctx: ToolContext, args: PersonalArgs): Promise<string> {
  const id = textArg(args, 'id');
  if (id !== undefined) {
    const job = jobToChange(ctx, id, 'monitor');
    if (typeof job === 'string') return job;
    const wanted = changedMonitor(ctx, args, job);
    return isRefused(wanted) ? wanted : changeJob(ctx, job, args, wanted);
  }
  for (const name of ['title', 'watch', 'target']) {
    if (args[name] === undefined) return refuseCall('monitor_draft', `"${name}" is missing.`);
  }
  const wanted = newMonitor(ctx, args);
  return isRefused(wanted) ? wanted : draftJob(ctx, 'monitor', wanted);
}

function newMonitor(ctx: ToolContext, args: PersonalArgs): Wanted | string {
  const target = targetOf(ctx, args, null);
  if (typeof target === 'string') return target;
  const { minutes, line } = everyOf(args, target, MONITOR_DEFAULT_MINUTES[target.type]);
  const input: JobInput = {
    kind: 'monitor',
    title: textArg(args, 'title')!,
    task: '',
    tellWhen: '',
    stopWhen: '',
    reads: readsOf(ctx, target),
    delivery: 'message',
    plan: { type: 'every', minutes },
    target,
    atNight: args.at_night === 'yes',
  };
  return { input: { ...input, ...conditions(args) }, nextAt: null, lines: line === null ? [] : [line] };
}

function changedMonitor(ctx: ToolContext, args: PersonalArgs, job: JobRow): Wanted | string {
  const base = baseOf(job);
  const old = base.target!;
  const isNewTarget = ['watch', 'target', 'look_for'].some((name) => args[name] !== undefined);
  const target = isNewTarget ? targetOf(ctx, args, old) : old;
  if (typeof target === 'string') return target;
  const beat = beatOf(args, target, base.plan);
  const input: JobInput = { ...base, ...conditions(args), target, plan: beat.plan };
  input.title = textArg(args, 'title') ?? base.title;
  if (args.at_night !== undefined) input.atNight = args.at_night === 'yes';
  if (target.type !== old.type) input.reads = readsOf(ctx, target);
  const lines = beat.line === null ? [] : [beat.line];
  if (beat.plan.type !== 'every' || isDeepStrictEqual(beat.plan, base.plan)) return { input, lines };
  return { input, nextAt: nextLook(ctx, job, beat.plan.minutes), lines };
}

/** The user may have chosen days on the form: they stay until the call names minutes. */
function beatOf(args: PersonalArgs, target: MonitorTarget, old: Plan): { plan: Plan; line: string | null } {
  if (args.every === undefined && old.type !== 'every') return { plan: old, line: null };
  const { minutes, line } = everyOf(
    args,
    target,
    old.type === 'every' ? old.minutes : MONITOR_DEFAULT_MINUTES[target.type],
  );
  return { plan: { type: 'every', minutes }, line };
}

/** The next look at the new beat. After a failed look the old time stays: the site may have asked to wait. */
function nextLook(ctx: ToolContext, job: JobRow, minutes: number): number {
  if (job.fails > 0 && job.nextAt !== null) return job.nextAt;
  return Math.max(ctx.clock.now, (job.checkedAt ?? ctx.clock.now) + minutes * MINUTE_MS);
}

/** Never both the web and the user's records; a folder needs neither. */
function readsOf(ctx: ToolContext, target: MonitorTarget): JobReads {
  return target.type !== 'folder' && ctx.deps.webOn() ? 'web' : 'nothing';
}

function everyOf(args: PersonalArgs, target: MonitorTarget, usual: number): { minutes: number; line: string | null } {
  const least = MONITOR_MIN_MINUTES[target.type];
  const minutes = numberArg(args, 'every') ?? usual;
  if (minutes >= least) return { minutes, line: null };
  return { minutes: least, line: `It looks every ${least} minutes, which is the shortest for this.` };
}

function targetOf(ctx: ToolContext, args: PersonalArgs, old: MonitorTarget | null): MonitorTarget | string {
  const type = (textArg(args, 'watch') as MonitorTarget['type'] | undefined) ?? old!.type;
  const text = textArg(args, 'target') ?? (old !== null && old.type === type ? targetText(old) : undefined);
  if (text === undefined) return refuseCall('monitor_draft', '"target" is missing.');
  switch (type) {
    case 'search':
      return ctx.deps.webOn()
        ? { type, query: text }
        : refuse('no-web', 'Web search is off, so a search cannot be watched. Watch a page or a feed instead.');
    case 'folder':
      return folderTarget(ctx, text);
    case 'page':
    case 'feed': {
      const url = watchedAddress(ctx, text, old);
      if (url === null) {
        return refuse(
          'unknown-address',
          'The address must be a public web page that the user typed here or that a search in this chat listed. Search for the page first, or ask the user for its address.',
        );
      }
      if (type === 'feed') return { type, url };
      const lookFor = textArg(args, 'look_for') ?? (old?.type === 'page' && old.url === url ? old.lookFor : null);
      return { type, url, lookFor };
    }
  }
}

function targetText(target: MonitorTarget): string {
  return target.type === 'search' ? target.query : target.type === 'folder' ? target.path : target.url;
}

/** The address to watch, or null when it is no public address or nobody here knows it. */
function watchedAddress(ctx: ToolContext, text: string, old: MonitorTarget | null): string | null {
  const url = /^https?:\/\//i.test(text) ? text : `https://${text}`;
  if (!fetchAllowed(url)) return null;
  if ((old?.type === 'page' || old?.type === 'feed') && old.url === url) return url;
  return isKnownAddress(knownAddresses(ctx), url) ? url : null;
}

function folderTarget(ctx: ToolContext, text: string): MonitorTarget | string {
  const path = /^~(?=[/\\]|$)/.test(text) ? join(ctx.deps.homeDir ?? homedir(), text.slice(1)) : text;
  if (isAbsolute(path)) return { type: 'folder', path };
  return refuse(
    'folder',
    'Write the whole path of the folder, such as ~/Downloads. If you do not know it, ask the user.',
  );
}

// ---- What becomes of a call --------------------------------------------------------------------------------------

/** Why this job cannot work, as a refusal; null when it can. */
async function problemOf(ctx: ToolContext, input: JobInput): Promise<string | null> {
  const unread = input.kind === 'routine' ? readsProblem(ctx, input.reads) : null;
  if (unread !== null) return unread;
  const { problem } = await ctx.deps.preview(input);
  return problem === null ? null : refuse('cannot-work', problem);
}

async function draftJob(ctx: ToolContext, kind: DraftKind, wanted: Wanted): Promise<string> {
  const { input } = wanted;
  const twin = ctx.store.jobs({ kinds: [kind], states: LIVE_STATES }).find((job) => sameWords(job.title, input.title));
  if (twin !== undefined && twin.state !== 'draft') {
    return refuse(
      'exists',
      `The user has a ${kind} with this title already, ${twin.id}. To change it, call ${kind}_draft again with its id. For a second one, give another title.`,
    );
  }
  if (twin === undefined) {
    const full = limitProblem(ctx, kind, true);
    if (full !== null) return full;
  }
  const problem = await problemOf(ctx, input);
  if (problem !== null) return problem;
  ctx.signal.throwIfAborted();
  // The card may have been answered while the folder was looked at.
  const now = twin === undefined ? null : ctx.store.job(twin.id);
  const { open, hasOther } = addressesOf(input.task, knownAddresses(ctx));
  const nextAt = cardTime(input.plan, wanted.nextAt ?? null);
  const job =
    now?.state === 'draft'
      ? ctx.store.patchJob(now.id, { ...input, nextAt, addresses: open })
      : newJob(ctx, input, { state: 'draft', nextAt, addresses: open });
  if (job === null) return refuse('not-found', 'The draft is gone. Call the tool again.');
  return draftAnswer(
    ctx,
    job,
    input,
    wanted,
    hasOther,
    'It is off until the user turns it on with the card under your answer.',
  );
}

async function changeJob(ctx: ToolContext, job: JobRow, args: PersonalArgs, wanted: Wanted): Promise<string> {
  const { input, nextAt } = wanted;
  const kind = job.kind as DraftKind;
  const next = job.state === 'draft' ? cardTime(input.plan, nextAt ?? null) : nextAt;
  const isMoved = input.plan.type === 'every' && nextAt !== undefined && next !== job.nextAt;
  if (isDeepStrictEqual(input, baseOf(job)) && !isMoved && job.state !== 'ended') {
    return refuse('nothing-new', `That is how ${job.id} is already. Give what changes.`);
  }
  // What was over comes back as a new card: the old one stays as the user knew it.
  if (job.state === 'ended') return draftJob(ctx, kind, wanted);
  if (job.state !== 'draft' && isAtOnce(ctx, job, args, input)) {
    const wrong = planProblem(input, ctx.clock.now, ctx.clock.zone);
    return wrong === null ? changeAtOnce(ctx, job, args, wanted) : refuse('plan', wrong);
  }
  const problem = await problemOf(ctx, input);
  if (problem !== null) return problem;
  ctx.signal.throwIfAborted();
  const now = ctx.store.job(job.id);
  if (now === null || now.updatedAt !== job.updatedAt || now.state !== job.state) {
    return refuse(
      'changed',
      'The job changed in the meantime. Call jobs_list, then call the tool again if it is still needed.',
    );
  }
  const { open, hasOther } = addressesOf(input.task, knownAddresses(ctx));
  const addresses = [...new Set([...job.addresses, ...open])].slice(-ADDRESSES_MAX);
  if (job.state === 'draft') {
    ctx.store.patchJob(job.id, { ...input, ...(nextAt === undefined ? {} : { nextAt: next }), addresses });
    return draftAnswer(
      ctx,
      job,
      input,
      wanted,
      hasOther,
      'The card has the change. It is off until the user turns it on.',
    );
  }
  if (isDeepStrictEqual(input, inputOf(job))) {
    if (isMoved && job.proposal === null) return noCard(job);
    ctx.store.patchJob(job.id, { proposal: null });
    return answer(
      { kind: 'changed', job: kind, id: job.id },
      'The proposed change is gone. The job goes on as it was.',
    );
  }
  if (typeof nextAt === 'number' && losesTime(ctx, job, input.plan, nextAt, planWordsOf(args))) return noCard(job);
  ctx.store.patchJob(job.id, { proposal: proposalOf(ctx, input), addresses });
  return draftAnswer(
    ctx,
    job,
    input,
    isEveryDays(input.plan) ? { ...wanted, nextAt: undefined } : wanted,
    hasOther,
    'The job goes on as it was until the user accepts the change on the card under your answer.',
  );
}

/**
 * Only the times or the title differ. The user decides on the card about a title with private words, which goes into a
 * run that reads the web, and about a change that a page may have asked for.
 */
function isAtOnce(ctx: ToolContext, job: JobRow, args: PersonalArgs, input: JobInput): boolean {
  const { plan, title } = input;
  if (!isDeepStrictEqual({ ...baseOf(job), plan, title }, input)) return false;
  const when = `${timeWords(planWordsOf(args))} ${args.every ?? ''}`.trim();
  if (!wantsChange(ctx, job.title, textArg(args, 'title') ?? job.title, when)) return false;
  return title === job.title || job.reads !== 'web' || privateText(ctx, title) === null;
}

function changeAtOnce(ctx: ToolContext, job: JobRow, args: PersonalArgs, { input, nextAt, lines }: Wanted): string {
  // Only what the call names: times of a change that still waits are not the job's yet.
  const patch: JobPatch = {};
  if (args.title !== undefined) patch.title = input.title;
  if (nextAt !== undefined) Object.assign(patch, { plan: input.plan, nextAt });
  // Accepting the change that still waits must not bring the old times back.
  if (job.proposal !== null) patch.proposal = { ...job.proposal, input };
  const now = ctx.store.patchJob(job.id, patch) ?? job;
  return answer(
    { kind: 'changed', job: job.kind as DraftKind, id: job.id },
    whenLine(ctx, now.title, now.plan, now.nextAt),
    ...lines,
    job.state === 'paused' ? 'It is paused and stays so.' : 'It counts from now on.',
    job.proposal === null ? null : 'Its other change still waits for the user on the card.',
  );
}

const READS_WORDS: Readonly<Record<JobReads, string>> = {
  web: 'It reads public web pages and no notes.',
  private: 'It reads notes, jobs and earlier talks, and no web pages.',
  mail: "It reads the user's mail, and neither the web nor the notes.",
  messages: "It reads the user's messages, and neither the web nor the notes.",
  github: 'It reads GitHub, and neither the web nor the notes.',
  nothing: 'It reads neither the web nor the notes.',
};

function draftAnswer(
  ctx: ToolContext,
  job: JobRow,
  input: JobInput,
  { nextAt, lines }: Wanted,
  hasOther: boolean,
  state: string,
): string {
  const kind = job.kind as DraftKind;
  const { now, zone } = ctx.clock;
  // A monitor looks as soon as it is on.
  const first =
    kind === 'monitor' ? null : (nextAt ?? firstTime({ ...input, state: job.state, nextAt: job.nextAt }, now, zone));
  return answer(
    { kind: 'draft', job: kind, id: job.id },
    whenLine(ctx, input.title, input.plan, first),
    input.target === null ? null : `It watches ${input.target.type} ${quoted(targetText(input.target))}.`,
    kind === 'routine' ? READS_WORDS[input.reads] : null,
    input.tellWhen === ''
      ? `It tells the user ${kind === 'monitor' ? 'each time something changed' : 'each time'}.`
      : `It tells the user when: ${quoted(input.tellWhen)}`,
    input.stopWhen === '' ? null : `It ends when: ${quoted(input.stopWhen)}`,
    ...lines,
    hasOther && input.reads === 'web' ? CLOSED_ADDRESS : null,
    state,
    'Say in one sentence what it will do, and that the user turns it on. Do not say that it is on.',
  );
}
