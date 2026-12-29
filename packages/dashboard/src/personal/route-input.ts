/**
 * What the routes of Personal take. A field that is missing or of a wrong form is a 400 that names the field. Words
 * the user can write but that do not fit are a 422 with a sentence for the user. An unknown field is left out: a
 * newer phone may send one. No error repeats a value.
 */

import { requireBody, type ApiRequest } from '../api/context.js';
import { ApiError } from '../api/errors.js';
import { wellFormed } from '../chat/attachment-rule.js';
import { TARGET_MAX } from '../chat/personal/args.js';
import { personalSessionError } from '../chat/route-errors.js';
import { checkAttachments, checkText, isIdShape } from '../chat/route-input.js';
import { readPlan } from './plan.js';
import type { ThreadPrompt } from './ports.js';
import { changedSettings } from './settings.js';
import {
  isAccountSource,
  JOB_KINDS,
  JOB_READS,
  NOTE_KINDS,
  PERSONAL_LIMITS,
  type JobInput,
  type MessageAnswer,
  type MonitorTarget,
  type NoteInput,
  type PersonalSettings,
  type PersonalStart,
  type Plan,
  type When,
} from './types.js';

type Fields = Record<string, unknown>;

function fieldsOf(value: unknown): Fields | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? (value as Fields) : null;
}

export function bodyOf(req: ApiRequest): Fields {
  const body = fieldsOf(requireBody(req));
  if (body === null) throw ApiError.badRequest('The body must be an object.');
  return body;
}

function wrong(name: string): ApiError {
  return ApiError.badRequest(`Field "${name}" is missing or has a wrong form.`);
}

// ---- One value ---------------------------------------------------------------------------------------------------

type Read<T> = (value: unknown, name: string) => T;
type Shape<T> = { [Field in keyof T]-?: Read<Exclude<T[Field], undefined>> };

/** The last moment of the year 9999: a later one has no date the app can write. */
const LAST_MOMENT = 253_402_300_799_999;

export const flag: Read<boolean> = (value, name) => {
  if (typeof value !== 'boolean') throw wrong(name);
  return value;
};

export const moment: Read<number> = (value, name) => {
  if (typeof value !== 'number' || !(value >= 0 && value <= LAST_MOMENT)) throw wrong(name);
  return Math.round(value);
};

export function oneOf<const T extends string>(values: readonly T[]): Read<T> {
  return (value, name) => {
    const known = values.find((item) => item === value);
    if (known === undefined) throw wrong(name);
    return known;
  };
}

const whenWord = oneOf(['hour', 'evening', 'tomorrow']);
const when: Read<When> = (value, name) => (typeof value === 'number' ? moment : whenWord)(value, name);

function orNull<T>(read: Read<T>): Read<T | null> {
  return (value, name) => (value === null ? null : read(value, name));
}

/** Text of the user as they wrote it. `label` starts the sentence when it is too long. */
function exactly(label: string, max: number): Read<string> {
  return (value, name) => {
    if (typeof value !== 'string' || !wellFormed(value) || value.includes('\0')) throw wrong(name);
    if (value.length > max) {
      throw ApiError.unprocessable(`${label} can have ${max.toLocaleString('en-US')} characters at most.`);
    }
    return value;
  };
}

function words(label: string, max: number): Read<string> {
  const read = exactly(label, max);
  return (value, name) => read(typeof value === 'string' ? value.trim() : value, name);
}

function line(label: string, max: number): Read<string> {
  const read = exactly(label, max);
  return (value, name) => read(typeof value === 'string' ? value.trim().replace(/\s+/gu, ' ') : value, name);
}

// ---- A body ------------------------------------------------------------------------------------------------------

function someOf<T extends object>(body: Fields, shape: Shape<T>): Partial<T> {
  const out: Partial<T> = {};
  for (const name of Object.keys(shape) as Array<keyof T & string>) {
    if (body[name] !== undefined) out[name] = shape[name](body[name], name);
  }
  return out;
}

function allOf<T extends object>(body: Fields, shape: Shape<T>): T {
  for (const name of Object.keys(shape)) if (body[name] === undefined) throw wrong(name);
  return someOf(body, shape) as T;
}

function changeOf<T extends object>(body: Fields, shape: Shape<T>): Partial<T> {
  const change = someOf(body, shape);
  if (Object.keys(change).length === 0) throw ApiError.badRequest('The body names nothing to change.');
  return change;
}

const pausedUntil = orNull(when);
export function pauseInput(body: Fields): When | null {
  return pausedUntil(body.until, 'until');
}

const answerOf = oneOf<MessageAnswer>(['done', 'later', 'quieter']);
export function answerInput(body: Fields): { answer: MessageAnswer; until?: When } {
  const answer = answerOf(body.answer, 'answer');
  return { answer, until: answer === 'later' ? untilOf(body) : undefined };
}

const jobStateOf = oneOf(['on', 'paused', 'ended']);
export function jobStateInput(body: Fields): { state: 'on' | 'paused' | 'ended'; until?: When } {
  const state = jobStateOf(body.state, 'state');
  return { state, until: state === 'paused' ? untilOf(body) : undefined };
}

function untilOf(body: Fields): When | undefined {
  return body.until === undefined ? undefined : (pausedUntil(body.until, 'until') ?? undefined);
}

/** More than any list on a screen has. */
const MAX_IDS = 1_000;

export function idsInput(body: Fields): string[] {
  const { ids } = body;
  if (!Array.isArray(ids) || ids.length > MAX_IDS || !ids.every((id) => typeof id === 'string' && isIdShape(id))) {
    throw wrong('ids');
  }
  return [...new Set(ids as string[])];
}

// ---- Settings ----------------------------------------------------------------------------------------------------

const CLOCK = 'Write the time with hours and minutes, for example 08:00.';
/** For the fields a person writes in. The others have a control that offers only good values. */
const SETTING_SENTENCES: Readonly<Record<string, string>> = {
  agentName: `The name needs 1 to ${PERSONAL_LIMITS.name} characters on one line.`,
  userName: `Your name can have ${PERSONAL_LIMITS.name} characters at most, on one line.`,
  styleNote: `The note on how to write can have ${PERSONAL_LIMITS.styleNote} characters at most, on one line.`,
  'brief.wishes': 'The wishes for the brief can have 1,000 characters at most.',
  'brief.time': CLOCK,
  'quiet.from': CLOCK,
  'quiet.to': CLOCK,
  timeZone: 'This computer does not know that time zone.',
};

function settingsWith(body: Fields, current: PersonalSettings): PersonalSettings {
  const { settings, refused } = changedSettings(current, body);
  const [name] = refused;
  if (name === undefined) return settings;
  throw ApiError.unprocessable(SETTING_SENTENCES[name] ?? `The setting "${name}" does not take this value.`);
}

/** The fields of the body, checked. `brief` and `quiet` are whole again when only some of their fields came. */
export function settingsInput(body: Fields, current: PersonalSettings): Partial<PersonalSettings> {
  const given = Object.entries(settingsWith(body, current)).filter(([name]) => body[name] !== undefined);
  if (given.length === 0) throw ApiError.badRequest('The body names nothing to change.');
  return Object.fromEntries(given) as Partial<PersonalSettings>;
}

export function startInput(body: Fields, current: PersonalSettings): PersonalStart {
  const { userName, language, style, brief, quiet, learn } = body;
  const given = { userName, language, style, brief, quiet, learn };
  for (const [name, value] of Object.entries(given)) if (value === undefined) throw wrong(name);
  const settings = settingsWith(given, current);
  return {
    userName: settings.userName,
    language: settings.language,
    style: settings.style,
    brief: settings.brief,
    quiet: settings.quiet,
    learn: settings.learn,
  };
}

// ---- Notes -------------------------------------------------------------------------------------------------------

const NOTE_FIELDS: Shape<NoteInput> = {
  kind: oneOf(NOTE_KINDS),
  text: words('A note', PERSONAL_LIMITS.noteText),
  expiresAt: orNull(moment),
  pinned: flag,
};

function refuseEmptyNote(note: Partial<NoteInput>): void {
  if (note.text === '') throw ApiError.unprocessable('Write something in the note.');
}

export function noteInput(body: Fields): NoteInput {
  const { kind, text, ...more } = someOf(body, NOTE_FIELDS);
  if (kind === undefined) throw wrong('kind');
  if (text === undefined) throw wrong('text');
  refuseEmptyNote({ text });
  return { kind, text, ...more };
}

export function noteChange(body: Fields): Partial<NoteInput> {
  const change = changeOf(body, NOTE_FIELDS);
  refuseEmptyNote(change);
  return change;
}

// ---- Jobs --------------------------------------------------------------------------------------------------------

const planOf: Read<Plan> = (value, name) => {
  const plan = readPlan(value);
  if (plan === null) throw wrong(name);
  if (plan.type === 'once') moment(plan.at, name);
  return plan;
};

const address = words('The address', TARGET_MAX);
const searchWords = words('The search', TARGET_MAX);
const folderPath = exactly('The path', TARGET_MAX);
const lookFor = words('The words to look for', PERSONAL_LIMITS.condition);

const targetOf: Read<MonitorTarget> = (value, name) => {
  const target = fieldsOf(value) ?? {};
  switch (target.type) {
    case 'page':
      return {
        type: 'page',
        url: address(target.url, `${name}.url`),
        lookFor: lookFor(target.lookFor ?? '', `${name}.lookFor`) || null,
      };
    case 'search':
      return { type: 'search', query: searchWords(target.query, `${name}.query`) };
    case 'feed':
      return { type: 'feed', url: address(target.url, `${name}.url`) };
    case 'folder':
      return { type: 'folder', path: folderPath(target.path, `${name}.path`) };
    default:
      throw wrong(name);
  }
};

const JOB_FIELDS: Shape<JobInput> = {
  kind: oneOf(JOB_KINDS),
  title: line('The title', PERSONAL_LIMITS.title),
  task: words('The task', PERSONAL_LIMITS.task),
  tellWhen: words('A condition', PERSONAL_LIMITS.condition),
  stopWhen: words('A condition', PERSONAL_LIMITS.condition),
  reads: oneOf(JOB_READS),
  delivery: oneOf(['message', 'brief', 'log']),
  plan: planOf,
  target: orNull(targetOf),
  atNight: flag,
};

const NO_TITLE = 'Give it a title.';

/** The title and the task may still be empty: the preview reads a form that is not filled in. */
export function jobInput(body: Fields): JobInput {
  return allOf(body, JOB_FIELDS);
}

/** The job that a preview is for; none for a new one. */
export function previewedJob({ jobId }: Fields): string | undefined {
  if (jobId === undefined) return undefined;
  if (typeof jobId !== 'string' || !isIdShape(jobId)) throw wrong('jobId');
  return jobId;
}

export function jobChange(body: Fields): Partial<JobInput> {
  const change = changeOf(body, JOB_FIELDS);
  if (change.title === '') throw ApiError.unprocessable(NO_TITLE);
  return change;
}

/** A full sentence when the target, or what the job reads, does not go with its kind; null when they fit. */
export function targetProblem({ kind, target, reads }: Pick<JobInput, 'kind' | 'target' | 'reads'>): string | null {
  if (kind !== 'monitor') {
    if (target !== null) return 'Only a monitor watches something.';
    return kind === 'reminder' && reads !== 'nothing' ? 'A reminder reads nothing. It only tells you its title.' : null;
  }
  if (isAccountSource(reads)) return 'A monitor cannot read your mail, messages or GitHub. A routine can.';
  if (target === null) return 'Choose what the monitor watches.';
  if (target.type === 'folder') {
    return reads === 'nothing' ? null : 'A monitor of a folder reads only that folder.';
  }
  // What a page says could lead the run, so the user's notes are never in the same run.
  return reads === 'private' ? 'A monitor of a page, a search or a feed cannot read your notes.' : null;
}

/** A full sentence when a job cannot work as it is written; null when it can. The plan has its own check. */
export function jobProblem(job: JobInput): string | null {
  if (job.title === '') return NO_TITLE;
  if ((job.kind === 'routine' || job.kind === 'task') && job.task === '') return 'Write what to do.';
  if (job.kind === 'reminder' && job.task !== '') return 'A reminder has no task. It only tells you its title.';
  return targetProblem(job);
}

/** The fields {@link jobProblem} compares with each other. */
export function changesWork(change: Partial<JobInput>): boolean {
  return [change.kind, change.task, change.reads, change.target].some((value) => value !== undefined);
}

// ---- The thread --------------------------------------------------------------------------------------------------

/** A longer message of a client that does not name its pasted parts counts as pasted. */
const TYPED_MAX = 1_000;
const MAX_PARTS = 1_000;

export function promptInput(body: Fields): ThreadPrompt {
  // Personal draws no views: the words of a view's button are the model's, and typed words allow a note or a job here.
  if (body.uiEvent !== undefined) throw personalSessionError();
  if (typeof body.text !== 'string') throw wrong('text');
  const text = checkText(body.text);
  const { attachments = [] } = body;
  if (!Array.isArray(attachments)) throw wrong('attachments');
  const files = checkAttachments(attachments, text);
  return {
    text,
    pasted: pastedOf(body.pasted, text),
    ...(files === undefined ? {} : { attachments: files }),
    about: aboutOf(body.about),
  };
}

/** Only typed words can allow something, so a part that is not in the text is refused, never dropped. */
function pastedOf(value: unknown, text: string): string[] {
  if (value === undefined) return text.length > TYPED_MAX ? [text] : [];
  if (!Array.isArray(value) || value.length > MAX_PARTS) throw wrong('pasted');
  for (const part of value) {
    if (typeof part !== 'string' || part === '' || !text.includes(part)) throw wrong('pasted');
  }
  return value as string[];
}

/** `message:<id>` or `job:<id>`. */
function aboutOf(value: unknown): string | null {
  if (value === undefined) return null;
  if (typeof value !== 'string') throw wrong('about');
  const colon = value.indexOf(':');
  const area = value.slice(0, colon);
  if ((area !== 'message' && area !== 'job') || !isIdShape(value.slice(colon + 1))) throw wrong('about');
  return value;
}

// ---- Paths and queries -------------------------------------------------------------------------------------------

/** An id of another form names nothing, like one that is gone. */
export function idParam(req: ApiRequest, what: string): string {
  const id = req.params.id ?? '';
  if (!isIdShape(id)) throw ApiError.notFound(`No such ${what}.`);
  return id;
}

export function numberParam(req: ApiRequest, what: string): number {
  const n = wholeNumber(req.params.id ?? '');
  if (n === null) throw ApiError.notFound(`No such ${what}.`);
  return n;
}

function wholeNumber(text: string): number | null {
  const n = /^\d{1,16}$/u.test(text) ? Number(text) : Number.NaN;
  return Number.isSafeInteger(n) ? n : null;
}

/** An empty value is none. */
function valueOf(query: URLSearchParams, name: string): string | undefined {
  return query.get(name) || undefined;
}

function wrongQuery(name: string): ApiError {
  return ApiError.badRequest(`Query "${name}" has a wrong form.`);
}

export function idQuery(query: URLSearchParams, name: string): string | undefined {
  const value = valueOf(query, name);
  if (value !== undefined && !isIdShape(value)) throw wrongQuery(name);
  return value;
}

export function numberQuery(query: URLSearchParams, name: string): number | undefined {
  const value = valueOf(query, name);
  if (value === undefined) return undefined;
  const n = wholeNumber(value);
  if (n === null) throw wrongQuery(name);
  return n;
}

export function limitQuery(query: URLSearchParams, usual: number, most: number): number {
  const limit = numberQuery(query, 'limit') ?? usual;
  if (limit === 0) throw wrongQuery('limit');
  return Math.min(limit, most);
}

export function choiceQuery<const T extends string>(
  query: URLSearchParams,
  name: string,
  values: readonly T[],
): T | undefined {
  const value = valueOf(query, name);
  const known = values.find((item) => item === value);
  if (value !== undefined && known === undefined) throw wrongQuery(name);
  return known;
}

const MAX_QUERY = 400;

/** The words to look for, without the white space around them; empty when none came. */
export function wordsQuery(query: URLSearchParams, name: string): string {
  const value = (query.get(name) ?? '').trim();
  if (value.length > MAX_QUERY) throw ApiError.unprocessable(`Use fewer words: ${MAX_QUERY} characters at most.`);
  return value;
}
