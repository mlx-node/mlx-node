/**
 * The first line of each `mlx_personal` result, written and read here alone, so the row under an answer finds its
 * record: `MEMORY_SAVED id=n_31 change=45`. The lines after it are for the model and are read by nobody else. This
 * module has no imports: the page uses it as it is, and the phone follows the same rules.
 */

/** Written into a first line and into nothing else a tool answers. */
const WORDS = {
  found: 'MEMORY_FOUND',
  saved: 'MEMORY_SAVED',
  known: 'MEMORY_KNOWN',
  forgotten: 'MEMORY_FORGOTTEN',
  reminder: 'REMINDER_SET',
  started: 'TASK_STARTED',
  later: 'TASK_SET',
  jobs: 'JOBS',
  jobSet: 'JOB_SET',
  activity: 'ACTIVITY',
  detail: 'ACTIVITY_ITEM',
  skill: 'SKILL',
  jobData: 'JOB_DATA',
  error: 'PERSONAL_ERROR',
} as const;

export type DraftKind = 'reminder' | 'routine' | 'monitor' | 'task';

export type PersonalHead =
  | { kind: 'found'; notes: number; talks: number }
  /** A new or changed note. `change`: what Undo needs. */
  | { kind: 'saved'; id: string; change: number }
  /** The note was there already. */
  | { kind: 'known'; id: string }
  | { kind: 'forgotten'; id: string; change: number }
  /** `at`: the next time, `YYYY-MM-DDTHH:MM` in the user's zone. */
  | { kind: 'reminder'; id: string; at: string }
  /** A background task. `at` null: it starts at once. */
  | { kind: 'task'; id: string; at: string | null }
  /** The card of a job that waits for the user: a new one, or a change of one that is on. */
  | { kind: 'draft'; job: DraftKind; id: string }
  /** The time or the title of a job that is on; it counts at once. */
  | { kind: 'changed'; job: 'routine' | 'monitor'; id: string }
  | { kind: 'jobs'; count: number }
  /** `id`: a job, `brief` or `all`. */
  | { kind: 'job-set'; id: string; state: 'on' | 'off' | 'paused'; until: string | null }
  | { kind: 'activity'; count: number }
  /** One message, run or job in full. */
  | { kind: 'detail'; id: string; part: number; parts: number }
  | { kind: 'skill'; name: string }
  | { kind: 'job-data'; part: number; parts: number }
  | { kind: 'error'; code: string; sentence: string };

export const PERSONAL_ERROR_SENTENCES = {
  off: 'Personal is off or this chat has ended. Tell the user, and do not call these tools again in this answer.',
  busy: 'Too many calls at once. Call the tool again, one call at a time.',
  timeout: 'The app took too long to answer. You may try once more.',
  failed: 'It did not work, and nothing was changed. Tell the user.',
  'not-allowed': 'This tool does not work here. Go on without it.',
} as const;

export type PersonalErrorCode = keyof typeof PERSONAL_ERROR_SENTENCES;

/** An error with its fixed sentence. */
export function errorText(code: PersonalErrorCode): string {
  return refusalText(code, PERSONAL_ERROR_SENTENCES[code]);
}

/** An error with a sentence of its own that says what to do. */
export function refusalText(code: string, sentence: string): string {
  return `${WORDS.error} ${code}\n${sentence}`;
}

const WEEKDAY_WORDS = ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday'] as const;

/** `at=2026-12-25T17:00 friday`: the weekday is there for the model, which must not work it out. */
function timeTokens(key: 'at' | 'until', local: string): string {
  const [year, month, day] = local.slice(0, 10).split('-').map(Number);
  return `${key}=${local} ${WEEKDAY_WORDS[new Date(Date.UTC(year!, month! - 1, day)).getUTCDay()]}`;
}

export function headLine(head: Exclude<PersonalHead, { kind: 'error' }>): string {
  switch (head.kind) {
    case 'found':
      return `${WORDS.found} notes=${head.notes} talks=${head.talks}`;
    case 'saved':
      return `${WORDS.saved} id=${head.id} change=${head.change}`;
    case 'known':
      return `${WORDS.known} id=${head.id}`;
    case 'forgotten':
      return `${WORDS.forgotten} id=${head.id} change=${head.change}`;
    case 'reminder':
      return `${WORDS.reminder} id=${head.id} ${timeTokens('at', head.at)}`;
    case 'task':
      return head.at === null
        ? `${WORDS.started} id=${head.id}`
        : `${WORDS.later} id=${head.id} ${timeTokens('at', head.at)}`;
    case 'draft':
      return `${head.job.toUpperCase()}_DRAFT shown id=${head.id}`;
    case 'changed':
      return `${head.job.toUpperCase()}_CHANGED id=${head.id}`;
    case 'jobs':
      return `${WORDS.jobs} count=${head.count}`;
    case 'job-set': {
      const until = head.until === null ? '' : ` ${timeTokens('until', head.until)}`;
      return `${WORDS.jobSet} id=${head.id} state=${head.state}${until}`;
    }
    case 'activity':
      return `${WORDS.activity} count=${head.count}`;
    case 'detail':
      return `${WORDS.detail} id=${head.id} part=${head.part} parts=${head.parts}`;
    case 'skill':
      return `${WORDS.skill} name=${head.name}`;
    case 'job-data':
      return `${WORDS.jobData} part=${head.part} parts=${head.parts}`;
  }
}

function isWordCode(c: number): boolean {
  return (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95 || c === 45;
}

/** An id, a skill name or an error code: 1 to 64 letters, digits, `_` and `-`. */
export function isIdText(text: string | undefined): text is string {
  if (text === undefined || text === '' || text.length > 64) return false;
  for (let i = 0; i < text.length; i++) if (!isWordCode(text.charCodeAt(i))) return false;
  return true;
}

/** A whole number from 0, without a sign. */
function count(text: string | undefined): number | null {
  if (text === undefined || text === '' || text.length > 15) return null;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 48 || c > 57) return null;
  }
  return Number(text);
}

const LOCAL_SHAPE = '0000-00-00T00:00';

/** `YYYY-MM-DDTHH:MM`. */
function localTime(text: string | undefined): string | null {
  if (text === undefined || text.length !== LOCAL_SHAPE.length) return null;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (LOCAL_SHAPE[i] === '0' ? c < 48 || c > 57 : text[i] !== LOCAL_SHAPE[i]) return null;
  }
  return text;
}

const DRAFTS: Readonly<Record<string, DraftKind>> = {
  REMINDER_DRAFT: 'reminder',
  ROUTINE_DRAFT: 'routine',
  MONITOR_DRAFT: 'monitor',
  TASK_DRAFT: 'task',
};
const CHANGES: Readonly<Record<string, 'routine' | 'monitor'>> = {
  ROUTINE_CHANGED: 'routine',
  MONITOR_CHANGED: 'monitor',
};

/**
 * The first line of a tool result; null for anything that `mlx_personal` did not write. A part of the line that this
 * version does not know is skipped, so an older phone can read a newer computer.
 */
export function readHead(text: string): PersonalHead | null {
  const end = text.indexOf('\n');
  const line = (end === -1 ? text : text.slice(0, end)).trim();
  const [word, ...rest] = line.split(' ');
  if (word === undefined || word === '') return null;
  if (word === WORDS.error) {
    if (!isIdText(rest[0])) return null;
    return { kind: 'error', code: rest[0], sentence: end === -1 ? '' : text.slice(end + 1).trim() };
  }
  const values = new Map<string, string>();
  for (const part of rest) {
    const at = part.indexOf('=');
    if (at > 0 && !values.has(part.slice(0, at))) values.set(part.slice(0, at), part.slice(at + 1));
  }
  const id = isIdText(values.get('id')) ? values.get('id')! : null;
  const draft = Object.hasOwn(DRAFTS, word) ? DRAFTS[word] : undefined;
  if (draft !== undefined) return id === null ? null : { kind: 'draft', job: draft, id };
  const changed = Object.hasOwn(CHANGES, word) ? CHANGES[word] : undefined;
  if (changed !== undefined) return id === null ? null : { kind: 'changed', job: changed, id };
  switch (word) {
    case WORDS.found: {
      const notes = count(values.get('notes'));
      const talks = count(values.get('talks'));
      return notes === null || talks === null ? null : { kind: 'found', notes, talks };
    }
    case WORDS.saved:
    case WORDS.forgotten: {
      const change = count(values.get('change'));
      if (id === null || change === null) return null;
      return { kind: word === WORDS.saved ? 'saved' : 'forgotten', id, change };
    }
    case WORDS.known:
      return id === null ? null : { kind: 'known', id };
    case WORDS.reminder:
    case WORDS.later: {
      const at = localTime(values.get('at'));
      if (id === null || at === null) return null;
      return { kind: word === WORDS.reminder ? 'reminder' : 'task', id, at };
    }
    case WORDS.started:
      return id === null ? null : { kind: 'task', id, at: null };
    case WORDS.jobs:
    case WORDS.activity: {
      const n = count(values.get('count'));
      return n === null ? null : { kind: word === WORDS.jobs ? 'jobs' : 'activity', count: n };
    }
    case WORDS.jobSet: {
      const state = values.get('state');
      if (id === null || (state !== 'on' && state !== 'off' && state !== 'paused')) return null;
      return { kind: 'job-set', id, state, until: localTime(values.get('until')) };
    }
    case WORDS.detail:
    case WORDS.jobData: {
      const part = count(values.get('part'));
      const parts = count(values.get('parts'));
      if (part === null || parts === null) return null;
      if (word === WORDS.jobData) return { kind: 'job-data', part, parts };
      return id === null ? null : { kind: 'detail', id, part, parts };
    }
    case WORDS.skill: {
      const name = values.get('name');
      return isIdText(name) ? { kind: 'skill', name } : null;
    }
    default:
      return null;
  }
}
