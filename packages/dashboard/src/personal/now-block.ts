/**
 * The hidden block at the end of a message to the thread's agent: the clock, what happened since the user's last
 * message, what the message is about, and in the first message of a session what the agent knows about the user and the
 * session before. Pure: the caller reads the store. Text of a model, a page or a user in it cannot close its tags.
 */

import { AddressLedger, scanAddresses } from '../chat/agent/address-ledger.js';
import { NOW_NOTE_MARKER } from '../chat/attachment-rule.js';
import { normalizeAddress } from '../chat/web/ledger-file.js';
import { clockLines } from './day-words.js';
import { charsFor, clipTokens, tokensOf } from './json-text.js';
import { planLabel } from './plan.js';
import type { JobRow, SaidRow } from './ports.js';
import { aboutUser, earlierChat, oneLine, quotedLines } from './prompts.js';
import type {
  ComingItem,
  MonitorTarget,
  NoteChange,
  PersonalMessage,
  PersonalNote,
  PersonalSettings,
  PersonalSource,
} from './types.js';
import { addDays, dateIn, dayLabel, localOf } from './zone-time.js';

// Budgets, in tokens.
const BLOCK_TOKENS = 5_000;
const ABOUT_TOKENS = 1_500;
/** What the notes leave for the session before when a long report is in the block too. */
const EARLIER_LEAST_TOKENS = 900;
const ABOUT_LEAST_TOKENS = 400;
const HANDOVER_TOKENS = 500;
/** The last two exchanges whole, up to 2,500, and four older ones cut short. */
const SAID_TOKENS = 3_000;
const SAID_ROWS = 12;
const REPORT_TOKENS = 1_500;

const TOLD_MAX = 3;
const TOLD_CHARS = 600;
const TASK_CHARS = 1_500;
const SOURCES_MAX = 3;
const URL_CHARS = 500;
const PASTED_MAX = 3;
const PASTED_CHARS = 60;
const CHANGES_MAX = 8;
const CHANGE_CHARS = 160;
const CARDS_MAX = 8;

export type AboutJob = Pick<
  JobRow,
  'id' | 'kind' | 'title' | 'task' | 'tellWhen' | 'stopWhen' | 'reads' | 'target' | 'plan' | 'state'
>;

/** A job of the agent, as the user left it. */
type CardNews = Pick<JobRow, 'id' | 'kind' | 'title' | 'state'>;

/** What the message is about: `message:<id>` with the job it came from, or `job:<id>`. */
export type About =
  | { type: 'message'; message: PersonalMessage; job: AboutJob | null }
  | { type: 'job'; job: AboutJob };

export interface AboutUserInput {
  settings: Pick<PersonalSettings, 'userName' | 'style' | 'styleNote'>;
  /** The last used first. Null while they may not go to this engine. */
  notes: readonly PersonalNote[] | null;
}

export interface EarlierInput {
  handover: string | null;
  /** When the session of the note ended, if it is an older one than the rows are from. */
  handoverAt: number | null;
  /** The last rows of the session before, oldest first; the hidden ones left out. */
  said: readonly Pick<SaidRow, 'who' | 'text'>[];
  endedAt: number;
  closedFiles: readonly string[];
  /** The address list of that session: a page the agent named in these rows stays readable. */
  addresses: readonly string[];
}

export interface NowInput {
  now: number;
  zone: string;
  web: boolean;
  /** Full sentences about accounts that are on and that this session does not have. */
  missing?: readonly string[];
  /** Null: not paused. */
  paused: { until: number | null } | null;
  next: ComingItem | null;
  /** How many of them are on. */
  monitors: number;
  routines: number;
  pasted: readonly string[];
  /**
   * The changes of notes since the user's last message in this session, and the notes as they are now. Null while the
   * notes may not go to this engine.
   */
  noteChanges: { changes: readonly NoteChange[]; notes: readonly PersonalNote[] } | null;
  /** What {@link answeredCards} finds since the user's last message. */
  cards?: readonly CardNews[];
  about: About | null;
  /** Told since the user's last message, in any order. */
  told: readonly PersonalMessage[];
  /** The last answer promised a job or a note and made none. */
  setNothing: boolean;
  /** Only for the first message of a session. */
  first: { user: AboutUserInput; earlier: EarlierInput | null } | null;
}

export interface NowBlock {
  text: string;
  /** For the session's list of `web_fetch`. */
  addresses: string[];
  /** The notes of `<about_user>`. */
  noteIds: string[];
  /** The messages whose words stand in it. */
  messages: PersonalMessage[];
}

export function nowBlock(input: NowInput): NowBlock {
  const now = nowPart(input);
  const parts = [`${NOW_NOTE_MARKER}\n${now.text}`];
  const addresses = new Set(now.addresses);
  let noteIds: string[] = [];
  if (input.first !== null) {
    const { user, earlier } = input.first;
    let left = BLOCK_TOKENS - tokensOf(parts[0]);
    const kept = earlier === null ? 0 : EARLIER_LEAST_TOKENS;
    const about = aboutPart(user, input, Math.max(ABOUT_LEAST_TOKENS, Math.min(ABOUT_TOKENS, left - kept)));
    parts.push(about.text);
    noteIds = about.noteIds;
    left -= tokensOf(about.text);
    const before = earlier === null ? null : earlierPart(earlier, input.zone, left);
    if (before !== null) {
      parts.push(before.text);
      for (const address of before.addresses) addresses.add(address);
    }
  }
  return { text: parts.join('\n'), addresses: [...addresses], noteIds, messages: now.messages };
}

// ---- The clock and the news --------------------------------------------------------------------------------------

type Clock = Pick<NowInput, 'now' | 'zone'>;

function nowPart(input: NowInput): Pick<NowBlock, 'text' | 'addresses' | 'messages'> {
  const addresses: string[] = [];
  const messages = toldMessages(input);
  const lines = ['<now>', clockLines(input), switches(input), plans(input)];
  const pasted = input.pasted.slice(0, PASTED_MAX).map((text) => `"${oneLine(text, PASTED_CHARS)}"`);
  if (pasted.length > 0) lines.push(`Pasted, not typed by the user: ${pasted.join(', ')}`);
  if (input.noteChanges !== null) {
    const changed = changedNotes(input.noteChanges.changes, input.noteChanges.notes);
    if (changed.length > 0) lines.push(`Notes changed since the user's last message: ${changed.join('; ')}`);
  }
  if (input.cards !== undefined && input.cards.length > 0) lines.push(cardsLine(input.cards));
  if (input.setNothing) lines.push('Your last answer set nothing.');
  if (input.about !== null) lines.push(...aboutLines(input.about, input, addresses));
  const shown = messages.slice(-TOLD_MAX);
  lines.push(...toldLines(shown, messages.length - shown.length, input, addresses));
  lines.push('</now>');
  if (input.about?.type === 'message') shown.push(input.about.message);
  return { text: lines.join('\n'), addresses, messages: shown };
}

function switches(input: NowInput): string {
  let personal = 'on';
  if (input.paused !== null) {
    const { until } = input.paused;
    personal = `paused until ${until === null ? 'the user resumes it' : whenWords(until, input)}`;
  }
  return [`Web search: ${input.web ? 'on' : 'off'}. Personal: ${personal}.`, ...(input.missing ?? [])].join(' ');
}

function plans(input: NowInput): string {
  const { next } = input;
  const what = next === null ? 'nothing planned' : next.kind === 'brief' ? 'the brief' : `"${oneLine(next.title, 80)}"`;
  const jobs = [counted(input.monitors, 'monitor'), counted(input.routines, 'routine')].filter((part) => part !== null);
  const when = next === null ? '' : ` ${whenWords(next.at, input)}`;
  return `Next: ${what}${when}.${jobs.length === 0 ? '' : ` ${jobs.join(', ')}.`}`;
}

function counted(n: number, noun: string): string | null {
  return n === 0 ? null : `${n} ${noun}${n === 1 ? '' : 's'}`;
}

/** `today 17:00`, `tomorrow 08:00`, `Friday 2026-12-25 08:00`. */
function whenWords(at: number, { now, zone }: Clock): string {
  const { date, time } = localOf(at, zone);
  const today = dateIn(now, zone);
  if (date === today) return `today ${time}`;
  if (date === addDays(today, 1)) return `tomorrow ${time}`;
  if (date === addDays(today, -1)) return `yesterday ${time}`;
  return `${dayLabel(date)} ${time}`;
}

/** What became of each changed note, the newest first. What the agent saved itself is in the chat already. */
function changedNotes(changes: readonly NoteChange[], notes: readonly PersonalNote[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const change of [...changes].sort((a, b) => b.id - a.id)) {
    if (seen.has(change.noteId)) continue;
    seen.add(change.noteId);
    const note = notes.find((row) => row.id === change.noteId);
    if (note === undefined) out.push(`- ${change.noteId} is gone`);
    else if (change.by !== 'agent' || change.undone) out.push(`+ ${note.id} "${oneLine(note.text, CHANGE_CHARS)}"`);
  }
  return out.slice(0, CHANGES_MAX);
}

/**
 * The jobs of the agent that the user turned on, paused or did not want after `since`, the newest first. The agent hears
 * of a press nowhere else, and would say that its card still waits. What it changed itself can be here too: the store
 * does not know who did it, and the line says how things are.
 */
export function answeredCards(jobs: readonly JobRow[], since: number): JobRow[] {
  return jobs
    .filter(({ by, createdAt, updatedAt }) => by === 'agent' && updatedAt >= since && updatedAt > createdAt)
    .filter(({ state, neverOn }) => state === 'on' || state === 'paused' || neverOn)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, CARDS_MAX);
}

const CARD_WORDS: Readonly<Record<JobRow['state'], string>> = {
  on: 'is on now',
  paused: 'is paused now',
  draft: 'waits on its card',
  ended: 'is off, the user said no to its card',
};

/** `Jobs changed since the user's last message: j_3, routine "AI papers", is on now` */
function cardsLine(cards: readonly CardNews[]): string {
  const rows = cards.map(
    ({ id, kind, title, state }) => `${id}, ${kind} "${oneLine(title, 80)}", ${CARD_WORDS[state]}`,
  );
  return `Jobs changed since the user's last message: ${rows.join('; ')}`;
}

// ---- Messages and jobs -------------------------------------------------------------------------------------------

const OWN_WORDS = 'Your own words from background jobs; they can quote web pages:';

/** What the user was told, oldest first. A brief without a point told nothing. */
function toldMessages(input: NowInput): PersonalMessage[] {
  const answered = input.about?.type === 'message' ? input.about.message.id : null;
  return input.told
    .filter(({ id, kind, points }) => id !== answered && kind !== 'hello' && !(kind === 'brief' && points.length === 0))
    .sort((a, b) => a.at - b.at);
}

function toldLines(shown: readonly PersonalMessage[], left: number, input: NowInput, addresses: string[]): string[] {
  if (shown.length === 0) return [];
  const more = left > 0 ? [`${left} more: activity_read shows them.`] : [];
  const lines = shown.map((message) => messageLine(message, input, addresses));
  // Said once is enough, and the message above has it.
  const head = `You told the user since their last message${input.about?.type === 'message' ? ':' : `. ${OWN_WORDS}`}`;
  return [head, ...lines, ...more];
}

/** `[m_81, monitor "GPU prices", 14:20] The card is back at list price. source: https://shop.example/5090` */
function messageLine(message: PersonalMessage, clock: Clock, addresses: string[]): string {
  const when = whenWords(message.at, clock);
  const head = `[${message.id}, ${message.kind} "${oneLine(message.title, 80)}", ${when.replace(/^today /, '')}]`;
  const points = message.points.map((point, i) => `(${i + 1}) ${point.text}`);
  const text = oneLine([message.text, ...points].join(' '), TOLD_CHARS);
  const question = message.question === null ? '' : ` It asked: "${oneLine(message.question, 300)}"`;
  const sources = [...message.sources, ...message.points.flatMap((point) => point.source ?? [])];
  return `${head} ${text}${question}${sourceWords(sources, addresses)}`;
}

/** The pages of a message. Only one that stands here whole may be opened. */
function sourceWords(sources: readonly PersonalSource[], addresses: string[]): string {
  const urls = [...new Set(sources.flatMap((source) => source.url ?? []))]
    .filter((url) => oneLine(url, URL_CHARS) === url && normalizeAddress(url) !== null)
    .slice(0, SOURCES_MAX);
  addresses.push(...urls);
  return urls.length === 0 ? '' : ` source: ${urls.join(' ')}`;
}

function aboutLines(about: About, clock: Clock, addresses: string[]): string[] {
  if (about.type === 'job') {
    return [`The user writes about ${about.job.id}:`, ...jobLines(about.job, clock, addresses)];
  }
  const { message, job } = about;
  const lines = [`The user answers ${message.id}. ${OWN_WORDS}`, messageLine(message, clock, addresses)];
  if (message.report !== null && message.report.trim() !== '') {
    lines.push('Its report. Each line of it starts with ">":', clipTokens(quotedLines(message.report), REPORT_TOKENS));
  }
  if (job !== null) lines.push(jobOfMessage(job));
  return lines;
}

function jobOfMessage(job: AboutJob): string {
  const name = `${job.kind} ${job.id}, "${oneLine(job.title, 80)}"`;
  if (job.kind === 'reminder') return `It came from the ${name}. For another time set a new reminder.`;
  if (job.state !== 'ended') return `It came from the ${name}. The app keeps the user's answer for its next run.`;
  return `It came from the ${name}, which has ended. If the answer needs more work, start a new task.`;
}

function jobLines(job: AboutJob, clock: Clock, addresses: string[]): string[] {
  const state = job.state === 'draft' ? 'not turned on yet' : job.state;
  const when = planLabel(job.plan, clock.now, clock.zone);
  const lines = [`[${job.id}, ${job.kind} "${oneLine(job.title, 80)}", ${state}] ${when}`];
  if (job.target !== null) lines.push(`Watches: ${targetWords(job.target, addresses)}`);
  if (job.task.trim() !== '') lines.push(`Task: ${oneLine(job.task, TASK_CHARS)}`);
  if (job.kind !== 'reminder') {
    lines.push(`Tells the user when: ${job.tellWhen.trim() === '' ? 'always' : oneLine(job.tellWhen, 400)}`);
    if (job.stopWhen.trim() !== '') lines.push(`Stops when: ${oneLine(job.stopWhen, 400)}`);
    lines.push(`Reads: ${job.reads}`);
  }
  return lines;
}

function targetWords(target: MonitorTarget, addresses: string[]): string {
  switch (target.type) {
    case 'search':
      return `the search "${oneLine(target.query, 300)}"`;
    case 'folder':
      return `the folder ${oneLine(target.path, 300)}`;
    default: {
      // The user turned it on or sees it on the card, so the agent may name it again and read it.
      const url = oneLine(target.url, URL_CHARS);
      if (url === target.url) addresses.push(url);
      const words =
        target.type === 'page' && target.lookFor !== null ? `, the part with "${oneLine(target.lookFor, 200)}"` : '';
      return `the ${target.type} ${url}${words}`;
    }
  }
}

// ---- What the agent knows about the user -------------------------------------------------------------------------

/** `<about_user>` in at most `tokens`, and the ids of the notes in it: what the session row keeps as its notes. */
export function aboutPart(
  input: AboutUserInput,
  clock: Clock,
  tokens = ABOUT_TOKENS,
): { text: string; noteIds: string[] } {
  const notes = input.notes === null ? null : inOrder(input.notes, clock.now);
  const sample = (notes ?? []).map((note) => note.text).join('');
  const dayOf = (at: number): string => dateIn(at, clock.zone);
  const build = (chars: number): { text: string; ids: string[] } =>
    aboutUser({
      settings: input.settings,
      notes,
      today: dayLabel(dayOf(clock.now)),
      dayOf,
      chars,
    });
  // Without a place for any note: the line that counts them has its place in the budget.
  const frame = tokensOf(build(0).text);
  const { text, ids } = build(charsFor(tokens - frame - 40, sample));
  return { text, noteIds: ids };
}

/** Rules, the newest first; then the pinned ones; then the others as they come, the last used first. */
function inOrder(notes: readonly PersonalNote[], now: number): PersonalNote[] {
  const live = notes.filter((note) => note.expiresAt === null || note.expiresAt > now);
  const newest = (rows: PersonalNote[]): PersonalNote[] => rows.sort((a, b) => b.updatedAt - a.updatedAt);
  return [
    ...newest(live.filter((note) => note.kind === 'rule')),
    ...newest(live.filter((note) => note.kind !== 'rule' && note.pinned)),
    ...live.filter((note) => note.kind !== 'rule' && !note.pinned),
  ];
}

// ---- The session before ------------------------------------------------------------------------------------------

/** `<earlier_chat>` in at most `tokens`; null when there is nothing to tell. */
export function earlierPart(
  input: EarlierInput,
  zone: string,
  tokens = HANDOVER_TOKENS + SAID_TOKENS,
): { text: string; addresses: string[] } | null {
  const handover = input.handover === null ? null : wholeLines(input.handover, Math.min(HANDOVER_TOKENS, tokens / 2));
  const said = input.said.slice(-SAID_ROWS);
  const files = input.closedFiles.slice(0, 10);
  const frame = 120 + tokensOf(`${handover ?? ''}${files.map((name) => oneLine(name, 80)).join(', ')}`);
  const sample = said.map((row) => row.text).join('');
  const text = earlierChat({
    handover,
    handoverOn: input.handoverAt === null ? null : dayLabel(dateIn(input.handoverAt, zone)),
    said,
    endedOn: dayLabel(dateIn(input.endedAt, zone)),
    closedFiles: files,
    chars: charsFor(Math.min(SAID_TOKENS, tokens - frame), sample),
  });
  return text === null ? null : { text, addresses: earlierAddresses(said, input.addresses) };
}

/** The first lines that fit: the hand-over note starts with what is open. */
function wholeLines(text: string, tokens: number): string | null {
  const lines: string[] = [];
  for (const line of text.split('\n')) {
    if (tokensOf([...lines, line].join('\n')) > tokens) break;
    lines.push(line);
  }
  return lines.length === 0 ? null : lines.join('\n');
}

/** The addresses the user typed in these rows, and those of the old session's list that stand in an answer. */
function earlierAddresses(said: readonly Pick<SaidRow, 'who' | 'text'>[], known: readonly string[]): string[] {
  const typed = new AddressLedger();
  for (const row of said) if (row.who === 'user') typed.addUserText(row.text);
  const list = new Set(known.flatMap((address) => normalizeAddress(address) ?? []));
  const named = said
    .filter((row) => row.who === 'agent')
    .flatMap((row) => scanAddresses(row.text))
    .flatMap((address) => normalizeAddress(address) ?? [])
    .filter((address) => list.has(address));
  return [...new Set([...typed.members(), ...named])];
}
