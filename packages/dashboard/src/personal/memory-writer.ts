/**
 * The memory writer: when the thread went quiet, one question to the model turns what the user typed into notes. The
 * model only proposes. Code checks each note against the typed words and writes the store.
 */

import { capChars } from '../chat/web/normalize.js';
import { AskAgain, askWithLess } from './ask-json.js';
import { readDay } from './day-words.js';
import {
  coveredBy,
  findWords,
  isIntimate,
  isMostlyFrom,
  looksSecret,
  ownSentence,
  saidFor,
  writerEvidence,
} from './evidence.js';
import { asksForJob, asksNotToRemember, asksToForget, asksToRemember } from './intent-words.js';
import { isOrder, saysWish, wishIn } from './job-notes.js';
import { clipTokens, tokensOf } from './json-text.js';
import type { AskInput, Asker, JobRow, PersonalStore, SaidRow } from './ports.js';
import { MEMORY_WRITER_SYSTEM, memoryWriterUser, oneLine } from './prompts.js';
import { saidDays } from './said-time.js';
import { makesNeedless, mayEnd, mayReplace, saysNearlyThat } from './two-notes.js';
import { NOTE_KINDS, type NoteKind, PERSONAL_LIMITS, type PersonalNote } from './types.js';
import { tellingWords, wordCount, wordsOf } from './words.js';
import { addDays, dateIn, dayLabel, endOfDay } from './zone-time.js';

/** The thread is quiet this long after its last message. */
export const WRITER_QUIET_MS = 90_000;

/** The `seq` of the last said row the writer has read. */
const PLACE = 'writer.place';
const ROWS_MAX = 60;
const MESSAGES_TOKENS = 4_000;
const NOTES_TOKENS = 2_000;
const ANSWER_TOKENS = 1_500;
const NOTES_PER_CALL = 8;
/** Notes found for each of the longest messages, before the newest ones fill the list. A search reads every note. */
const FOUND_PER_MESSAGE = 8;
const SEARCHED_MESSAGES = 12;
const CHANGES_READ = 200;

export interface MemoryWriterDeps {
  store: Pick<
    PersonalStore,
    | 'said'
    | 'notes'
    | 'note'
    | 'noteChanges'
    | 'searchNotes'
    | 'addNote'
    | 'editNote'
    | 'endNote'
    | 'jobs'
    | 'meta'
    | 'setMeta'
  >;
  asker: Asker;
  /** The setting "Learn from what I type". */
  learn: () => boolean;
  /** A turn of the thread runs or a message waits. */
  busy: () => boolean;
  zone: () => string;
  now: () => number;
}

/** What a call to `run` of the memory writer, the tidy or the hand-over note did. `later`: it is still due. */
export type WorkEnd = 'nothing' | 'done' | 'later';

export class MemoryWriter {
  private readonly again = new AskAgain();
  private running = false;

  constructor(private readonly deps: MemoryWriterDeps) {}

  /** There are typed words to read and the thread is quiet. Cheap: for the clock's beat. */
  due(): boolean {
    if (!this.deps.learn()) {
      this.skip();
      return false;
    }
    if (this.running || this.deps.busy()) return false;
    const rows = this.unread();
    if (rows.length === 0) return false;
    const newest = this.deps.store.said({ limit: 1, last: true }).at(-1) ?? rows[rows.length - 1];
    const now = this.deps.now();
    if (now - newest.at < WRITER_QUIET_MS && now >= newest.at) return false;
    return this.again.mayAsk(String(rows[0].seq), now);
  }

  /**
   * What was typed up to now is never read. For the moment the user switches learning on or off: words typed while it
   * was off stay unread when it is on again.
   */
  skip(): void {
    this.moveTo(this.deps.store.said({ limit: 1, last: true, hidden: true }));
  }

  async run(signal?: AbortSignal): Promise<WorkEnd> {
    if (!this.due()) return 'nothing';
    this.running = true;
    try {
      return await this.write(signal);
    } finally {
      this.running = false;
    }
  }

  private async write(signal?: AbortSignal): Promise<WorkEnd> {
    const rows = this.unread();
    let shown: Shown = { rows: [], notes: [], messageTokens: 0 };
    const answer = await askWithLess(this.deps.asker, (share) => {
      shown = this.shownFor(rows, share);
      return this.question(shown, signal);
    });
    if (!answer.ok && this.again.failed(String(rows[0].seq), answer.why, this.deps.now()) === 'later') return 'later';
    // The user can have switched it off, forgotten a sentence or cleared the memory while the model read.
    if (!this.deps.learn()) return 'nothing';
    const visible = new Set(this.unread().map((row) => row.seq));
    const typed = shown.rows.filter((row) => visible.has(row.seq));
    let wrote = 0;
    for (const item of answer.ok ? answer.value : []) if (this.keep(item, typed, shown.notes)) wrote++;
    this.moveTo(typed);
    return wrote > 0 ? 'done' : 'nothing';
  }

  // ---- What it reads ---------------------------------------------------------------------------------------------

  private place(): number {
    const place = Number(this.deps.store.meta(PLACE) ?? '0');
    return Number.isSafeInteger(place) && place >= 0 ? place : 0;
  }

  /** Typed rows after the last one it read, oldest first. */
  private unread(): SaidRow[] {
    const { store } = this.deps;
    for (;;) {
      const after = this.place();
      const rows = store.said({ after, limit: ROWS_MAX });
      const typed = rows.filter((row) => row.who === 'user' && row.text.trim() !== '');
      if (typed.length > 0 || rows.length === 0) return typed;
      store.setMeta(PLACE, String(rows[rows.length - 1].seq));
    }
  }

  private moveTo(rows: readonly SaidRow[]): void {
    const last = rows.at(-1)?.seq ?? 0;
    if (last > this.place()) this.deps.store.setMeta(PLACE, String(last));
  }

  private shownFor(rows: readonly SaidRow[], share: number): Shown {
    const typed: SaidRow[] = [];
    const messageTokens = MESSAGES_TOKENS * share;
    let left = messageTokens;
    for (const row of rows) {
      left -= tokensOf(messageLine(row, this.deps.zone(), messageTokens));
      if (left < 0 && typed.length > 0) break;
      typed.push(row);
    }
    return { rows: typed, notes: this.nearNotes(typed, NOTES_TOKENS * share), messageTokens };
  }

  /** The notes the messages can be about first, then the newest. */
  private nearNotes(rows: readonly SaidRow[], tokens: number): PersonalNote[] {
    const { store } = this.deps;
    const longest = [...rows].sort((a, b) => b.text.length - a.text.length).slice(0, SEARCHED_MESSAGES);
    const near = longest.flatMap((row) => store.searchNotes(clipTokens(row.text, 200), FOUND_PER_MESSAGE));
    const newest = [...store.notes()].sort((a, b) => b.updatedAt - a.updatedAt);
    const picked = new Map<string, PersonalNote>();
    let left = tokens;
    for (const note of [...near, ...newest]) {
      if (picked.has(note.id)) continue;
      left -= tokensOf(noteLine(note, this.deps.zone()));
      if (left < 0) break;
      picked.set(note.id, note);
    }
    return [...picked.values()];
  }

  private question(shown: Shown, signal: AbortSignal | undefined): AskInput<WriterNote[]> {
    const zone = this.deps.zone();
    const today = dateIn(this.deps.now(), zone);
    return {
      need: 'quiet',
      system: MEMORY_WRITER_SYSTEM,
      user: memoryWriterUser({
        today: dayLabel(today),
        nextDays: [1, 2, 3, 4, 5, 6, 7].map((days) => dayLabel(addDays(today, days))),
        notes: shown.notes.map((note) => noteLine(note, zone)),
        messages: shown.rows.map((row) => messageLine(row, zone, shown.messageTokens)),
      }),
      maxTokens: ANSWER_TOKENS,
      read: readWriterNotes,
      ...(signal === undefined ? {} : { signal }),
    };
  }

  // ---- What it writes --------------------------------------------------------------------------------------------

  private keep(item: WriterNote, typed: readonly SaidRow[], shown: readonly PersonalNote[]): boolean {
    const row = messageOf(item, typed);
    if (row === null || isKeptOut(row, typed)) return false;
    const named = item.op === 'add' ? null : this.target(item, shown);
    const said = saidFor(item, [row.text]);
    if (item.op === 'end') {
      return (
        named !== null && mayEnd(named.text, said.sentence) && this.deps.store.endNote(named.id, 'writer') !== null
      );
    }
    // The old words go only when the new ones say them too, or when the user says that something changed. Else both stay.
    const old = named !== null && mayReplace(named.text, item.text, said) ? named : null;
    const kind = old?.kind === 'rule' ? 'rule' : item.kind;
    const lastDay = this.lastDay(item, kind, row.at);
    const note = { kind, text: item.text, quote: item.quote };
    const evidence = writerEvidence({ ...note, lastDay: this.dayInNote(lastDay, row) }, row.text);
    if (evidence === null || isToForget(row.text, item.quote)) return false;
    const words = `${evidence.text}\n${evidence.quote}`;
    if (!asksToRemember(row.text)) {
      if (looksSecret(words) || isIntimate(words)) return false;
      if (this.isJob({ kind, text: evidence.text }, item.quote, row, typed)) return false;
    }
    const expiresAt = lastDay === null ? null : endOfDay(lastDay, this.deps.zone());
    if (expiresAt !== null && expiresAt <= this.deps.now()) return false;
    return this.store(old, { kind, ...evidence, expiresAt }, row);
  }

  private store(
    old: PersonalNote | null,
    note: { kind: NoteKind; text: string; quote: string; expiresAt: number | null },
    row: SaidRow,
  ): boolean {
    const { store } = this.deps;
    if (this.wasForgotten(note.text, row)) return false;
    const notes = store.notes();
    if (notes.some((known) => makesNeedless(known, note))) return false;
    // A plan is a new note beside one that lasts: that one must not end with it.
    if (old !== null && (note.kind !== 'plan' || old.kind === 'plan')) {
      return store.editNote(old.id, note, 'writer') !== null;
    }
    if (notes.length >= PERSONAL_LIMITS.notes) return false;
    store.addNote({ ...note, sessionId: row.sessionId }, 'writer');
    return true;
  }

  /**
   * The note says what a job does: the message asks for one, or it made or changed one. "Remind me to call my sister
   * Lena" gives no note about the call, and may give one about the sister.
   */
  private isJob(
    note: { kind: NoteKind; text: string },
    quote: string,
    row: SaidRow,
    typed: readonly SaidRow[],
  ): boolean {
    const isRule = note.kind === 'rule';
    if (!isRule && isOrder(note.text)) return true;
    const sentence = ownSentence(row.text, findWords(row.text, quote), quote);
    if (asksForJob(sentence) && (isRule || saysWish(note, wishIn(sentence)))) return true;
    return this.jobsOf(row, typed).some(({ title, task, tellWhen }) =>
      // A rule is the whole sentence of the user.
      isRule ? isMostlyFrom(note.text, `${title}\n${task}\n${tellWhen}`) : saysWish(note, title),
    );
  }

  /** The jobs that this message made, or that changed between it and the next one. */
  private jobsOf(row: SaidRow, typed: readonly SaidRow[]): JobRow[] {
    const quote = capChars(row.text.trim(), PERSONAL_LIMITS.quote);
    const until = typed.find((later) => later.seq > row.seq)?.at ?? Infinity;
    return this.deps.store
      .jobs()
      .filter((job) => job.quote === quote || (job.updatedAt >= row.at && job.updatedAt < until));
  }

  /** The user forgot such a note after this message, so the message is no reason to make it again. */
  private wasForgotten(text: string, row: SaidRow): boolean {
    return this.deps.store
      .noteChanges({ limit: CHANGES_READ, since: row.at })
      .some((change) => change.op === 'forget' && !change.undone && saysNearlyThat(text, change.text, row.text));
  }

  /** The note an answer names, if it was shown and nobody changed it since. */
  private target(item: WriterNote, shown: readonly PersonalNote[]): PersonalNote | null {
    const before = shown.find((note) => note.id === item.id);
    const note = before === undefined ? null : this.deps.store.note(before.id);
    return note !== null && note.updatedAt === before?.updatedAt ? note : null;
  }

  /** The last day of a plan, counted from the day of the message. */
  private lastDay(item: WriterNote, kind: NoteKind, saidAt: number): string | null {
    if (kind !== 'plan' || item.expires === '') return null;
    return readDay(item.expires, { now: saidAt, zone: this.deps.zone() });
  }

  /** The note may name that day when the message says it: the model can count wrong. */
  private dayInNote(day: string | null, row: SaidRow): string | null {
    if (day === null) return null;
    const days = saidDays(row.text, { now: row.at, zone: this.deps.zone() });
    return days.has(day) || coveredBy(String(Number(day.slice(-2))), row.text) ? day : null;
  }
}

interface Shown {
  rows: SaidRow[];
  notes: PersonalNote[];
  /** The most of one message. */
  messageTokens: number;
}

function messageLine(row: SaidRow, zone: string, tokens: number): string {
  const about = row.about === null ? '' : `, about "${oneLine(row.about, 80)}"`;
  return `[${messageId(row)}, ${dayLabel(dateIn(row.at, zone))}${about}] ${oneLine(clipTokens(row.text, tokens), 12_000)}`;
}

function messageId(row: SaidRow): string {
  return `s${row.seq}`;
}

function noteLine(note: PersonalNote, zone: string): string {
  return `[${note.id}, ${note.kind}, ${dateIn(note.updatedAt, zone)}] ${oneLine(note.text, PERSONAL_LIMITS.noteText)}`;
}

/** The message the quote is in: the named one, else any that was shown, since a small model mixes the ids up. */
function messageOf(item: WriterNote, typed: readonly SaidRow[]): SaidRow | null {
  const holding = typed.filter((row) => findWords(row.text, item.quote) !== null);
  return holding.find((row) => messageId(row) === item.message) ?? holding.at(-1) ?? null;
}

const MARKS = /[,;:.!?\n，、。；：！？]+/u;

function asksOut(text: string): boolean {
  return asksNotToRemember(text) && !asksToRemember(text);
}

/** "Forget that", "forget I said that": it names nothing, so it is about the message before it. */
const SAYING = new Set('said say just again gerade gesagt wieder dit dicho detto disse gezegd weer'.split(' '));
const THIS_CJK = /[这這那它]|[刚剛]才|これ|それ|今の|이거|그거|방금/u;

function takesBackLast(text: string): boolean {
  if (!asksToForget(text)) return false;
  const words = wordsOf(text);
  const named = tellingWords(text).filter((word) => !SAYING.has(word.text));
  return named.length <= 1 && (!words.some((word) => word.cjk) || THIS_CJK.test(text));
}

/** The user said "don't save this" in the message, or right after it and nothing else there. */
function isKeptOut(row: SaidRow, typed: readonly SaidRow[]): boolean {
  const next = typed.find((later) => later.seq > row.seq && later.sessionId === row.sessionId);
  if (asksOut(row.text) || next === undefined) return asksOut(row.text);
  const parts = next.text.split(MARKS).filter((part) => wordCount(wordsOf(part)) >= 2);
  return parts.length === 1 && (asksOut(next.text) || takesBackLast(next.text));
}

/** A comma ends a part, but not before "that". */
const PARTS = /[,;:，；：、](?!\s*(?:dass|daß|that|que|che|dat)(?!\p{L}))/iu;

/** The quote is from "forget that I am vegetarian". In "forget my car, I have a bike now" the bike is not. */
function isToForget(message: string, quote: string): boolean {
  const sentence = ownSentence(message, findWords(message, quote), quote);
  const holding = sentence.split(PARTS).find((part) => findWords(part, quote) !== null);
  return asksToForget(holding ?? sentence) && !asksToRemember(message);
}

// ---- The answer --------------------------------------------------------------------------------------------------

export interface WriterNote {
  op: 'add' | 'replace' | 'end';
  id: string;
  kind: NoteKind;
  text: string;
  quote: string;
  message: string;
  expires: string;
}

/** The known fields of a well-formed answer; null when it is another form. One bad note does not spoil the others. */
export function readWriterNotes(raw: Record<string, unknown>): WriterNote[] | null {
  if (!Array.isArray(raw.notes)) return null;
  const notes = raw.notes.slice(0, NOTES_PER_CALL).flatMap((item) => readNote(item) ?? []);
  return notes.length === 0 && raw.notes.length > 0 ? null : notes;
}

function readNote(raw: unknown): WriterNote | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const item = raw as Record<string, unknown>;
  const field = (name: string, max: number): string => {
    const value = item[name];
    return typeof value === 'string' ? oneLine(value, max) : '';
  };
  const op = item.op ?? 'add';
  if (op !== 'add' && op !== 'replace' && op !== 'end') return null;
  const kind = NOTE_KINDS.find((known) => known === item.kind);
  const note = {
    op,
    id: field('id', 40),
    kind: kind ?? 'fact',
    text: field('text', PERSONAL_LIMITS.noteText),
    quote: field('quote', PERSONAL_LIMITS.quote * 2),
    message: field('message', 40),
    expires: field('expires', 40),
  } as const;
  if (note.quote === '') return null;
  return op !== 'end' && (kind === undefined || note.text === '') ? null : note;
}
