/**
 * The hand-over note: what the next session has to know about this one. One question to the model when the thread went
 * quiet, before the engine frees the model. Code copies the three lists and drops every web address.
 */

import { isPlaceholder } from '../chat/personal/args.js';
import { AskAgain, askWithLess } from './ask-json.js';
import { withoutAddresses } from './evidence.js';
import { clipTokens, tokensOf } from './json-text.js';
import { isMarked, marked } from './marks.js';
import type { WorkEnd } from './memory-writer.js';
import type { AskInput, Asker, PersonalStore, SaidRow, SessionRow } from './ports.js';
import { defused, HANDOVER_SYSTEM, handoverText, oneLine } from './prompts.js';
import { dateIn, dayLabel, momentLabel } from './zone-time.js';

/** The engine frees a model after ten minutes without a request. */
export const HANDOVER_QUIET_MS = 480_000;
/** Less than this is short enough to stand in the next session as it is. */
export const HANDOVER_NEW_TOKENS = 1_500;

/** What was open stays known over short days without a note of their own, but not for ever. */
const GOES_ON_MS = 7 * 86_400_000;
const SESSIONS_MAX = 100;

/** A note that found nothing worth a line, as `<session>:<seq>`: null in the store also means that Forget took it. */
const EMPTY = 'handover.empty';
const ROWS_MAX = 400;
const ROWS_TOKENS = 10_000;
/** One long answer must not push the others out. */
const ROW_TOKENS = 1_200;
const ANSWER_TOKENS = 1_500;
/** A long session is read in parts, each one with the note of the part before. */
const PARTS_MAX = 4;
const LINES_MAX = 8;
const LINE_CHARS = 200;

export interface HandoverDeps {
  store: Pick<PersonalStore, 'currentSession' | 'session' | 'sessions' | 'said' | 'setHandover' | 'meta' | 'setMeta'>;
  asker: Asker;
  /** A turn of the thread runs or a message waits. */
  busy: () => boolean;
  zone: () => string;
  now: () => number;
}

type OldNote = SessionRow & { handover: string };

/**
 * The session whose note stands after `session`: its own, or the newest one of the days before it when it was too short
 * for a note. Null also when the model read them all and found nothing to keep, and when a session with text of the
 * user's accounts is in between: no note is written from it or goes on over it.
 */
export function noteAfter(
  store: Pick<PersonalStore, 'sessions' | 'meta' | 'setMeta'>,
  session: SessionRow,
  now: number,
): OldNote | null {
  const sealed = new Set(marked(store, 'thread.sealed'));
  const rows = [session, ...store.sessions(SESSIONS_MAX, session.sessionId)];
  const read = rows.find((row) => (row.handoverSeq ?? 0) > 0 || sealed.has(row.sessionId));
  if (read === undefined || read.handover === null || sealed.has(read.sessionId)) return null;
  const isRecent = read === session || now - read.lastAt < GOES_ON_MS;
  return isRecent ? { ...read, handover: read.handover } : null;
}

export class Handover {
  private readonly again = new AskAgain();
  private running = false;
  /** The state of a session that had too little new text: nothing to count again before it moves. */
  private small: string | null = null;

  constructor(private readonly deps: HandoverDeps) {}

  due(): boolean {
    if (this.running || this.deps.busy()) return false;
    const session = this.deps.store.currentSession();
    if (session === null || this.isSealed(session)) return false;
    const now = this.deps.now();
    if (now - session.lastAt < HANDOVER_QUIET_MS && now >= session.lastAt) return false;
    const about = this.aboutOf(session);
    const state = `${about}:${session.lastAt}`;
    if (this.small === state || !this.again.mayAsk(about, now)) return false;
    if (this.isEnough(this.unread(session))) return true;
    this.small = state;
    return false;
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
    let end: WorkEnd = 'nothing';
    for (let part = 0; part < PARTS_MAX; part++) {
      const session = this.deps.store.currentSession();
      if (session === null || this.isSealed(session)) return end;
      const rows = this.unread(session);
      if (!this.isEnough(rows)) return end;
      const old = this.oldNote(session);
      let shown: SaidRow[] = [];
      const answer = await askWithLess(this.deps.asker, (share) => {
        shown = fitting(rows, ROWS_TOKENS * share);
        return this.question(old, shown, signal);
      });
      const isAsRead = this.oldNote(session)?.handover === old?.handover && this.isAsRead(session, shown);
      const upTo = shown[shown.length - 1].seq;
      if (!answer.ok) {
        if (this.again.failed(this.aboutOf(session), answer.why, this.deps.now()) === 'later') return 'later';
        // The model cannot read this part. The note before it stays, and the next part goes on after it.
        if (isAsRead) this.save(session.sessionId, old?.handover ?? null, upTo);
        return end;
      }
      if (!isAsRead) return end;
      this.save(session.sessionId, handoverText(answer.value), upTo);
      end = 'done';
    }
    return end;
  }

  private isSealed({ sessionId }: SessionRow): boolean {
    return isMarked(this.deps.store, 'thread.sealed', sessionId);
  }

  /** The first note of a session goes on from the one before it. */
  private oldNote(session: SessionRow): OldNote | null {
    return noteAfter(this.deps.store, session, this.deps.now());
  }

  /** The place the next question starts at: moves with a note that was written and with one that Forget took. */
  private aboutOf(session: SessionRow): string {
    return `${session.sessionId}:${this.covered(session)}`;
  }

  private save(sessionId: string, text: string | null, upTo: number): void {
    this.deps.store.setHandover(sessionId, text, upTo);
    if (text === null) this.deps.store.setMeta(EMPTY, `${sessionId}:${upTo}`);
  }

  /** The rows that no note covers yet, oldest first. */
  private unread(session: SessionRow): SaidRow[] {
    return this.deps.store
      .said({ sessionId: session.sessionId, after: this.covered(session), limit: ROWS_MAX })
      .filter((row) => row.text.trim() !== '');
  }

  private covered(session: SessionRow): number {
    const { handover, handoverSeq, sessionId } = session;
    if (handoverSeq === null) return 0;
    const isEmpty = this.deps.store.meta(EMPTY) === `${sessionId}:${handoverSeq}`;
    return handover !== null || isEmpty ? handoverSeq : 0;
  }

  private isEnough(rows: readonly SaidRow[]): boolean {
    let tokens = 0;
    for (const row of rows) {
      tokens += tokensOf(row.text);
      if (tokens >= HANDOVER_NEW_TOKENS) return true;
    }
    return false;
  }

  /**
   * Nothing of what the model read was taken away meanwhile. A note with a sentence that the user forgot during the
   * call must not be written, and none of a session that read an account since then.
   */
  private isAsRead(before: SessionRow, shown: readonly SaidRow[]): boolean {
    const session = this.deps.store.session(before.sessionId);
    if (session === null || this.isSealed(session)) return false;
    if (session.handover !== before.handover || session.handoverSeq !== before.handoverSeq) return false;
    const now = new Set(this.unread(session).map((row) => row.seq));
    return shown.every((row) => now.has(row.seq));
  }

  private question(
    old: OldNote | null,
    rows: readonly SaidRow[],
    signal: AbortSignal | undefined,
  ): AskInput<HandoverLists> {
    const zone = this.deps.zone();
    return {
      need: 'quiet',
      system: HANDOVER_SYSTEM,
      user: [
        `Today is ${dayLabel(dateIn(this.deps.now(), zone))}.`,
        old === null ? '<old_note>' : `<old_note from="${dayLabel(dateIn(old.lastAt, zone))}">`,
        old === null ? 'none' : defused(old.handover),
        '</old_note>',
        '<messages>',
        ...rows.map((row) => messageLine(row, zone)),
        '</messages>',
      ].join('\n'),
      maxTokens: ANSWER_TOKENS,
      read: readHandover,
      ...(signal === undefined ? {} : { signal }),
    };
  }
}

/** The first rows that fit, at least one. */
function fitting(rows: readonly SaidRow[], tokens: number): SaidRow[] {
  const out: SaidRow[] = [];
  let left = tokens;
  for (const row of rows) {
    left -= Math.min(ROW_TOKENS, tokensOf(row.text)) + 20;
    if (left < 0 && out.length > 0) break;
    out.push(row);
  }
  return out;
}

function messageLine(row: SaidRow, zone: string): string {
  const who = row.who === 'user' ? 'User' : 'Agent';
  const about = row.about === null ? '' : `, about "${oneLine(row.about, 80)}"`;
  return `[${who}, ${momentLabel(row.at, zone)}${about}] ${oneLine(clipTokens(row.text, ROW_TOKENS), 12_000)}`;
}

// ---- The answer --------------------------------------------------------------------------------------------------

export interface HandoverLists {
  open: string[];
  facts: string[];
  done: string[];
}

/** The three lists without web addresses; null when none of them is there, or when no line in them says something. */
export function readHandover(raw: Record<string, unknown>): HandoverLists | null {
  const given = [raw.open, raw.facts, raw.done].filter(Array.isArray);
  const lists = { open: lines(raw.open), facts: lines(raw.facts), done: lines(raw.done) };
  const isEmpty = Object.values(lists).every((list) => list.length === 0);
  return given.length === 0 || (isEmpty && given.some((list) => list.length > 0)) ? null : lists;
}

function lines(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((line): line is string => typeof line === 'string')
    .map((line) => oneLine(withoutAddresses(line), LINE_CHARS))
    .filter((line) => line !== '' && !isPlaceholder(line))
    .slice(0, LINES_MAX);
}
