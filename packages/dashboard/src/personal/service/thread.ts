/**
 * The one conversation as a chain of agent sessions: which session a message goes to, when a new one starts and what it
 * takes over, what was said in it, and which words of it the user typed.
 */

import { ApiError } from '../../api/errors.js';
import { typedWords } from '../../chat/typed-words.js';
import { CONTINUE_PROMPT, type TurnOutcome } from '../../chat/types.js';
import { capChars } from '../../chat/web/normalize.js';
import { repeatsNote } from '../evidence.js';
import { noteAfter } from '../handover.js';
import { asksForReminder, asksToRemember } from '../intent-words.js';
import { isMarked, mark } from '../marks.js';
import { type AboutUserInput, aboutPart, type EarlierInput, earlierPart } from '../now-block.js';
import type { PersonalApi, SaidRow, SessionRow, ThreadEvents, ThreadPrompt } from '../ports.js';
import type { NoteChange, PersonalNote, PersonalState, ThreadPart } from '../types.js';
import { isOtherDay } from '../zone-time.js';
import { keyOf, NO_SOURCES, type PersonalCore, type Room } from './core.js';
import type { EngineDesk } from './engine.js';
import { type Subject, subjectOf, subjectWords } from './subject.js';

const MINUTE_MS = 60_000;
/** The next message of the queue goes to the agent within this time after an answer. */
const QUEUE_GAP_MS = 20_000;
const FULL_PAUSE_MS = 10 * MINUTE_MS;
const FULL_TOKENS = 48_000;
/** As many messages as a session is asked for: the now block takes the last dozen rows, the tools look at them all. */
const TYPED_ROWS = 400;
const EARLIER_ROWS = 12;
const CHANGES_MAX = 1_000;
const LATER_MAX = 10_000;
const FILES_KEY = 'thread.files';
const GOT_KEY = 'thread.got';
const NOTE_READ_MS = 7 * 86_400_000;
/** The last session that ended without a note of the user in it. */
const NO_NOTES_KEY = 'thread.no-notes';
/** The accounts that the live session was made with servers for. */
const SOURCES_KEY = 'thread.sources';
/** The session that began with words of a part that the user deleted since. */
const PART_GONE_KEY = 'thread.part-gone';
const FILES_MAX = 10;
const NOT_SET_CHARS = 2_000;

/** The user or the app stopped the answer: that nothing was set is no news. */
const STOPS: ReadonlySet<TurnOutcome> = new Set<TurnOutcome>(['cancelled', 'interrupted']);

type Why = ThreadPart['why'];

/** The newest change of any note when the agent got this one, and whether the notes stayed on this computer then. */
interface Got {
  change: number;
  isAway: boolean;
}

/** What the app knows of the live session beside its rows. */
interface Talk {
  sessionId: string;
  /** The typed words of each message, oldest first. */
  typed: string[];
  /** Notes the agent read after its start, in a search or the now block, or saved itself. */
  got: Map<string, Got>;
  /** The typed words of the message that is answered now. */
  asked: string | null;
  /** The answer made or changed a record. */
  made: boolean;
}

export class ThreadDesk {
  readonly events: ThreadEvents = {
    sent: (input) => this.sent(input),
    answered: (input) => this.answered(input),
    moved: () => {
      this.core.moved();
      this.engine.freed();
    },
  };
  /** The last answer set nothing, though the user asked for it. */
  notSet: PersonalState['notSet'] = null;
  /** The message was answered with a message of the user. */
  onReply: (subject: Extract<Subject, { type: 'message' }>, typed: string, prompt: ThreadPrompt, at: number) => void =
    () => undefined;
  private talk: Talk | null = null;
  /** When the last answer ended. */
  private endedAt = 0;
  /** One send at a time picks the session. */
  private tail: Promise<unknown> = Promise.resolve();
  private waiting = 0;

  constructor(
    private readonly core: PersonalCore,
    private readonly engine: EngineDesk,
  ) {}

  // ---- What is live ----------------------------------------------------------------------------------------------

  liveId(): string | null {
    return this.core.room?.store.currentSession()?.sessionId ?? null;
  }

  /** The engine works for the user, or is about to. A queue that waits for a press is no work: it can wait for days. */
  isBusy(): boolean {
    if (this.waiting > 0) return true;
    const id = this.liveId();
    if (id === null) return false;
    const { thread } = this.core.deps;
    if (thread.turn(id) !== null) return true;
    return Math.abs(this.core.now() - this.endedAt) < QUEUE_GAP_MS && thread.busy(id);
  }

  turn(): PersonalState['now']['turn'] {
    const id = this.liveId();
    const turn = id === null ? null : this.core.deps.thread.turn(id);
    return id === null || turn === null ? null : { conversationId: id, startedAt: turn.startedAt };
  }

  /** The user's typed words of the live session, the newest message last; null for any other session. */
  typed(sessionId: string): readonly string[] | null {
    return this.talkOf(sessionId)?.typed ?? null;
  }

  /** The agent of the thread reads these notes now, or saved them. */
  gotNotes(ids: readonly string[]): void {
    const id = this.liveId();
    const talk = id === null ? null : this.talkOf(id);
    if (talk === null || ids.length === 0) return;
    const store = this.core.store();
    const change = store.noteChanges({ limit: 1 })[0]?.id ?? 0;
    const isAway = this.core.notesStay();
    for (const note of ids) talk.got.set(note, { change, isAway: isAway && (talk.got.get(note)?.isAway ?? true) });
    store.setMeta(GOT_KEY, JSON.stringify([talk.sessionId, [...talk.got]]));
  }

  /**
   * The session holds text of somebody else: a page, a file, a pasted part, or words of the app that quote one. It stays
   * before the model, so this is true until the session ends, also after a restart. The next session begins with the
   * last answers of this one, which can quote it, so it is true there too. After that it is true where the words still
   * come along in a hand-over note, which goes on from the note before it: for a week at most.
   */
  hasRead(sessionId: string): boolean {
    if (this.didRead(sessionId)) return true;
    const store = this.core.store();
    const before = store.sessions(1, sessionId)[0];
    if (before === undefined) return false;
    if (this.didRead(before.sessionId)) return true;
    const note = noteAfter(store, before, this.core.now());
    return note !== null && this.core.now() - note.lastAt < NOTE_READ_MS && this.hasRead(note.sessionId);
  }

  /** Such a text came in this session itself. */
  didRead(sessionId: string): boolean {
    return isMarked(this.core.store(), 'thread.read', sessionId) || this.core.deps.thread.hasRead(sessionId);
  }

  markRead(sessionId: string): void {
    mark(this.core.store(), 'thread.read', sessionId);
  }

  /**
   * The session holds text of the user's accounts, until it ends and also after a restart. Then only words that the user
   * typed go to the web, and the next session gets nothing else of it.
   */
  isSealed(sessionId: string): boolean {
    return isMarked(this.core.store(), 'thread.sealed', sessionId);
  }

  /** Before such a text goes out. False: the store did not take it, so the text stays here. */
  seal(sessionId: string): boolean {
    return this.core.attempt('seal', () => {
      mark(this.core.store(), 'thread.sealed', sessionId);
      this.markRead(sessionId);
    });
  }

  /** What the host saw in the session is known after it has gone too: an earlier talk can be found years later. */
  private keepRead(sessionId: string): void {
    if (this.core.deps.thread.hasRead(sessionId)) this.markRead(sessionId);
  }

  /** A tool of the thread made or changed a record. */
  madeRecord(): void {
    if (this.talk !== null) this.talk.made = true;
    this.clearNotSet();
  }

  /** A note counts as the record too, also when the memory writer made it later. */
  noteMade(): void {
    const { notSet } = this;
    if (notSet !== null && this.core.store().noteChanges({ limit: 1, since: notSet.at }).length > 0) this.clearNotSet();
  }

  clearNotSet(): void {
    if (this.notSet === null) return;
    this.notSet = null;
    this.core.moved();
  }

  /** What was said is deleted. */
  forget(): void {
    this.talk = null;
    this.notSet = null;
    for (const key of [FILES_KEY, GOT_KEY]) this.core.room?.store.setMeta(key, null);
  }

  /** From memory, and after a restart from the rows. */
  private talkOf(sessionId: string): Talk | null {
    if (this.talk?.sessionId === sessionId) return this.talk;
    const store = this.core.room?.store;
    if (store?.currentSession()?.sessionId !== sessionId) return null;
    const rows = store.said({ sessionId, limit: TYPED_ROWS, last: true, hidden: true });
    const typed = rows.filter((row) => row.who === 'user').map((row) => row.text);
    this.talk = {
      sessionId,
      typed,
      got: new Map(this.keptFor<[string, Got]>(GOT_KEY, sessionId)),
      asked: null,
      made: false,
    };
    return this.talk;
  }

  /** What the store keeps of one session beside its rows, as `[session, items]`. Empty for another session. */
  private keptFor<T>(key: string, sessionId: string): T[] {
    const [id, items] = JSON.parse(this.core.store().meta(key) ?? '[]') as [string?, T[]?];
    return id === sessionId ? (items ?? []) : [];
  }

  // ---- Sending ---------------------------------------------------------------------------------------------------

  async prompt(input: ThreadPrompt, peer: boolean): ReturnType<PersonalApi['prompt']> {
    this.core.live();
    this.engine.sends();
    return this.alone(() => this.send(input, peer));
  }

  /** After the sends before it. */
  private alone<T>(work: () => Promise<T>): Promise<T> {
    this.waiting += 1;
    const done = this.tail.then(work).finally(() => {
      this.waiting -= 1;
      this.core.moved();
      this.engine.freed();
    });
    this.tail = done.catch(() => undefined);
    return done;
  }

  /** The sends under way have ended. */
  async settled(): Promise<void> {
    await this.tail;
  }

  private async send(input: ThreadPrompt, peer: boolean): ReturnType<PersonalApi['prompt']> {
    const { store } = this.atWork();
    const { thread } = this.core.deps;
    const live = store.currentSession();
    const why = this.whyNew(live, input.text === CONTINUE_PROMPT);
    const id = live === null || why !== null ? await this.open(why ?? 'first', peer) : live.sessionId;
    const ask = async (to: string): ReturnType<PersonalApi['prompt']> => ({
      conversationId: to,
      reply: await thread.prompt(to, input, this.core.modelId(), peer),
    });
    try {
      return await ask(id);
    } catch (error) {
      if (!(await this.isGone(id, error))) throw error;
    }
    return ask(await this.replace(id, peer));
  }

  private atWork(): Room {
    const room = this.core.live();
    if (!this.core.isAtWork) throw ApiError.unavailable('Personal is starting again. Send your message once more.');
    return room;
  }

  /** The files of the session are not there, and not only a part of the message. */
  private async isGone(sessionId: string, error: unknown): Promise<boolean> {
    if (!isNotFound(error)) return false;
    return this.core.deps.thread.entries(sessionId).then(() => false, isNotFound);
  }

  private replace(sessionId: string, peer: boolean): Promise<string> {
    const { store } = this.atWork();
    const session = store.session(sessionId);
    const isEmpty = store.said({ sessionId, limit: 1, hidden: true }).length === 0;
    // The agent keeps no session before its first message: after a restart it is gone, and nobody saw it.
    if (isEmpty) store.dropSession(sessionId);
    return this.open(isEmpty && session !== null ? session.why : 'full', peer);
  }

  // ---- A new session ---------------------------------------------------------------------------------------------

  /** `goesOn`: the message lets an answer that was too long go on, so it stays with that answer the next day too. */
  private whyNew(live: SessionRow | null, goesOn: boolean): Why | null {
    if (live === null) return this.core.store().sessions(1).length === 0 ? 'first' : 'forgot';
    if (this.core.deps.thread.busy(live.sessionId)) return null;
    const { now, zone } = this.core.clock();
    if (!goesOn && isOtherDay(live.lastAt, now, zone)) return 'day';
    if (this.hasForgotten(live) || (this.core.notesStay() && this.staysHere(live))) return 'forgot';
    if (this.core.store().meta(PART_GONE_KEY) === live.sessionId) return 'forgot';
    if ((this.core.deps.webRules() !== null) !== live.web) return 'web';
    if (this.hasOtherSources(live.sessionId)) return 'web';
    return !goesOn && this.isFull(live) ? 'full' : null;
  }

  /**
   * The accounts of the user are others than the ones it has servers for. While new sessions start without them nothing
   * is compared: else one slow start would end this one now, and the one after it when they are back. What the user
   * turned off meanwhile is closed already, as its key is gone.
   */
  private hasOtherSources(sessionId: string): boolean {
    if (this.core.isWithoutSources() && !this.core.notesStay()) return false;
    const has = this.core.deps.thread.accounts(sessionId);
    return this.core.isOtherSources(
      has === null ? (this.keptFor<string>(SOURCES_KEY, sessionId)[0] ?? NO_SOURCES) : keyOf(has),
    );
  }

  private isFull({ sessionId, lastAt }: SessionRow): boolean {
    const held = this.core.deps.thread.context(sessionId);
    if (held === null) return false;
    const { used, window } = held;
    if (used >= window * 0.75) return true;
    return (used > window / 2 || used > FULL_TOKENS) && this.core.now() - lastAt > FULL_PAUSE_MS;
  }

  /**
   * With the engine on another computer the whole session would go there, and its notes with it. What was saved while
   * the engine was there already is known to it.
   */
  private hasNotes({ sessionId, noteIds }: SessionRow): boolean {
    return noteIds.length > 0 || [...(this.talkOf(sessionId)?.got.values() ?? [])].some(({ isAway }) => !isAway);
  }

  /** It holds what may not go to an engine on another computer: notes, or text of the user's accounts. */
  staysHere(session: SessionRow): boolean {
    return this.isSealed(session.sessionId) || this.hasNotes(session);
  }

  /** The person forgot or changed a note after the agent read it here. */
  private hasForgotten({ sessionId, startedAt, noteIds }: SessionRow): boolean {
    const store = this.core.store();
    const read = new Map(noteIds.map((id) => [id, 0]));
    for (const [id, { change }] of this.talkOf(sessionId)?.got ?? []) read.set(id, change);
    const byNote = new Map<string, NoteChange[]>();
    // Newest first, so each note's list ends with its oldest change.
    const all = store.noteChanges({ limit: CHANGES_MAX, since: startedAt });
    for (const change of all) {
      const after = read.get(change.noteId);
      if (after === undefined || change.id <= after) continue;
      byNote.set(change.noteId, [...(byNote.get(change.noteId) ?? []), change]);
    }
    return [...byNote].some(([id, changes]) => isForgotten(changes, store.note(id))) || hasUnlearned(all);
  }

  /** The one before it ends only when the new one is there, so a failure leaves the thread as it was. */
  private async open(why: Why, peer: boolean): Promise<string> {
    const room = this.atWork();
    const { store } = room;
    const { deps } = this.core;
    const before = store.sessions(1)[0] ?? null;
    const web = deps.webRules() !== null;
    if (before?.endedAt === null) store.setMeta(NO_NOTES_KEY, this.staysHere(before) ? null : before.sessionId);
    const files = before === null ? [] : this.keptFor<string>(FILES_KEY, before.sessionId);
    const earlier = before === null ? null : earlierPart(this.earlier(before, files), this.core.zone());
    const { conversationId } = await deps.thread.create({
      modelId: this.core.modelId(),
      thinking: 'low',
      addresses: earlier?.addresses ?? [],
      ...(peer ? { peer: true } : {}),
    });
    if (!this.core.isAtWork || this.core.room !== room) {
      void this.core.attemptWait('session', () => deps.thread.remove([conversationId]));
      this.atWork();
    }
    store.openSession({
      sessionId: conversationId,
      startedAt: this.core.now(),
      why,
      closedFiles: files,
      noteIds: aboutPart(this.aboutUser(), this.core.clock()).noteIds,
      web,
    });
    // Only the host knows what it got: a sign-in can become known, or a server fail, while the session starts.
    const got = deps.thread.accounts(conversationId);
    store.setMeta(SOURCES_KEY, JSON.stringify([conversationId, [got === null ? this.core.sourcesKey() : keyOf(got)]]));
    this.talk = null;
    if (before?.endedAt === null) void this.core.attemptWait('session', () => deps.thread.close(before.sessionId));
    return conversationId;
  }

  aboutUser(): AboutUserInput {
    return { settings: this.core.settings(), notes: this.core.notesStay() ? null : this.core.store().notes() };
  }

  /** What a session takes over from the one before it. */
  earlierOf(session: SessionRow): EarlierInput | null {
    const before = this.core.store().sessions(1, session.sessionId)[0];
    return before === undefined ? null : this.earlier(before, session.closedFiles);
  }

  private earlier(session: SessionRow, closedFiles: readonly string[]): EarlierInput {
    const { sessionId, lastAt } = session;
    const store = this.core.store();
    const isSealed = this.isSealed(sessionId);
    const rows = store.said({ sessionId, limit: EARLIER_ROWS, last: true });
    // The answers of a session that read an account can quote it, so they stay behind with the seal.
    const said = isSealed ? rows.filter((row) => row.who === 'user') : rows;
    const isAway = this.core.notesStay();
    // A hand-over note is written on this computer, out of answers that can hold notes of the user.
    const note = isAway ? null : noteAfter(store, session, this.core.now());
    return {
      handover: note?.handover ?? null,
      handoverAt: note === null || note.sessionId === sessionId ? null : note.lastAt,
      said: isAway ? this.withoutNotes(sessionId, said) : said,
      endedAt: lastAt,
      closedFiles,
      addresses: this.core.deps.thread.addresses(sessionId),
    };
  }

  /** What may go to an engine on another computer: of a session with notes only what the user typed beside them. */
  private withoutNotes(sessionId: string, said: SaidRow[]): SaidRow[] {
    const store = this.core.store();
    if (store.meta(NO_NOTES_KEY) === sessionId) return said;
    const notes = store.notes();
    return said.filter((row) => row.who === 'user' && !repeatsNote(row.text, notes));
  }

  private keepFiles(sessionId: string, { attachments = [] }: ThreadPrompt): void {
    if (attachments.length === 0) return;
    const names = attachments.map((file) => ('name' in file ? file.name : 'A picture'));
    const files = [...new Set([...this.keptFor<string>(FILES_KEY, sessionId), ...names])].slice(-FILES_MAX);
    this.core.store().setMeta(FILES_KEY, JSON.stringify([sessionId, files]));
  }

  // ---- What the chat service tells -------------------------------------------------------------------------------

  private liveTalk(sessionId: string): Talk | null {
    return this.core.room === null ? null : this.talkOf(sessionId);
  }

  private sent({ conversationId, prompt, at }: Parameters<ThreadEvents['sent']>[0]): void {
    const talk = this.liveTalk(conversationId);
    if (talk === null) return;
    // It may come from the queue, long after it was typed.
    this.engine.makeRoom();
    const store = this.core.store();
    const typed = typedWords(prompt);
    talk.typed.push(typed);
    talk.asked = typed;
    talk.made = false;
    this.notSet = null;
    const subject = subjectOf(store, prompt.about);
    store.touchSession(conversationId, at);
    store.addSaid({
      sessionId: conversationId,
      who: 'user',
      at,
      text: typed,
      about: subject === null ? null : subjectWords(subject),
    });
    this.keepFiles(conversationId, prompt);
    this.keepRead(conversationId);
    if (subject?.type === 'message') this.onReply(subject, typed, prompt, at);
    this.core.moved();
  }

  private answered({ conversationId, text, outcome, at }: Parameters<ThreadEvents['answered']>[0]): void {
    const talk = this.liveTalk(conversationId);
    if (talk === null) return;
    this.endedAt = this.core.now();
    const store = this.core.store();
    store.touchSession(conversationId, at);
    this.keepRead(conversationId);
    if (text.trim() !== '') store.addSaid({ sessionId: conversationId, who: 'agent', at, text, about: null });
    const { asked, made } = talk;
    talk.asked = null;
    const wish = STOPS.has(outcome) || made || asked === null ? null : wishOf(asked);
    if (asked !== null && wish !== null) {
      this.notSet = { sessionId: conversationId, text: capChars(asked, NOT_SET_CHARS), at, wish };
    }
    this.core.moved();
  }

  // ---- Deleting --------------------------------------------------------------------------------------------------

  async deletePart(id: string): Promise<void> {
    await this.alone(async () => {
      const store = this.core.live().store;
      const session = store.session(id);
      if (session === null) throw ApiError.notFound('This part of the conversation is gone.');
      const { thread } = this.core.deps;
      if (session.endedAt === null) {
        if (thread.turn(id) !== null) {
          throw ApiError.conflict(
            'Personal answers in this part now. Stop it first, then delete it.',
            'conversation-busy',
          );
        }
        this.forget();
      }
      this.dropWordsOf(session);
      store.dropSession(id);
      // The row is gone; files that stay now go with the daily work of the clock.
      await this.core.attemptWait('session', () => thread.remove([id]));
    });
  }

  /** What later sessions took over of a part that is deleted now: their notes, and the first block of the live one. */
  private dropWordsOf(part: SessionRow): void {
    const { store } = this.core.live();
    const live = store.currentSession();
    if (live !== null && live.sessionId !== part.sessionId && this.beganWith(live, part)) {
      // A message that waits still goes to it. The next one after the answer begins a new session.
      store.setMeta(PART_GONE_KEY, live.sessionId);
    }
    for (const later of store.sessions(LATER_MAX)) {
      if (later.sessionId === part.sessionId) return;
      if (later.handover !== null) store.setHandover(later.sessionId, null, 0);
    }
  }

  /** Its last messages come from the part right before it. A hand-over note can go on from any part before the note. */
  private beganWith(live: SessionRow, part: SessionRow): boolean {
    const { store } = this.core.live();
    const before = store.sessions(1, live.sessionId)[0];
    if (before === undefined) return false;
    if (before.sessionId === part.sessionId) return true;
    const note = noteAfter(store, before, live.startedAt);
    return note !== null && part.startedAt <= note.startedAt;
  }
}

/** The person forgot a note that the memory writer made since the session began: its words were typed in this chat. */
function hasUnlearned(changes: readonly NoteChange[]): boolean {
  const learned = new Set(changes.filter((change) => change.by === 'writer').map((change) => change.noteId));
  return changes.some(
    ({ by, op, undone, noteId }) => by === 'person' && op === 'forget' && !undone && learned.has(noteId),
  );
}

/** The record that the words ask for. "Remind me to remember my keys" is a reminder. */
function wishOf(typed: string): 'reminder' | 'note' | null {
  if (asksForReminder(typed)) return 'reminder';
  return asksToRemember(typed) ? 'note' : null;
}

/** `changes` of one note after the agent read it, newest first. An edit that was taken back is none. */
function isForgotten(changes: readonly NoteChange[], note: PersonalNote | null): boolean {
  if (!changes.some((change) => change.by === 'person')) return false;
  if (note === null) return changes.some((change) => change.op === 'forget' && !change.undone);
  const first = changes.at(-1)!;
  return note.text !== (first.before ?? first.text);
}

function isNotFound(error: unknown): boolean {
  return error instanceof ApiError && error.code === 'E_NOT_FOUND';
}
