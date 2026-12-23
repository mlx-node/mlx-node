/**
 * The notes, the said rows and the sessions of Personal in memory, for the parts that read and write them, with an
 * asker that answers from a list. Forget hides the rows of a note as the real store does.
 */

import type {
  Asker,
  AskInput,
  AskResult,
  AskWhy,
  JobRow,
  NewNote,
  NewRun,
  PersonalStore,
  RunEnd,
  SaidRow,
  SessionRow,
} from '../../src/personal/ports.js';
import type { NoteChange, PersonalNote, PersonalRun } from '../../src/personal/types.js';

type Used = Pick<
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
  | 'currentSession'
  | 'session'
  | 'sessions'
  | 'setHandover'
  | 'claimRun'
  | 'startRun'
  | 'finishRun'
>;

export class NotesFake implements Used {
  readonly rows: SaidRow[] = [];
  readonly live: PersonalNote[] = [];
  readonly changes: NoteChange[] = [];
  readonly values = new Map<string, string>();
  readonly runs: Array<NewRun & Partial<RunEnd> & { id: string }> = [];
  readonly work: JobRow[] = [];
  open: SessionRow | null = null;
  /** The sessions before it, oldest first. */
  readonly past: SessionRow[] = [];

  constructor(readonly clock: { now: number }) {}

  // ---- What a test sets --------------------------------------------------------------------------------------------

  begin(sessionId: string): SessionRow {
    const { now } = this.clock;
    if (this.open !== null) this.past.push(this.open);
    this.open = {
      sessionId,
      startedAt: now,
      endedAt: null,
      why: 'first',
      closedFiles: [],
      lastAt: now,
      noteIds: [],
      web: true,
      handover: null,
      handoverSeq: null,
    };
    return this.open;
  }

  say(who: 'user' | 'agent', text: string, about: string | null = null): SaidRow {
    const session = this.open ?? this.begin('s-1');
    const at = this.clock.now;
    session.lastAt = at;
    const row = { seq: this.rows.length + 1, sessionId: session.sessionId, who, at, text, about, hidden: false };
    this.rows.push(row);
    return row;
  }

  have(note: Partial<NewNote> & { text: string }, by: PersonalNote['by'] = 'writer'): PersonalNote {
    const full = { kind: 'fact', quote: note.text, sessionId: null, expiresAt: null, ...note } as const;
    return this.addNote(full, by).note;
  }

  /** A job that the agent made now, or changed when it is there. */
  makes(job: Pick<JobRow, 'title'> & Partial<JobRow>): void {
    const old = this.work.find((row) => row.id === job.id);
    if (old !== undefined) Object.assign(old, job, { updatedAt: this.clock.now });
    else {
      const made = { task: '', tellWhen: '', quote: null, updatedAt: this.clock.now, id: `j_${this.work.length + 1}` };
      this.work.push({ ...made, ...job } as JobRow);
    }
  }

  // ---- The port ----------------------------------------------------------------------------------------------------

  said({ sessionId, after = 0, limit, last, hidden }: Parameters<PersonalStore['said']>[0]): SaidRow[] {
    const found = this.rows.filter(
      (row) => row.seq > after && (sessionId === undefined || row.sessionId === sessionId) && (hidden || !row.hidden),
    );
    return last ? found.slice(-limit) : found.slice(0, limit);
  }

  notes(): PersonalNote[] {
    return this.live.map((note) => ({ ...note }));
  }

  note(id: string): PersonalNote | null {
    const note = this.live.find((row) => row.id === id);
    return note === undefined ? null : { ...note };
  }

  searchNotes(query: string, max: number): PersonalNote[] {
    const words = query.toLowerCase().match(/\p{L}{4,}/gu) ?? [];
    return this.notes()
      .filter((note) => words.some((word) => note.text.toLowerCase().includes(word)))
      .slice(0, max);
  }

  addNote(note: NewNote, by: PersonalNote['by'], batch?: string): { note: PersonalNote; change: NoteChange } {
    const { now } = this.clock;
    const made: PersonalNote = {
      ...note,
      pinned: note.pinned ?? false,
      id: `n_${this.changes.length + 1}`,
      by,
      createdAt: now,
      updatedAt: now,
      inPrompt: false,
    };
    this.live.push(made);
    return { note: { ...made }, change: this.changed(made, 'add', by, null, batch) };
  }

  editNote(
    id: string,
    patch: Parameters<PersonalStore['editNote']>[1],
    by: PersonalNote['by'],
    batch?: string,
  ): { note: PersonalNote; change: NoteChange } | null {
    const note = this.live.find((row) => row.id === id);
    if (note === undefined) return null;
    const before = note.text;
    Object.assign(note, patch, { by, updatedAt: this.clock.now });
    return { note: { ...note }, change: this.changed(note, 'edit', by, before, batch) };
  }

  endNote(id: string, by: PersonalNote['by'], batch?: string, op: 'end' | 'merge' = 'end'): NoteChange | null {
    const at = this.live.findIndex((row) => row.id === id);
    if (at === -1) return null;
    const [note] = this.live.splice(at, 1);
    return this.changed(note, op, by, null, batch);
  }

  /** Takes the note away. The rows that hold its words are for the test to hide. */
  forgetNote(id: string, by: PersonalNote['by']): NoteChange | null {
    const at = this.live.findIndex((row) => row.id === id);
    return at === -1 ? null : this.changed(this.live.splice(at, 1)[0], 'forget', by, null, undefined);
  }

  noteChanges({ limit, since = 0 }: Parameters<PersonalStore['noteChanges']>[0]): NoteChange[] {
    return this.changes
      .filter((change) => change.at >= since)
      .reverse()
      .slice(0, limit);
  }

  jobs(): JobRow[] {
    return this.work.map((job) => ({ ...job }));
  }

  meta(key: string): string | null {
    return this.values.get(key) ?? null;
  }

  setMeta(key: string, value: string | null): void {
    if (value === null) this.values.delete(key);
    else this.values.set(key, value);
  }

  currentSession(): SessionRow | null {
    return this.open === null ? null : { ...this.open };
  }

  session(id: string): SessionRow | null {
    return this.open?.sessionId === id ? { ...this.open } : null;
  }

  /** Newest first, before the session `before`. */
  sessions(limit: number, before?: string): SessionRow[] {
    const all = [...this.past, ...(this.open === null ? [] : [this.open])].reverse();
    const from = before === undefined ? 0 : all.findIndex((row) => row.sessionId === before) + 1;
    return all.slice(from, from + limit).map((row) => ({ ...row }));
  }

  setHandover(id: string, text: string | null, upTo: number): void {
    if (this.open?.sessionId === id) Object.assign(this.open, { handover: text, handoverSeq: upTo });
  }

  claimRun(run: NewRun): PersonalRun {
    const id = `r_${this.runs.length + 1}`;
    this.runs.push({ ...run, id });
    return { id } as PersonalRun;
  }

  startRun(): void {}

  finishRun(id: string, end: RunEnd): null {
    Object.assign(
      this.runs.find((run) => run.id === id)!,
      end,
    );
    return null;
  }

  private changed(
    note: PersonalNote,
    op: NoteChange['op'],
    by: PersonalNote['by'],
    before: string | null,
    batch: string | undefined,
  ): NoteChange {
    const change = {
      id: this.changes.length + 1,
      noteId: note.id,
      at: this.clock.now,
      by,
      op,
      text: note.text,
      before,
      batch: batch ?? null,
      undone: false,
    };
    this.changes.push(change);
    return change;
  }
}

/** One answer of the model: the object it writes, or why there is none. `during` runs while the model reads. */
export type Answer = { json: Record<string, unknown>; during?: () => void } | { why: AskWhy };

export class AskerFake implements Asker {
  readonly asked: Array<AskInput<unknown>> = [];

  constructor(private readonly answers: Array<Answer | ((input: AskInput<unknown>) => Answer)>) {}

  async ask<T>(input: AskInput<T>): Promise<AskResult<T>> {
    this.asked.push(input);
    const next = this.answers.shift() ?? { why: 'engine' as const };
    const answer = typeof next === 'function' ? next(input) : next;
    await Promise.resolve();
    if ('why' in answer) return { ok: false, why: answer.why };
    answer.during?.();
    const value = input.read(answer.json);
    return value === null ? { ok: false, why: 'not-json' } : { ok: true, value, model: 'qwen3.6-27b' };
  }
}
