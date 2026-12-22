/** What Personal knows about the user, each change of it, and Undo. */

import type { NotePatch, PersonalStore } from '../ports.js';
import type { NoteAuthor, NoteChange, NoteKind, PersonalNote } from '../types.js';
import { foldWords, hasAll, rankTexts, wantedOf } from '../word-search.js';
import { type Database, flag, idOf, json, ms, numberOf, parsed, rows } from './database.js';
import type { Forgetting, LostHandover } from './forget.js';
import { notesInPrompt } from './thread.js';

export type NoteStore = Pick<
  PersonalStore,
  | 'notes'
  | 'note'
  | 'addNote'
  | 'editNote'
  | 'forgetNote'
  | 'endNote'
  | 'searchNotes'
  | 'usedNotes'
  | 'noteChanges'
  | 'undoChange'
  | 'undoBatch'
>;

interface NoteData {
  n: number;
  kind: NoteKind;
  text: string;
  quote: string | null;
  by: NoteAuthor;
  session_id: string | null;
  created_at: number;
  updated_at: number;
  expires_at: number | null;
  pinned: number;
}

/** What an edit may change, so what its Undo puts back. */
type Content = Pick<NoteData, 'kind' | 'text' | 'quote' | 'by' | 'session_id' | 'updated_at' | 'expires_at' | 'pinned'>;

export interface ChangeData {
  id: number;
  note: number;
  at: number;
  by: NoteAuthor;
  op: NoteChange['op'];
  text: string;
  before: string | null;
  was: string | null;
  batch: string | null;
  undoes: number | null;
  undone: number;
  /** What the note is now: `live`, or why it is gone. Null: nothing of it is left. */
  note_is: 'live' | 'forgot' | 'ended' | null;
  /** A later change of the note is in the way, unless it was taken back too. */
  stale: number;
}

interface NewChange {
  note: number;
  by: NoteAuthor;
  op: NoteChange['op'];
  text: string;
  before?: string;
  was?: unknown;
  batch?: string;
  undoes?: number;
}

const NOTE = 'SELECT n, kind, text, quote, by, session_id, created_at, updated_at, expires_at, pinned FROM notes';
/** The order the agent gets them in: rules, the newest first, then pinned ones, then the others by their last use. */
const PROMPT_ORDER = `ORDER BY kind <> 'rule', pinned DESC,
  CASE WHEN kind = 'rule' THEN updated_at ELSE max(updated_at, coalesce(used_at, 0)) END DESC, n DESC`;
export const CHANGE = `SELECT id, note, at, by, op, text, before, was, batch, undoes, undone,
  (SELECT coalesce(notes.gone, 'live') FROM notes WHERE notes.n = note_changes.note) AS note_is,
  EXISTS (SELECT 1 FROM note_changes AS later WHERE later.note = note_changes.note AND later.id > note_changes.id
    AND later.undone = 0 AND (later.undoes IS NULL OR later.undoes < note_changes.id)) AS stale FROM note_changes`;

/** Undo of a change works now. A note that is gone comes back only by the change that took it away. */
function mayUndo({ op, undone, note_is, stale }: ChangeData): boolean {
  if (undone === 1 || note_is === null || stale === 1) return false;
  return (op === 'forget' || op === 'end') === (note_is !== 'live');
}

export function toChange(row: ChangeData): NoteChange {
  return {
    id: row.id,
    noteId: idOf('n', row.note),
    at: row.at,
    by: row.by,
    op: row.op,
    text: row.text,
    before: row.before,
    batch: row.batch,
    undone: row.undone === 1,
    canUndo: mayUndo(row),
  };
}

function toNote(row: NoteData, inPrompt: ReadonlySet<string>): PersonalNote {
  const id = idOf('n', row.n);
  return {
    id,
    kind: row.kind,
    text: row.text,
    quote: row.quote,
    by: row.by,
    sessionId: row.session_id,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    expiresAt: row.expires_at,
    pinned: row.pinned === 1,
    inPrompt: inPrompt.has(id),
  };
}

function contentOf(row: NoteData): Content {
  const { kind, text, quote, by, session_id, updated_at, expires_at, pinned } = row;
  return { kind, text, quote, by, session_id, updated_at, expires_at, pinned };
}

/** The folded words of the live notes, by number: to fold 2,000 notes takes longer than to search them. */
class FoldedNotes {
  #known = new Map<number, { source: string; words: string }>();

  /** `all`: every live note. What is gone does not stay in memory. */
  of(all: readonly NoteData[]): string[] {
    const next = new Map<number, { source: string; words: string }>();
    for (const row of all) {
      const source = `${row.text}\n${row.quote ?? ''}`;
      const known = this.#known.get(row.n);
      next.set(row.n, known?.source === source ? known : { source, words: foldWords(source) });
    }
    this.#known = next;
    return [...next.values()].map((note) => note.words);
  }
}

export function noteStore(db: Database, forgetting: Forgetting): NoteStore {
  const folded = new FoldedNotes();
  const live = (n: number): NoteData | null => db.one<NoteData>(`${NOTE} WHERE n = ? AND gone IS NULL`, n);
  const change = (id: number): ChangeData | null => db.one<ChangeData>(`${CHANGE} WHERE id = ?`, id);
  const wire = (n: number): PersonalNote => toNote(live(n)!, notesInPrompt(db));

  function record(input: NewChange): NoteChange {
    const id = db.insert(
      'INSERT INTO note_changes (note, at, by, op, text, before, was, batch, undoes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
      input.note,
      db.now(),
      input.by,
      input.op,
      input.text,
      input.before ?? null,
      input.was === undefined ? null : json(input.was),
      input.batch ?? null,
      input.undoes ?? null,
    );
    db.moves('notes', 'activity');
    return toChange(change(id)!);
  }

  function put(n: number, to: Content): void {
    db.run(
      `UPDATE notes SET kind = ?, text = ?, quote = ?, by = ?, session_id = (SELECT id FROM sessions WHERE id = ?),
        updated_at = ?, expires_at = ?, pinned = ? WHERE n = ?`,
      to.kind,
      to.text,
      to.quote,
      to.by,
      to.session_id,
      to.updated_at,
      to.expires_at,
      to.pinned,
      n,
    );
  }

  /** Null: nothing in the patch differs. */
  function patched(row: NoteData, patch: NotePatch, by: NoteAuthor): Content | null {
    const to = contentOf(row);
    if (patch.kind !== undefined) to.kind = patch.kind;
    if (patch.text !== undefined) to.text = patch.text;
    if (patch.quote !== undefined) to.quote = patch.quote;
    if (patch.expiresAt !== undefined) to.expires_at = ms(patch.expiresAt);
    const sameWords = json(to) === json(contentOf(row));
    if (patch.pinned !== undefined) to.pinned = flag(patch.pinned);
    if (sameWords) return to.pinned === row.pinned ? null : to;
    // A pin is no new knowledge: only new words make the note new. A tidy puts the user's words together, no more.
    to.updated_at = db.now();
    if (by !== 'tidy') to.by = by;
    if (to.quote !== row.quote && to.quote !== null && by !== 'person' && by !== 'tidy') {
      to.session_id = newestSession() ?? to.session_id;
    }
    return to;
  }

  /** The agent and the writer quote what the user typed in the session that is open now. */
  function newestSession(): string | null {
    return db.one<{ id: string }>('SELECT id FROM sessions ORDER BY n DESC LIMIT 1')?.id ?? null;
  }

  function forget(
    row: NoteData,
    by: NoteAuthor,
    more: { batch?: string; undoes?: number },
    asked: readonly number[] = [],
  ): NoteChange {
    db.run(`UPDATE notes SET gone = 'forgot', gone_at = ? WHERE n = ?`, db.now(), row.n);
    const words = forgetting.wordsOf(row.n);
    const seqs = [...new Set([...forgetting.rowsOf(words), ...asked])].sort((a, b) => a - b);
    const was = forgetting.takeHandovers(seqs, words);
    const made = record({ note: row.n, by, op: 'forget', text: row.text, was, ...more });
    forgetting.hide(seqs, made.id);
    return made;
  }

  /** The note as it was before it was forgotten or ended. */
  function bringBack(row: ChangeData): void {
    db.run('UPDATE notes SET gone = NULL, gone_at = NULL WHERE n = ?', row.note);
    if (row.op === 'forget') {
      forgetting.show(row.id);
      for (const note of parsed<LostHandover[]>(row.was ?? '[]')) {
        db.run(
          'UPDATE sessions SET handover = ?, handover_seq = ? WHERE id = ? AND handover IS NULL',
          note.text,
          note.seq,
          note.id,
        );
      }
    }
    record({ note: row.note, by: 'person', op: 'restore', text: live(row.note)!.text, undoes: row.id });
  }

  /** `undone` of a change that Undo took back; when Undo itself is taken back, the change counts again, and so on. */
  function markUndone(row: ChangeData): void {
    let next: ChangeData | null = row;
    let undone = true;
    while (next !== null) {
      db.run('UPDATE note_changes SET undone = ? WHERE id = ?', flag(undone), next.id);
      next = next.undoes === null ? null : change(next.undoes);
      undone = !undone;
    }
  }

  function undo(id: number): PersonalNote | 'gone' | 'stale' | null {
    const row = change(id);
    if (row === null || row.undone === 1 || row.note_is === null) return null;
    if (!mayUndo(row)) return 'stale';
    const note = live(row.note);
    // A forgotten or an ended note.
    if (note === null) bringBack(row);
    else if (row.op === 'add' || row.op === 'restore') {
      forget(note, 'person', { undoes: id });
      markUndone(row);
      return 'gone';
    } else {
      put(row.note, parsed<Content>(row.was!));
      const text = live(row.note)!.text;
      record({ note: row.note, by: 'person', op: 'edit', text, before: note.text, was: contentOf(note), undoes: id });
    }
    markUndone(row);
    return wire(row.note);
  }

  return {
    notes(options = {}) {
      const query = options.query?.trim() ?? '';
      const marks = notesInPrompt(db);
      let found = db.all<NoteData>(`${NOTE} WHERE gone IS NULL ${PROMPT_ORDER}`);
      if (query !== '') {
        const words = folded.of(found);
        const wanted = wantedOf(query);
        found = found.filter((_row, i) => hasAll(words[i], wanted));
      }
      return found
        .filter((row) => options.kind === undefined || row.kind === options.kind)
        .map((row) => toNote(row, marks));
    },

    note(id) {
      const row = live(numberOf('n', id));
      return row === null ? null : toNote(row, notesInPrompt(db));
    },

    addNote(note, by, batch) {
      return db.write(() => {
        const now = db.now();
        const n = db.insert(
          `INSERT INTO notes (kind, text, quote, by, session_id, created_at, updated_at, expires_at, pinned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          note.kind,
          note.text,
          note.quote,
          by,
          note.sessionId,
          now,
          now,
          ms(note.expiresAt),
          flag(note.pinned ?? false),
        );
        return { change: record({ note: n, by, op: 'add', text: note.text, batch }), note: wire(n) };
      });
    },

    editNote(id, patch, by, batch) {
      return db.write(() => {
        const row = live(numberOf('n', id));
        if (row === null) return null;
        const to = patched(row, patch, by);
        const last = db.one<ChangeData>(`${CHANGE} WHERE note = ? ORDER BY id DESC LIMIT 1`, row.n);
        if (to === null && last !== null) return { note: wire(row.n), change: toChange(last) };
        put(row.n, to ?? contentOf(row));
        const change = record({
          note: row.n,
          by,
          op: by === 'tidy' ? 'merge' : 'edit',
          text: to?.text ?? row.text,
          before: row.text,
          was: contentOf(row),
          batch,
        });
        return { note: wire(row.n), change };
      });
    },

    forgetNote(id, by, batch, asked) {
      return db.write(() => {
        const row = live(numberOf('n', id));
        return row === null ? null : forget(row, by, { batch }, asked);
      });
    },

    endNote(id, by, batch) {
      return db.write(() => {
        const row = live(numberOf('n', id));
        if (row === null) return null;
        db.run(`UPDATE notes SET gone = 'ended', gone_at = ? WHERE n = ?`, db.now(), row.n);
        return record({ note: row.n, by, op: 'end', text: row.text, batch });
      });
    },

    searchNotes(query, max) {
      const marks = notesInPrompt(db);
      const all = db.all<NoteData>(`${NOTE} WHERE gone IS NULL ORDER BY updated_at, n`);
      return rankTexts(query, folded.of(all), rows(max)).map((i) => toNote(all[i], marks));
    },

    usedNotes(ids, at) {
      db.write(() => {
        for (const id of ids) db.run('UPDATE notes SET used_at = ? WHERE n = ?', ms(at), numberOf('n', id));
      });
    },

    noteChanges({ limit, before, since }) {
      return db
        .all<ChangeData>(
          `${CHANGE} WHERE id < ? AND at >= ? ORDER BY id DESC LIMIT ?`,
          before ?? Number.MAX_SAFE_INTEGER,
          since ?? 0,
          rows(limit),
        )
        .map(toChange);
    },

    undoChange(id) {
      return db.write(() => undo(id));
    },

    undoBatch(batch) {
      return db.write(() => {
        const ids = db.all<{ id: number }>('SELECT id FROM note_changes WHERE batch = ? ORDER BY id DESC', batch);
        return ids.filter(({ id }) => {
          const done = undo(id);
          return done !== null && done !== 'stale';
        }).length;
      });
    },
  };
}
