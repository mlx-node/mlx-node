/**
 * Where the words of a forgotten note are in what was said. A said row is hidden while the change that forgot the note
 * holds it; Undo lets go of it, and a day later the row is deleted.
 */

import {
  foldWords,
  type Gist,
  gistOf,
  holdsGist,
  holdsPhrase,
  type Phrase,
  phraseOf,
  touchesGist,
} from '../word-search.js';
import { type Database, idOf, parsed } from './database.js';
import type { SaidWords } from './said-words.js';

/** A hand-over note that a forget took away. */
export interface LostHandover {
  id: string;
  text: string;
  seq: number | null;
}

export interface Forgetting {
  /** The said rows that tell what a note says, by their number. */
  rowsOf(note: NoteWords): number[];
  /** Clears each hand-over note that was made after the first of `seqs` or says what the note says. */
  takeHandovers(seqs: readonly number[], note: NoteWords): LostHandover[];
  hide(seqs: readonly number[], change: number): void;
  /** `change` was taken back. */
  show(change: number): void;
  wordsOf(note: number): NoteWords;
  /** "I forgot that you…": an answer that tells of a note which was forgotten while it was written. */
  hideAnswer(answer: { seq: number; sessionId: string; words: string }): void;
}

/** The words by which a forgotten note is found: its own and those from before its edits. */
export interface NoteWords {
  quotes: Phrase[];
  texts: Phrase[];
  gists: Gist[];
  /** Where the user said it. */
  sessions: string[];
  /** Where the agent had the note before it, or the note was made. */
  known: string[];
}

interface Version {
  text: string;
  quote: string | null;
  session_id: string | null;
}

/** The words are of this note wherever they stand. "nuts" alone is not, or half of a year's talk would go with it. */
function tells(words: string, note: NoteWords): boolean {
  return (
    [...note.quotes, ...note.texts].some((phrase) => phrase.telling && holdsPhrase(words, phrase)) ||
    note.gists.some((gist) => gist.telling && holdsGist(words, gist))
  );
}

/** In the session where the user said it, a short quote and an answer that says it in other words count too. */
function tellsNear(line: { who: string; words: string }, note: NoteWords): boolean {
  // A quote can be made of two short messages, so a whole message inside of it is a part of it.
  const isPart = (quote: Phrase): boolean => line.who === 'user' && quote.words.includes(line.words);
  return (
    note.quotes.some((quote) => holdsPhrase(line.words, quote) || isPart(quote)) ||
    note.gists.some((gist) => holdsGist(line.words, gist))
  );
}

/** In a session that had the note an answer can tell of it in fewer words. One word that the user typed says nothing. */
function tellsLater(line: { who: string; words: string }, note: NoteWords): boolean {
  return note.gists.some((gist) => (line.who === 'agent' || gist.terms.length > 1) && holdsGist(line.words, gist));
}

export function forgetting(db: Database, said: SaidWords): Forgetting {
  /** The sessions that got the note at their start, and the one that was open when it was made. */
  function sessionsWith(note: number): string[] {
    const made = db.one<{ at: number }>('SELECT created_at AS at FROM notes WHERE n = ?', note)?.at ?? 0;
    const id = idOf('n', note);
    return db
      .all<{ id: string; note_ids: string; open: number }>(
        'SELECT id, note_ids, started_at <= ? AND last_at >= ? AS open FROM sessions',
        made,
        made,
      )
      .filter((row) => row.open === 1 || parsed<string[]>(row.note_ids).includes(id))
      .map((row) => row.id);
  }

  function wordsOf(note: number): NoteWords {
    const past = db.all<{ was: string }>(
      `SELECT was FROM note_changes WHERE note = ? AND op IN ('edit', 'merge') AND was IS NOT NULL`,
      note,
    );
    const versions = [
      ...db.all<Version>('SELECT text, quote, session_id FROM notes WHERE n = ?', note),
      ...past.map((row) => parsed<Version>(row.was)),
    ];
    const texts = [...new Set(versions.map((version) => version.text))];
    const quotes = [...new Set(versions.flatMap((version) => version.quote ?? []))];
    return {
      quotes: quotes.flatMap((text) => phraseOf(text) ?? []),
      texts: texts.flatMap((text) => phraseOf(text) ?? []),
      gists: texts.flatMap((text) => gistOf(text) ?? []),
      sessions: [...new Set(versions.flatMap((version) => version.session_id ?? []))],
      known: sessionsWith(note),
    };
  }

  function hide(seqs: readonly number[], change: number): void {
    for (const seq of seqs) db.run('INSERT INTO said_hidden (seq, change) VALUES (?, ?)', seq, change);
    said.hide(seqs);
  }

  return {
    wordsOf,
    hide,

    rowsOf(note) {
      const found = new Set<number>();
      // A row that another note hides counts too: that note may come back while this one stays forgotten.
      const hidden = db.all<{ seq: number; words: string }>(
        'SELECT seq, words FROM said WHERE seq IN (SELECT seq FROM said_hidden)',
      );
      for (const rows of [hidden, said.shown()]) {
        for (const { seq, words } of rows) if (tells(words, note)) found.add(seq);
      }
      for (const id of new Set([...note.sessions, ...note.known])) {
        const near = db.all<{ seq: number; who: string; words: string }>(
          `SELECT seq, who, words FROM said WHERE session_id = ? AND words <> ''`,
          id,
        );
        const isTold = note.sessions.includes(id) ? tellsNear : tellsLater;
        for (const line of near) if (isTold(line, note)) found.add(line.seq);
      }
      return [...found].sort((a, b) => a - b);
    },

    takeHandovers(seqs, note) {
      const first = seqs[0] ?? Infinity;
      const lost = db
        .all<LostHandover>('SELECT id, handover AS text, handover_seq AS seq FROM sessions WHERE handover IS NOT NULL')
        .filter((old) => (old.seq ?? 0) >= first || tellsNear({ who: 'agent', words: foldWords(old.text) }, note));
      for (const old of lost) db.run('UPDATE sessions SET handover = NULL, handover_seq = NULL WHERE id = ?', old.id);
      return lost;
    },

    show(change) {
      if (db.run('DELETE FROM said_hidden WHERE change = ?', change) > 0) said.drop();
    },

    hideAnswer({ seq, sessionId, words }) {
      const { asked } = db.one<{ asked: number | null }>(
        `SELECT max(at) AS asked FROM said WHERE session_id = ? AND who = 'user'`,
        sessionId,
      )!;
      if (asked === null) return;
      const forgotten = db.all<{ id: number; note: number }>(
        `SELECT id, note FROM note_changes WHERE at >= ? AND op = 'forget' AND undone = 0`,
        asked,
      );
      for (const { id, note } of forgotten) {
        if (wordsOf(note).gists.some((gist) => touchesGist(words, gist))) hide([seq], id);
      }
    },
  };
}
