/** The sessions behind the one conversation, and what was said in them. */

import type { PersonalStore, SaidRow, SessionRow } from '../ports.js';
import type { ThreadHit } from '../types.js';
import { foldWords, hasAll, rankTexts, snippetOf, wantedOf } from '../word-search.js';
import { type Database, flag, json, ms, parsed, rows } from './database.js';
import type { Forgetting } from './forget.js';
import type { MessageWords } from './message-words.js';
import type { SaidWords } from './said-words.js';

export type ThreadStore = Pick<
  PersonalStore,
  | 'openSession'
  | 'touchSession'
  | 'endSession'
  | 'setHandover'
  | 'currentSession'
  | 'session'
  | 'sessions'
  | 'dropSession'
  | 'addSaid'
  | 'said'
  | 'searchSaid'
  | 'findSaid'
>;

interface SessionData {
  id: string;
  started_at: number;
  last_at: number;
  ended_at: number | null;
  why: SessionRow['why'];
  closed_files: string;
  note_ids: string;
  web: number;
  handover: string | null;
  handover_seq: number | null;
}

interface SaidData {
  seq: number;
  session_id: string;
  who: SaidRow['who'];
  at: number;
  text: string;
  about: string | null;
  hidden: number;
}

const SESSION =
  'SELECT id, started_at, last_at, ended_at, why, closed_files, note_ids, web, handover, handover_seq FROM sessions';
const HIDDEN = 'EXISTS (SELECT 1 FROM said_hidden WHERE said_hidden.seq = said.seq)';
const SAID = `SELECT seq, session_id, who, at, text, about, ${HIDDEN} AS hidden FROM said`;

/** The words around a match on the search page. */
const SNIPPET_CHARS = 160;

function toSession(row: SessionData): SessionRow {
  return {
    sessionId: row.id,
    startedAt: row.started_at,
    endedAt: row.ended_at,
    why: row.why,
    closedFiles: parsed(row.closed_files),
    lastAt: row.last_at,
    noteIds: parsed(row.note_ids),
    web: row.web === 1,
    handover: row.handover,
    handoverSeq: row.handover_seq,
  };
}

function toSaid(row: SaidData): SaidRow {
  return {
    seq: row.seq,
    sessionId: row.session_id,
    who: row.who,
    at: row.at,
    text: row.text,
    about: row.about,
    hidden: row.hidden === 1,
  };
}

/** The ids of the notes the newest session got at its start. */
export function notesInPrompt(db: Database): Set<string> {
  const row = db.one<{ note_ids: string }>('SELECT note_ids FROM sessions ORDER BY n DESC LIMIT 1');
  return new Set(row === null ? [] : parsed<string[]>(row.note_ids));
}

/** The files of an agent session that no row names any more go with the next trim. */
export function leaveSession(db: Database, id: string | null): void {
  if (id !== null) db.run('INSERT INTO loose_sessions (id) VALUES (?) ON CONFLICT (id) DO NOTHING', id);
}

export function threadStore(
  db: Database,
  words: SaidWords,
  messages: MessageWords,
  forgetting: Pick<Forgetting, 'hideAnswer'>,
): ThreadStore {
  const marks = (): string => [...notesInPrompt(db)].sort().join(' ');
  const session = (id: string): SessionRow | null => {
    const row = db.one<SessionData>(`${SESSION} WHERE id = ?`, id);
    return row === null ? null : toSession(row);
  };
  const saidRow = (seq: number): SaidRow => toSaid(db.one<SaidData>(`${SAID} WHERE seq = ?`, seq)!);

  return {
    openSession(input) {
      db.write(() => {
        if (session(input.sessionId) !== null) return;
        const before = marks();
        const at = ms(input.startedAt);
        // One session of the thread is live, also when the app ended between two calls.
        db.run('UPDATE sessions SET ended_at = ? WHERE ended_at IS NULL', at);
        db.insert(
          `INSERT INTO sessions (id, started_at, last_at, why, closed_files, note_ids, web) VALUES (?, ?, ?, ?, ?, ?, ?)`,
          input.sessionId,
          at,
          at,
          input.why,
          json(input.closedFiles),
          json(input.noteIds),
          flag(input.web),
        );
        db.moves('thread');
        if (marks() !== before) db.moves('notes');
      });
    },

    touchSession(id, at) {
      db.write(() => db.run('UPDATE sessions SET last_at = ? WHERE id = ?', ms(at), id));
    },

    endSession(id, at) {
      db.write(() => {
        if (db.run('UPDATE sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL', ms(at), id) > 0) {
          db.moves('thread');
        }
      });
    },

    setHandover(id, text, upTo) {
      db.write(() => db.run('UPDATE sessions SET handover = ?, handover_seq = ? WHERE id = ?', text, upTo, id));
    },

    currentSession() {
      const row = db.one<SessionData>(`${SESSION} WHERE ended_at IS NULL ORDER BY n DESC LIMIT 1`);
      return row === null ? null : toSession(row);
    },

    session,

    sessions(limit, before) {
      const found =
        before === undefined
          ? db.all<SessionData>(`${SESSION} ORDER BY n DESC LIMIT ?`, rows(limit))
          : db.all<SessionData>(
              `${SESSION} WHERE n < (SELECT n FROM sessions WHERE id = ?) ORDER BY n DESC LIMIT ?`,
              before,
              rows(limit),
            );
      return found.map(toSession);
    },

    dropSession(id) {
      return db.write(() => {
        const before = marks();
        // Its said rows go with it.
        if (db.run('DELETE FROM sessions WHERE id = ?', id) === 0) return false;
        words.drop();
        leaveSession(db, id);
        db.run('UPDATE jobs SET session_id = NULL WHERE session_id = ?', id);
        if (db.run('UPDATE notes SET session_id = NULL WHERE session_id = ?', id) > 0 || marks() !== before) {
          db.moves('notes');
        }
        db.moves('thread');
        return true;
      });
    },

    addSaid(row) {
      return db.write(() => {
        // The user deleted this part while its last answer came: nothing of it is kept.
        if (session(row.sessionId) === null) return 0;
        const folded = foldWords(row.text);
        const at = ms(row.at);
        const seq = db.insert(
          'INSERT INTO said (session_id, who, at, text, about, words) VALUES (?, ?, ?, ?, ?, ?)',
          row.sessionId,
          row.who,
          at,
          row.text,
          row.about,
          folded,
        );
        words.add({ seq, at, words: folded });
        if (row.who === 'agent') forgetting.hideAnswer({ seq, sessionId: row.sessionId, words: folded });
        if (row.about !== null) db.moves('thread');
        return seq;
      });
    },

    said(options) {
      const where = ['seq > ?'];
      const values: Array<string | number> = [options.after ?? 0];
      if (options.sessionId !== undefined) {
        where.push('session_id = ?');
        values.push(options.sessionId);
      }
      if (options.hidden !== true) where.push(`NOT ${HIDDEN}`);
      const order = options.last === true ? 'DESC' : 'ASC';
      const found = db.all<SaidData>(
        `${SAID} WHERE ${where.join(' AND ')} ORDER BY seq ${order} LIMIT ?`,
        ...values,
        rows(options.limit),
      );
      return (options.last === true ? found.reverse() : found).map(toSaid);
    },

    searchSaid(query, max) {
      const shown = words.shown();
      const best = rankTexts(
        query,
        shown.map((row) => row.words),
        rows(max),
      );
      return best.map((i) => saidRow(shown[i].seq));
    },

    findSaid(query, options) {
      const wanted = wantedOf(query);
      if (wanted.length === 0) return [];
      const limit = rows(options.limit);
      const before = options.before ?? Number.MAX_SAFE_INTEGER;
      const hits: ThreadHit[] = [];
      const shown = words.shown();
      for (let i = shown.length - 1; i >= 0 && hits.length < limit; i--) {
        const { seq, at, words: folded } = shown[i];
        if (at >= before || !hasAll(folded, wanted)) continue;
        const { sessionId, who, text } = saidRow(seq);
        hits.push({ sessionId, at, who, text: snippetOf(text, wanted, SNIPPET_CHARS) });
      }
      const cards = messages.find(wanted, { limit, before, snippet: SNIPPET_CHARS });
      return [...hits, ...cards].sort((a, b) => b.at - a.at).slice(0, limit);
    },
  };
}
