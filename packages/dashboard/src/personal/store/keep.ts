/** How long each thing is kept, and the ways to delete it all. */

import { type MarkList, mark, marked } from '../marks.js';
import type { PersonalStore } from '../ports.js';
import { type Database, idOf } from './database.js';
import { leaveSession } from './thread.js';

export type KeepStore = Pick<PersonalStore, 'meta' | 'setMeta' | 'dropDeleted' | 'trim' | 'reset'>;

const DAY_MS = 86_400_000;
/** Undo of a forgotten note and of a deleted job. */
const UNDO_MS = DAY_MS;
const DRAFT_MS = 14 * DAY_MS;
const CHANGES_MS = 30 * DAY_MS;
const RUNS_MS = 90 * DAY_MS;
const THREAD_MS = 365 * DAY_MS;

/** In an order that fits the references between them. */
const TABLES = [
  'said_hidden',
  'said',
  'note_changes',
  'notes',
  'brief_items',
  'messages',
  'runs',
  'looks',
  'jobs',
  'events',
  'sessions',
  'loose_sessions',
  'meta',
] as const;

/** `words`: the folded words in memory. */
export function keepStore(db: Database, words: { drop(): void }): KeepStore {
  const idsOf = (sql: string, ...values: number[]): string[] =>
    db.all<{ id: string }>(sql, ...values).map((row) => row.id);

  const values = {
    meta: (key: string): string | null =>
      db.one<{ value: string }>('SELECT value FROM meta WHERE key = ?', key)?.value ?? null,

    setMeta(key: string, value: string | null): void {
      db.write(() => {
        if (value === null) db.run('DELETE FROM meta WHERE key = ?', key);
        else {
          db.run(
            'INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value',
            key,
            value,
          );
        }
      });
    },
  };

  /** Runs or jobs go, by the places that `gone` picks. Their messages stay, and with them what the marks say. */
  function keepSeals(owner: 'run' | 'job', gone: string, ...at: number[]): void {
    const [list, letter]: [MarkList, 'r' | 'j'] = owner === 'run' ? ['runs.sealed', 'r'] : ['jobs.sealed', 'j'];
    const sealed = new Set(marked(values, list));
    if (sealed.size === 0) return;
    const left = db
      .all<{ n: number; owner: number }>(`SELECT n, ${owner} AS owner FROM messages WHERE ${owner} IN (${gone})`, ...at)
      .filter((message) => sealed.has(idOf(letter, message.owner)));
    mark(values, 'messages.sealed', ...left.map(({ n }) => idOf('m', n)));
  }

  /** Time to take back what the user deleted is over. A time far ahead is one from before the clock was put right. */
  const overdue = (column: string): string => `(${column} <= ?1 OR ${column} > ?2)`;
  /** `now` can be a moment that is long past, so what is far ahead is asked of the clock. */
  const undoTimes = (now: number): [number, number] => [now - UNDO_MS, db.now() + UNDO_MS];

  /** Of a forgotten note only an empty line stays, so Activity still says that there was a change. The answer: how many. */
  function dropForgotten(now: number): number {
    const gone = db.all<{ n: number }>(
      `SELECT n FROM notes WHERE gone = 'forgot' AND ${overdue('gone_at')}`,
      ...undoTimes(now),
    );
    for (const { n } of gone) {
      const { id } = db.one<{ id: number }>(
        `SELECT max(id) AS id FROM note_changes WHERE note = ? AND op = 'forget' AND undone = 0`,
        n,
      )!;
      db.run('DELETE FROM said WHERE seq IN (SELECT seq FROM said_hidden WHERE change = ?)', id);
      db.run('DELETE FROM note_changes WHERE note = ? AND id <> ?', n, id);
      db.run(`UPDATE note_changes SET text = '', before = NULL, was = NULL, undoes = NULL WHERE id = ?`, id);
      db.run('DELETE FROM notes WHERE n = ?', n);
    }
    if (gone.length > 0) db.moves('activity');
    return gone.length;
  }

  /** The jobs the user deleted. The answer: how many. */
  function dropGoneJobs(now: number): number {
    const isGone = `deleted_at IS NOT NULL AND ${overdue('deleted_at')}`;
    keepSeals('job', `SELECT n FROM jobs WHERE ${isGone}`, ...undoTimes(now));
    const removed = db.run(`DELETE FROM jobs WHERE ${isGone}`, ...undoTimes(now));
    if (removed > 0) db.moves('jobs');
    return removed;
  }

  function dropNotes(now: number): void {
    dropForgotten(now);
    if (db.run('DELETE FROM note_changes WHERE at <= ?', now - CHANGES_MS) > 0) db.moves('activity');
    db.run(`DELETE FROM notes WHERE gone = 'ended' AND gone_at <= ?`, now - CHANGES_MS);
  }

  function dropJobs(now: number): void {
    dropGoneJobs(now);
    keepSeals('job', `SELECT n FROM jobs WHERE state = 'ended' AND ended_at <= ?`, now - RUNS_MS);
    const removed =
      db.run(`DELETE FROM jobs WHERE state = 'ended' AND ended_at <= ?`, now - RUNS_MS) +
      // Nobody answered the card.
      db.run(
        `UPDATE jobs SET state = 'ended', ended_at = ?1, version = version + 1, updated_at = max(?1, updated_at + 1)
          WHERE state = 'draft' AND updated_at <= ?2`,
        now,
        now - DRAFT_MS,
      );
    if (removed > 0) db.moves('jobs');
  }

  function dropRuns(now: number): void {
    const old = now - RUNS_MS;
    const sessions = idsOf('SELECT session_id AS id FROM runs WHERE ended_at <= ? AND session_id IS NOT NULL', old);
    for (const id of sessions) leaveSession(db, id);
    keepSeals('run', 'SELECT n FROM runs WHERE ended_at <= ?', old);
    const removed =
      db.run('DELETE FROM runs WHERE ended_at <= ?', old) +
      db.run('DELETE FROM looks WHERE last_at <= ?', old) +
      db.run('DELETE FROM events WHERE at <= ?', old);
    db.run('DELETE FROM brief_items WHERE at <= ?', old);
    if (removed > 0) db.moves('activity');
  }

  function dropThread(now: number, saidDays: number): void {
    const old = now - THREAD_MS;
    const sessions = idsOf('SELECT id FROM sessions WHERE ended_at IS NOT NULL AND last_at <= ?', old);
    for (const id of sessions) {
      leaveSession(db, id);
      db.run('DELETE FROM sessions WHERE id = ?', id);
    }
    if (sessions.length > 0) db.moves('thread');
    if (db.run('DELETE FROM messages WHERE at <= ?', old) > 0) db.moves('messages');
    const unsaid = now - saidDays * DAY_MS;
    db.run('DELETE FROM said WHERE at <= ?', unsaid);
    // It holds what was said, in other words.
    db.run(
      'UPDATE sessions SET handover = NULL, handover_seq = NULL WHERE last_at <= ? AND handover IS NOT NULL',
      unsaid,
    );
  }

  /**
   * Each id is told of by two trims, a day apart: when the app ends between the answer and the delete of the files,
   * nothing else knows that they are there.
   */
  function looseSessions(): string[] {
    db.run('DELETE FROM loose_sessions WHERE given >= 2');
    db.run('UPDATE loose_sessions SET given = given + 1');
    return idsOf('SELECT id FROM loose_sessions');
  }

  function forgetAll(now: number): string[] {
    for (const table of ['said_hidden', 'said', 'note_changes', 'notes']) db.run(`DELETE FROM ${table}`);
    db.run(`UPDATE sessions SET handover = NULL, handover_seq = NULL, note_ids = '[]'`);
    db.run('UPDATE sessions SET ended_at = ? WHERE ended_at IS NULL', now);
    db.moves('notes', 'thread', 'activity');
    return [];
  }

  function deleteAll(): string[] {
    const sessions = idsOf(
      `SELECT id FROM sessions UNION SELECT session_id FROM runs WHERE session_id IS NOT NULL
        UNION SELECT id FROM loose_sessions`,
    );
    for (const table of TABLES) db.run(`DELETE FROM ${table}`);
    db.moves('thread', 'messages', 'jobs', 'notes', 'activity');
    return sessions;
  }

  return {
    ...values,

    dropDeleted(at) {
      const now = Math.round(at);
      const dropped = db.write(() => {
        const count = dropForgotten(now) + dropGoneJobs(now);
        if (count > 0) words.drop();
        return count;
      });
      if (dropped > 0) afterwards(() => db.emptyLog());
    },

    trim(at, { saidDays }) {
      const now = Math.round(at);
      const sessions = db.write(() => {
        dropNotes(now);
        dropRuns(now);
        dropJobs(now);
        dropThread(now, saidDays);
        words.drop();
        return looseSessions();
      });
      afterwards(() => db.emptyLog());
      return { sessions };
    },

    reset(what) {
      const sessions = db.write(() => {
        words.drop();
        return what === 'memory' ? forgetAll(db.now()) : deleteAll();
      });
      afterwards(() => db.shrink());
      return { sessions };
    },
  };
}

/** The rows are gone already, so a full disk must not make a delete look like one that failed. */
function afterwards(work: () => void): void {
  try {
    work();
  } catch {
    // The next trim empties the log.
  }
}
