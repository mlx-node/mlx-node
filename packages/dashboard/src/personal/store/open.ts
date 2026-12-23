/**
 * Opens `personal.sqlite`. One process owns the file: the lock is held from here to `close`, so a second copy of the app
 * gets `locked`. A file that is damaged or that a newer app wrote is left as it is.
 */

import { chmodSync, closeSync, existsSync, mkdirSync, openSync, readSync, realpathSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import type { PersonalStore } from '../ports.js';
import type { PersonalState } from '../types.js';
import { activityStore } from './activity.js';
import { Database } from './database.js';
import { forgetting } from './forget.js';
import { jobStore } from './jobs.js';
import { keepStore } from './keep.js';
import { MessageWords } from './message-words.js';
import { messageStore } from './messages.js';
import { MIGRATIONS } from './migrations.js';
import { noteStore } from './notes.js';
import { runStore } from './runs.js';
import { SaidWords } from './said-words.js';
import { threadStore } from './thread.js';

export type StoreProblem = NonNullable<PersonalState['problem']>;

export const PERSONAL_DB_FILE = 'personal.sqlite';

export interface PersonalStoreOptions {
  /** The folder of Personal, `ChatPaths.personal`. It is made when it is not there. */
  dir: string;
  now?: () => number;
  /** The local day of a moment, `YYYY-MM-DD`, in the zone of the settings. Without it: the computer's zone. */
  dayOf?: (at: number) => string;
}

/**
 * The files this process has open. A lock of a file belongs to the process: to open and close the same file once more,
 * as {@link stateOf} does, would take away the lock of the store that is open.
 */
const openFiles = new Set<string>();

const BUSY = 5;
/** A copy of the app that is just closing gets a moment to let go. */
const BUSY_MS = 250;

export function openPersonalStore(options: PersonalStoreOptions): { store: PersonalStore } | { problem: StoreProblem } {
  let path = join(options.dir, PERSONAL_DB_FILE);
  let db: DatabaseSync | null = null;
  try {
    makeFile(options.dir, path);
    path = realpathSync(path);
    if (openFiles.has(path)) return { problem: 'locked' };
    const state = stateOf(path);
    if (state !== 'ours') return { problem: state };
    // The log gets the mode that the file has when it is made.
    chmodSync(options.dir, 0o700);
    chmodSync(path, 0o600);
    db = new DatabaseSync(path, { timeout: BUSY_MS });
    const problem = prepare(db);
    if (problem !== null) {
      db.close();
      return { problem };
    }
  } catch (error) {
    closeQuietly(db);
    return { problem: isBusy(error) ? 'locked' : 'unreadable' };
  }
  const file = path;
  openFiles.add(file);
  const clock = { now: options.now ?? Date.now, dayOf: options.dayOf ?? localDay };
  return { store: storeOn(new Database(db, clock), () => openFiles.delete(file)) };
}

function storeOn(db: Database, closed: () => void): PersonalStore {
  const words = new SaidWords(db);
  const cards = new MessageWords(db);
  const forgets = forgetting(db, words);
  const jobs = jobStore(db);
  const messages = messageStore(db);
  return {
    ...threadStore(db, words, cards, forgets),
    ...noteStore(db, forgets),
    ...jobs,
    ...messages,
    ...runStore(db, jobs, messages),
    ...activityStore(db),
    ...keepStore(db, {
      drop() {
        words.drop();
        cards.drop();
      },
    }),
    get onChange() {
      return db.onChange;
    },
    set onChange(listener) {
      db.onChange = listener;
    },
    close() {
      db.close();
      closed();
    },
  };
}

// ---- The file ------------------------------------------------------------------------------------------------------

/** SQLite would make it with the mode of the process. Its log takes the mode of this file. */
function makeFile(dir: string, path: string): void {
  if (existsSync(path)) return;
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  try {
    closeSync(openSync(path, 'wx', 0o600));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
  }
}

/** The header, and the start of the page behind it, which lists the tables. */
const HEADER_BYTES = 108;
const MAGIC = 'SQLite format 3\0';
/** Where the header has `user_version`. */
const VERSION_AT = 60;
/** How many tables and indexes the first page lists. */
const TABLES_AT = 103;

/** Looks at the first bytes alone: SQLite writes to a file as soon as it opens it. An empty file is a new one. */
function stateOf(path: string): 'ours' | 'newer' | 'unreadable' {
  if (statSync(path).size === 0) {
    // SQLite deletes a log beside an empty file, and all that is left of the store may be in it.
    return (statSync(`${path}-wal`, { throwIfNoEntry: false })?.size ?? 0) === 0 ? 'ours' : 'unreadable';
  }
  const header = Buffer.alloc(HEADER_BYTES);
  const file = openSync(path, 'r');
  try {
    if (readSync(file, header, 0, HEADER_BYTES, 0) < HEADER_BYTES) return 'unreadable';
  } finally {
    closeSync(file);
  }
  if (header.toString('latin1', 0, MAGIC.length) !== MAGIC) return 'unreadable';
  const version = header.readUInt32BE(VERSION_AT);
  // Tables without a version: the file of another program.
  if (version === 0 && header.readUInt16BE(TABLES_AT) > 0) return 'unreadable';
  return version > MIGRATIONS.length ? 'newer' : 'ours';
}

/** Takes the lock, checks the file and brings it to this app's version. */
function prepare(db: DatabaseSync): StoreProblem | null {
  // Before the first read, or the log would be shared with another process.
  db.exec('PRAGMA locking_mode = EXCLUSIVE; PRAGMA journal_mode = WAL');
  db.exec('PRAGMA synchronous = FULL; PRAGMA secure_delete = ON; PRAGMA trusted_schema = OFF');
  const number = (sql: string): number => Number(Object.values(db.prepare(sql).get()!)[0]);
  const from = number('PRAGMA user_version');
  if (from > MIGRATIONS.length) return 'newer';
  if (from === 0 && number('SELECT count(*) FROM sqlite_schema') > 0) return 'unreadable';
  if (Object.values(db.prepare('PRAGMA quick_check(1)').get()!)[0] !== 'ok') return 'unreadable';
  if (from === MIGRATIONS.length) return null;
  db.exec('BEGIN IMMEDIATE');
  for (const step of MIGRATIONS.slice(from)) db.exec(step);
  db.exec(`PRAGMA user_version = ${MIGRATIONS.length}; COMMIT`);
  return null;
}

function isBusy(error: unknown): boolean {
  const code = (error as { errcode?: unknown }).errcode;
  return typeof code === 'number' && (code & 0xff) === BUSY;
}

/** Closing takes back a migration that did not end. */
function closeQuietly(db: DatabaseSync | null): void {
  try {
    db?.close();
  } catch {
    // It never opened.
  }
}

function localDay(at: number): string {
  const day = new Date(at);
  const two = (n: number): string => String(n).padStart(2, '0');
  return `${day.getFullYear()}-${two(day.getMonth() + 1)}-${two(day.getDate())}`;
}
