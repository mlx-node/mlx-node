/**
 * The totals tables beside `traces`, and the one way rows get into them.
 *
 * `foldedId` marks the state: the totals hold exactly the rows with `id <= foldedId` that still exist. Rows are inserted
 * and deleted but never updated, and `id` is AUTOINCREMENT, so a new row is always past the mark. A step moves the mark
 * in the transaction that adds its rows; a deleted trace file takes its totals along in the transaction that deletes
 * its rows ({@link dropFileTotals}), which is why the file is part of every key.
 *
 * Only `PRAGMA user_version` guards `traces`. The totals have their own version, made from everything that decides
 * their content, so a change here never throws the index away.
 */

import { createHash } from 'node:crypto';
import type { DatabaseSync, StatementSync } from 'node:sqlite';

import { BIN_BOUNDS } from './bins.js';
import { ColdCell, TRACE_COLUMNS, TurnCell, type StoredRow, type Trace } from './cells.js';

/** Slots are 5 minutes from the epoch: every time zone's hours and days start on one. */
export const SLOT_MS = 300_000;
/** Slots per stored row: 5 minutes, 1 hour, 4 hours, 1 day. Each is a multiple of the one before. */
export const SPANS: readonly number[] = [1, 12, 48, 288];

/** The key text of rows without a source file. */
const NO_FILE = '';
/** The key text of rows without a cache root; a root is a path. */
export const NO_ROOT = '-';

export type AnyCell = TurnCell | ColdCell;

export interface Kind<C extends AnyCell> {
  make: () => C;
  table: string;
  /** What a total is about, the model or the cache root: its column, and its text for a trace. */
  subject: string;
  subjectOf: (trace: Trace) => string;
  columns: readonly string[];
  ddl: string;
}

export const TURNS: Kind<TurnCell> = {
  make: () => new TurnCell(),
  table: 'trace_totals',
  subject: 'model',
  subjectOf: (trace) => trace.modelKey,
  columns: TurnCell.columns,
  ddl: TurnCell.ddl,
};

export const COLD: Kind<ColdCell> = {
  make: () => new ColdCell(),
  table: 'trace_cold_totals',
  subject: 'root',
  subjectOf: (trace) => trace.coldRoot ?? NO_ROOT,
  columns: ColdCell.columns,
  ddl: ColdCell.ddl,
};

export const STATE_TABLE = 'trace_totals_state';
/** The turns that did not end ok, by their `traces` id, with the `traces` columns their list sorts and filters by. */
export const FAILURES_TABLE = 'trace_failures';
const TABLES = [STATE_TABLE, TURNS.table, COLD.table, FAILURES_TABLE];

const ddlOf = (kind: Kind<AnyCell>): string => `
CREATE TABLE ${kind.table} (
  span INTEGER NOT NULL, slot INTEGER NOT NULL, ${kind.subject} TEXT NOT NULL, file TEXT NOT NULL, ${kind.ddl}
);
CREATE UNIQUE INDEX idx_${kind.table}_key ON ${kind.table} (span, slot, ${kind.subject}, file);
CREATE INDEX idx_${kind.table}_file ON ${kind.table} (file);`;

const DDL = `
CREATE TABLE ${STATE_TABLE} (id INTEGER PRIMARY KEY CHECK (id = 1), version TEXT NOT NULL, folded_id INTEGER NOT NULL);
${ddlOf(TURNS)}${ddlOf(COLD)}
CREATE TABLE ${FAILURES_TABLE} (
  id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, trace_id TEXT NOT NULL, model_key TEXT NOT NULL, outcome TEXT NOT NULL,
  file TEXT NOT NULL
);
CREATE INDEX idx_${FAILURES_TABLE}_ts ON ${FAILURES_TABLE} (outcome, ts, trace_id);
CREATE INDEX idx_${FAILURES_TABLE}_model_ts ON ${FAILURES_TABLE} (outcome, model_key, ts, trace_id);
CREATE INDEX idx_${FAILURES_TABLE}_file ON ${FAILURES_TABLE} (file);`;

const FAILURES_STEP_SQL = `INSERT INTO ${FAILURES_TABLE} (id, ts, trace_id, model_key, outcome, file)
  SELECT id, ts, trace_id, model_key, outcome, COALESCE(source_file, '${NO_FILE}') FROM traces
  WHERE id > ? AND id <= ? AND outcome <> 'ok'`;

/** `traces` rows as {@link Trace}s. */
export const TRACES_SQL = `SELECT ${TRACE_COLUMNS} FROM traces WHERE`;

/** Goes up when the code changes what a cell adds up; the tables, the columns read and the bins are hashed below. */
export const REVISION = 1;

export const TOTALS_VERSION = createHash('sha256')
  .update(
    JSON.stringify([REVISION, SPANS, DDL, FAILURES_STEP_SQL, TRACES_SQL, BIN_BOUNDS.map((bounds) => [...bounds])]),
  )
  .digest('hex')
  .slice(0, 16);

const prepared = new WeakMap<DatabaseSync, Map<string, StatementSync>>();

/** A statement kept for the life of its database. Rows come as arrays, traces as objects. */
export function statement(sqlite: DatabaseSync, sql: string): StatementSync {
  let held = prepared.get(sqlite);
  if (held === undefined) prepared.set(sqlite, (held = new Map()));
  let found = held.get(sql);
  if (found === undefined) {
    found = sqlite.prepare(sql);
    found.setReturnArrays(!sql.startsWith(TRACES_SQL));
    held.set(sql, found);
  }
  return found;
}

/** Runs `work` in one transaction, or inside the caller's. */
export function transaction<T>(sqlite: DatabaseSync, begin: 'BEGIN' | 'BEGIN IMMEDIATE', work: () => T): T {
  if (sqlite.isTransaction) return work();
  sqlite.exec(begin);
  try {
    const result = work();
    sqlite.exec('COMMIT');
    return result;
  } catch (err) {
    if (sqlite.isTransaction) sqlite.exec('ROLLBACK');
    throw err;
  }
}

const count = (sqlite: DatabaseSync, sql: string, ...args: number[]): number => {
  const [value] = (statement(sqlite, sql).get(...args) as StoredRow | undefined) ?? [];
  return typeof value === 'number' ? value : 0;
};

export function foldedId(sqlite: DatabaseSync): number {
  return count(sqlite, `SELECT folded_id FROM ${STATE_TABLE}`);
}

/** Rows past the mark, at most: ids of deleted rows count too. 0 means there are none. */
export function pendingRows(sqlite: DatabaseSync): number {
  return Math.max(0, count(sqlite, 'SELECT MAX(id) FROM traces') - foldedId(sqlite));
}

function isCurrent(sqlite: DatabaseSync): boolean {
  const names = TABLES.map(() => '?').join(', ');
  const tables = sqlite
    .prepare(`SELECT COUNT(*) AS n FROM sqlite_schema WHERE type = 'table' AND name IN (${names})`)
    .get(...TABLES);
  if (tables?.n !== TABLES.length) return false;
  const state = sqlite.prepare(`SELECT version FROM ${STATE_TABLE}`).get();
  if (state?.version !== TOTALS_VERSION) return false;
  // An app version without these tables deletes the rows of a vanished file and leaves its totals here.
  const existing =
    count(sqlite, 'SELECT COUNT(*) FROM traces') -
    count(sqlite, 'SELECT COUNT(*) FROM traces WHERE id > ?', foldedId(sqlite));
  const widest = SPANS[SPANS.length - 1];
  return existing === count(sqlite, `SELECT SUM(turns) FROM ${TURNS.table} WHERE span = ?`, widest);
}

/** Makes the totals tables usable for the rows in `traces`: kept, or emptied to be filled again from the first row. */
export function prepareTraceTotals(sqlite: DatabaseSync): void {
  let current = false;
  try {
    current = isCurrent(sqlite);
  } catch {
    // Tables of another shape. The error must not reach `openDashboardDb`: it would throw the whole index away.
  }
  if (current) return;
  transaction(sqlite, 'BEGIN IMMEDIATE', () => {
    for (const table of TABLES) sqlite.exec(`DROP TABLE IF EXISTS ${table}`);
    sqlite.exec(DDL);
    sqlite.prepare(`INSERT INTO ${STATE_TABLE} (id, version, folded_id) VALUES (1, ?, 0)`).run(TOTALS_VERSION);
  });
}

/** One total on its way to its table, held by its key text. */
interface Keyed<C> {
  span: number;
  slot: number;
  subject: string;
  file: string;
  cell: C;
}

/** What one step adds to one table. */
class Batch<C extends AnyCell> {
  private readonly kind: Kind<C>;
  private readonly cells = new Map<string, Keyed<C>>();

  constructor(kind: Kind<C>) {
    this.kind = kind;
  }

  cell(span: number, slot: number, subject: string, file: string): C {
    const key = `${span}\u0000${slot}\u0000${subject}\u0000${file}`;
    let held = this.cells.get(key);
    if (held === undefined) {
      held = { span, slot, subject, file, cell: this.kind.make() };
      this.cells.set(key, held);
    }
    return held.cell;
  }

  addTrace(trace: Trace): void {
    const slot = Math.floor(trace.ts / SLOT_MS);
    const cell: AnyCell = this.cell(1, slot, this.kind.subjectOf(trace), trace.file ?? NO_FILE);
    cell.addTrace(trace);
  }

  /** Adds the slots to the wider spans, then everything to the stored rows. */
  store(sqlite: DatabaseSync): void {
    const { table, subject, columns } = this.kind;
    for (const { span, slot, subject: of, file, cell } of this.cells.values()) {
      if (span !== 1) continue;
      for (const wide of SPANS) {
        if (wide !== 1) (this.cell(wide, Math.floor(slot / wide), of, file).add as (other: C) => void)(cell);
      }
    }
    const read = statement(
      sqlite,
      `SELECT ${columns.join(', ')} FROM ${table} WHERE span = ? AND slot = ? AND ${subject} = ? AND file = ?`,
    );
    const write = statement(
      sqlite,
      `INSERT INTO ${table} (span, slot, ${subject}, file, ${columns.join(', ')})
       VALUES (?, ?, ?, ?, ${columns.map(() => '?').join(', ')})
       ON CONFLICT (span, slot, ${subject}, file)
       DO UPDATE SET ${columns.map((column) => `${column} = excluded.${column}`).join(', ')}`,
    );
    for (const { span, slot, subject: of, file, cell } of this.cells.values()) {
      const held = read.get(span, slot, of, file) as StoredRow | undefined;
      if (held !== undefined) cell.addStored(held, 0);
      write.run(span, slot, of, file, ...cell.stored());
    }
  }
}

/** Adds the rows of the next `maxRows` ids and returns how far the mark moved. 0 when nothing is left. */
export function foldTraces(sqlite: DatabaseSync, maxRows: number): number {
  if (pendingRows(sqlite) === 0) return 0;
  return transaction(sqlite, 'BEGIN IMMEDIATE', () => {
    const from = foldedId(sqlite);
    const to = from + Math.min(maxRows, pendingRows(sqlite));
    if (to <= from) return 0;
    const turns = new Batch(TURNS);
    const cold = new Batch(COLD);
    const rows = statement(sqlite, `${TRACES_SQL} id > ? AND id <= ?`).iterate(from, to) as Iterable<unknown>;
    for (const trace of rows as Iterable<Trace>) {
      turns.addTrace(trace);
      cold.addTrace(trace);
    }
    turns.store(sqlite);
    cold.store(sqlite);
    statement(sqlite, FAILURES_STEP_SQL).run(from, to);
    statement(sqlite, `UPDATE ${STATE_TABLE} SET folded_id = ?`).run(to);
    return to - from;
  });
}

/** Removes what a trace file added, or every file; rows without a file stay. Belongs in the transaction that deletes its rows. */
export function dropFileTotals(sqlite: DatabaseSync, file: string | null): void {
  for (const table of [TURNS.table, COLD.table, FAILURES_TABLE]) {
    if (file === null) sqlite.prepare(`DELETE FROM ${table} WHERE file <> ?`).run(NO_FILE);
    else sqlite.prepare(`DELETE FROM ${table} WHERE file = ?`).run(file);
  }
}
