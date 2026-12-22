/** The open database: statements that are prepared once, and writes that land whole and are told of once. */

import type { DatabaseSync, SQLInputValue, StatementSync } from 'node:sqlite';

import type { Rev } from '../ports.js';

export interface DatabaseClock {
  /** Epoch ms. */
  now(): number;
  /** The local day of a moment, `YYYY-MM-DD`, in the user's zone. */
  dayOf(at: number): string;
}

export class Database {
  onChange: ((moved: ReadonlySet<Rev>) => void) | null = null;
  readonly #db: DatabaseSync;
  readonly #clock: DatabaseClock;
  readonly #statements = new Map<string, StatementSync>();
  readonly #caches: Array<() => void> = [];
  /** The lists the open transaction moved; null outside of one. */
  #moved: Set<Rev> | null = null;
  #closed = false;

  constructor(db: DatabaseSync, clock: DatabaseClock) {
    this.#db = db;
    this.#clock = clock;
  }

  now(): number {
    return Math.round(this.#clock.now());
  }

  dayOf(at: number): string {
    return this.#clock.dayOf(at);
  }

  #statement(sql: string): StatementSync {
    let statement = this.#statements.get(sql);
    if (statement === undefined) {
      statement = this.#db.prepare(sql);
      this.#statements.set(sql, statement);
    }
    return statement;
  }

  one<Row>(sql: string, ...values: SQLInputValue[]): Row | null {
    return (this.#statement(sql).get(...values) as Row | undefined) ?? null;
  }

  all<Row>(sql: string, ...values: SQLInputValue[]): Row[] {
    return this.#statement(sql).all(...values) as Row[];
  }

  /** The number of rows it changed. */
  run(sql: string, ...values: SQLInputValue[]): number {
    return Number(this.#statement(sql).run(...values).changes);
  }

  /** The number of the new row. */
  insert(sql: string, ...values: SQLInputValue[]): number {
    return Number(this.#statement(sql).run(...values).lastInsertRowid);
  }

  /** The current write changed these lists. */
  moves(...lists: Rev[]): void {
    for (const list of lists) this.#moved?.add(list);
  }

  /** A copy in memory of what the tables hold: `drop` is called when a write that changed it did not land. */
  caches(drop: () => void): void {
    this.#caches.push(drop);
  }

  /** One transaction. A write inside a write is a part of it. The lists it moved are told of once, after it landed. */
  write<T>(work: () => T): T {
    if (this.#moved !== null) return work();
    this.#db.exec('BEGIN IMMEDIATE');
    const moved = new Set<Rev>();
    this.#moved = moved;
    let result: T;
    try {
      result = work();
      this.#db.exec('COMMIT');
    } catch (error) {
      if (this.#db.isTransaction) this.#db.exec('ROLLBACK');
      for (const drop of this.#caches) drop();
      throw error;
    } finally {
      this.#moved = null;
    }
    if (moved.size > 0) this.#tell(moved);
    return result;
  }

  #tell(moved: ReadonlySet<Rev>): void {
    try {
      this.onChange?.(moved);
    } catch {
      // The rows have landed. An error here would read as a write that did not, and the caller would do it again.
    }
  }

  /** Writes what is in the log into the file and empties the log, so no deleted text stays in it. */
  emptyLog(): void {
    this.#db.exec('PRAGMA wal_checkpoint(TRUNCATE)');
  }

  /** Writes the file anew without the room of deleted rows. */
  shrink(): void {
    this.#db.exec('VACUUM');
    this.emptyLog();
  }

  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#statements.clear();
    this.#db.close();
  }
}

// ---- Values ------------------------------------------------------------------------------------------------------

/** The columns of a time are INTEGER and refuse a part of a ms. */
export function ms(at: number): number;
export function ms(at: number | null | undefined): number | null;
export function ms(at: number | null | undefined): number | null {
  return at === null || at === undefined ? null : Math.round(at);
}

export function flag(value: boolean): 0 | 1 {
  return value ? 1 : 0;
}

export function json(value: unknown): string {
  return JSON.stringify(value);
}

export function parsed<T>(text: string): T {
  return JSON.parse(text) as T;
}

/** A LIMIT. SQLite reads a number below zero as "all rows" and refuses a part of one. */
export function rows(limit: number): number {
  return Math.min(Math.max(0, Math.floor(limit)) || 0, 1_000_000);
}

// ---- Ids ---------------------------------------------------------------------------------------------------------

/** `n_31` a note, `j_12` a job, `r_5` a run, `m_81` a message: short enough for a small model to copy. */
export type IdLetter = 'n' | 'j' | 'r' | 'm';

export function idOf(letter: IdLetter, n: number): string;
export function idOf(letter: IdLetter, n: number | null): string | null;
export function idOf(letter: IdLetter, n: number | null): string | null {
  return n === null ? null : `${letter}_${n}`;
}

/** The number in an id; 0, which no row has, when it is no id of this kind. */
export function numberOf(letter: IdLetter, id: string | null): number {
  if (id === null || !id.startsWith(`${letter}_`)) return 0;
  const digits = id.slice(2);
  return /^[1-9]\d{0,14}$/.test(digits) ? Number(digits) : 0;
}
