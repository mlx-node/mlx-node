/**
 * The folded words of every said row that is not hidden, in memory. A search reads all of them, and SQLite takes many
 * times longer for that than a loop here. They are loaded by the first search.
 */

import type { Database } from './database.js';

export interface SaidLine {
  seq: number;
  at: number;
  words: string;
}

export class SaidWords {
  readonly #db: Database;
  #lines: SaidLine[] | null = null;

  constructor(db: Database) {
    this.#db = db;
    db.caches(() => this.drop());
  }

  /** Oldest first, by the time they were said. */
  shown(): readonly SaidLine[] {
    this.#lines ??= this.#db.all<SaidLine>(
      'SELECT seq, at, words FROM said WHERE seq NOT IN (SELECT seq FROM said_hidden) ORDER BY at, seq',
    );
    return this.#lines;
  }

  add(line: SaidLine): void {
    const lines = this.#lines;
    if (lines === null) return;
    // After the clock went back, a new row belongs before older ones.
    if (line.at < (lines.at(-1)?.at ?? 0)) this.drop();
    else lines.push(line);
  }

  hide(seqs: readonly number[]): void {
    const gone = new Set(seqs);
    this.#lines = this.#lines?.filter((line) => !gone.has(line.seq)) ?? null;
  }

  /** Rows were deleted or are shown again. */
  drop(): void {
    this.#lines = null;
  }
}
