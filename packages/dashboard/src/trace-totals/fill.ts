import type { DatabaseSync } from 'node:sqlite';

import { ApiError } from '../api/errors.js';
import { FILLING } from './reason.js';
import { foldTraces, pendingRows } from './store.js';

/** What a step aims at; a slow one reaches about twice this. */
const STEP_MS = 25;
const STEP_ROWS_MIN = 250;
const STEP_ROWS_MAX = 10_000;
/** After a failed step: another process holds the database. */
const RETRY_MS = 1000;
/** Rows a handler reads raw without waiting for the fill: a few ms of work. */
const RAW_ROWS = 2000;
/** The longest wait of a handler: the window gives a call up after 30 s. */
const WAIT_MS = 25_000;

/**
 * Adds the rows past the mark to the totals: all of them once after an update, and what a large ingest pass left.
 *
 * It shares its thread with the calls. A step ends within about 50 ms, the next one starts from `setImmediate`, which
 * runs after the messages that came in, and none starts while a call runs.
 */
export class TotalsFill {
  private readonly sqlite: DatabaseSync;
  private stopped = false;
  private scheduled = false;
  private calls = 0;
  private rows = 1000;
  private waiting: Array<() => void> = [];
  /** Why the last step failed. */
  private failure: string | null = null;

  constructor(sqlite: DatabaseSync) {
    this.sqlite = sqlite;
  }

  /** Goes on when there are rows to add. */
  start(): void {
    if (this.stopped || this.scheduled || this.calls > 0) return;
    if (pendingRows(this.sqlite) === 0) {
      this.wake();
      return;
    }
    this.scheduled = true;
    setImmediate(() => {
      this.scheduled = false;
      this.step();
    });
  }

  private step(): void {
    if (this.stopped || this.calls > 0) return;
    const startedAt = performance.now();
    try {
      foldTraces(this.sqlite, this.rows);
      this.failure = null;
    } catch (err) {
      this.failure = err instanceof Error ? err.message : String(err);
      setTimeout(() => this.start(), RETRY_MS).unref();
      return;
    }
    const ms = performance.now() - startedAt;
    const next = this.rows * Math.min(2, STEP_MS / Math.max(ms, 1));
    this.rows = Math.round(Math.min(STEP_ROWS_MAX, Math.max(STEP_ROWS_MIN, next)));
    if (this.nearlyDone()) this.wake();
    this.start();
  }

  /** Holds the fill while a call runs. */
  async during<T>(call: () => Promise<T>): Promise<T> {
    this.calls += 1;
    try {
      return await call();
    } finally {
      this.release();
    }
  }

  private release(): void {
    this.calls -= 1;
    this.start();
  }

  /**
   * For a call that reads a wide range, from inside {@link during}: lets the fill go on until few rows are left, and
   * fails when that takes too long. A raw read of millions of rows blocks the thread for half a minute, and a few such
   * calls in a row pass the limit after which the worker is ended.
   */
  async settled(): Promise<void> {
    if (this.nearlyDone()) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const done = new Promise<void>((resolve) => {
      this.waiting.push(resolve);
      timer = setTimeout(resolve, WAIT_MS);
    });
    this.release();
    await done;
    clearTimeout(timer);
    this.calls += 1;
    if (this.stopped) throw ApiError.unavailable('Database worker is closed');
    if (this.nearlyDone()) return;
    if (this.failure !== null) {
      throw ApiError.unavailable(`Could not add up the recorded turns: ${this.failure}`);
    }
    throw new ApiError('E_UNAVAILABLE', 'Still adding up the recorded turns. Try again in a minute.', FILLING);
  }

  private nearlyDone(): boolean {
    return pendingRows(this.sqlite) <= RAW_ROWS;
  }

  private wake(): void {
    const waiting = this.waiting;
    this.waiting = [];
    for (const resolve of waiting) resolve();
  }

  /** Before the database closes. */
  stop(): void {
    this.stopped = true;
    this.wake();
  }
}
