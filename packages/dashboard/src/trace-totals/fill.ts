import type { DatabaseSync } from 'node:sqlite';

import { ApiError } from '../api/errors.js';
import { FILLING } from './reason.js';
import { foldTraces, pendingRows } from './store.js';

/** What a step aims at; a slow one reaches about twice this. */
const STEP_MS = 25;
const STEP_ROWS_MIN = 250;
const STEP_ROWS_MAX = 10_000;
/** The waits after a first, second, … failed step in a row; the last one repeats. */
const RETRY_MS = [1000, 5000, 30_000, 60_000] as const;
/** Failed steps in a row after which the fill counts as stuck: one alone is the commit of another process. */
const STUCK_AFTER = 2;
/** Rows a handler reads raw without waiting for the fill: a few ms of work. */
const RAW_ROWS = 2000;
/** Rows a handler reads raw while the fill is stuck. A page sends about eight such reads, and they share 60 s. */
const STUCK_RAW_ROWS = 250_000;
/** The longest wait of a handler: the window gives a call up after 30 s. */
const WAIT_MS = 25_000;

/**
 * Adds the rows past the mark to the totals: all of them once after an update, and what a large ingest pass left.
 *
 * It shares its thread with the calls. A step ends within about 50 ms, the next one starts from `setImmediate`, which
 * runs after the messages that came in, and none starts while a call runs.
 *
 * A step fails when the disk is full or another process holds the database. The fill then waits longer each time, and
 * the handlers read the rows past the mark raw, as far as that is quick enough.
 */
export class TotalsFill {
  private readonly sqlite: DatabaseSync;
  private stopped = false;
  private scheduled = false;
  private calls = 0;
  private rows = 1000;
  private waiting: Array<() => void> = [];
  /** Failed steps in a row, and why the last one failed. */
  private failures = 0;
  private failure = '';
  private retry: ReturnType<typeof setTimeout> | null = null;

  constructor(sqlite: DatabaseSync) {
    this.sqlite = sqlite;
  }

  /** Goes on when there are rows to add. Reads nothing itself: it also runs at the end of every call. */
  start(): void {
    if (this.stopped || this.scheduled || this.retry !== null || this.calls > 0) return;
    this.scheduled = true;
    setImmediate(() => {
      this.scheduled = false;
      this.step();
    });
  }

  private step(): void {
    if (this.stopped || this.calls > 0) return;
    let left: number;
    try {
      const startedAt = performance.now();
      const added = foldTraces(this.sqlite, this.rows);
      const ms = performance.now() - startedAt;
      if (added > 0) {
        const next = this.rows * Math.min(2, STEP_MS / Math.max(ms, 1));
        this.rows = Math.round(Math.min(STEP_ROWS_MAX, Math.max(STEP_ROWS_MIN, next)));
      }
      left = pendingRows(this.sqlite);
    } catch (err) {
      this.failed(err);
      return;
    }
    this.failures = 0;
    if (left <= RAW_ROWS) this.wake();
    if (left > 0) this.start();
  }

  private failed(err: unknown): void {
    this.failure = err instanceof Error ? err.message : String(err);
    const wait = RETRY_MS[Math.min(this.failures, RETRY_MS.length - 1)];
    this.failures += 1;
    this.retry = setTimeout(() => {
      this.retry = null;
      this.start();
    }, wait);
    this.retry.unref();
    if (this.stuck()) this.wake();
  }

  private stuck(): boolean {
    return this.failures >= STUCK_AFTER;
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
   * For a call that reads a wide range, from inside {@link during}: lets the fill go on until few rows are left, or
   * until it is stuck. Fails when more rows are left than the call may read raw: millions block the thread for half a
   * minute, and a few such calls in a row pass the limit after which the worker is ended.
   */
  async settled(): Promise<void> {
    if (this.left() <= RAW_ROWS) return;
    if (!this.stuck()) await this.waited();
    const left = this.left();
    if (this.stuck()) {
      if (left <= STUCK_RAW_ROWS) return;
      throw ApiError.unavailable(`The recorded turns could not be added up: ${this.failure}`);
    }
    if (left <= RAW_ROWS) return;
    throw new ApiError('E_UNAVAILABLE', 'Still adding up the recorded turns. Try again in a minute.', FILLING);
  }

  private async waited(): Promise<void> {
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
  }

  /** Rows past the mark; unknown, and so too many, while another process holds the database. */
  private left(): number {
    try {
      return pendingRows(this.sqlite);
    } catch {
      return Infinity;
    }
  }

  private wake(): void {
    const waiting = this.waiting;
    this.waiting = [];
    for (const resolve of waiting) resolve();
  }

  /** Before the database closes. */
  stop(): void {
    this.stopped = true;
    if (this.retry !== null) clearTimeout(this.retry);
    this.retry = null;
    this.wake();
  }
}
