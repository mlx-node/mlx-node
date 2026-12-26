/**
 * Debounced FSEvents watcher for macOS `~/Library/Messages/chat.db` WAL activity,
 * backed by an `unref()`ed periodic sweep interval so missed FS notifications never stall sync.
 */

import { type FSWatcher, watch } from 'node:fs';
import { basename, dirname } from 'node:path';

export const DEFAULT_WATCH_DEBOUNCE_MS = 200;
export const DEFAULT_WATCH_FALLBACK_MS = 30_000;

export interface IMessageWalWatcherOptions {
  chatDbPath: string;
  onChange: () => void;
  onError?: (error: Error) => void;
  debounceMs?: number;
  fallbackIntervalMs?: number;
}

export class IMessageWalWatcher {
  readonly #dir: string;
  readonly #targets: ReadonlySet<string>;
  readonly #onChange: () => void;
  readonly #onError: ((error: Error) => void) | undefined;
  readonly #debounceMs: number;
  readonly #fallbackIntervalMs: number;

  #watcher: FSWatcher | null = null;
  #debounceTimer: NodeJS.Timeout | null = null;
  #fallbackTimer: NodeJS.Timeout | null = null;
  #watching = false;

  constructor(options: IMessageWalWatcherOptions) {
    this.#dir = dirname(options.chatDbPath);
    const base = basename(options.chatDbPath);
    this.#targets = new Set([base, `${base}-wal`, `${base}-shm`]);
    this.#onChange = options.onChange;
    this.#onError = options.onError;
    this.#debounceMs = Math.max(0, options.debounceMs ?? DEFAULT_WATCH_DEBOUNCE_MS);
    this.#fallbackIntervalMs = Math.max(0, options.fallbackIntervalMs ?? DEFAULT_WATCH_FALLBACK_MS);
  }

  start(): void {
    if (this.#watching) return;

    let watcher: FSWatcher;
    try {
      watcher = watch(this.#dir, { persistent: false }, (_eventType, filename) => {
        if (!this.#watching) return;
        if (filename !== null && !this.#targets.has(String(filename))) return;
        this.#scheduleChange();
      });
    } catch (error) {
      this.#onError?.(error instanceof Error ? error : new Error(String(error)));
      return;
    }

    watcher.on('error', (error) => {
      this.#onError?.(error instanceof Error ? error : new Error(String(error)));
    });

    this.#watcher = watcher;
    this.#watching = true;

    if (this.#fallbackIntervalMs > 0) {
      this.#fallbackTimer = setInterval(() => {
        if (!this.#watching) return;
        this.#onChange();
      }, this.#fallbackIntervalMs);
      this.#fallbackTimer.unref();
    }
  }

  stop(): void {
    this.#watching = false;
    if (this.#debounceTimer !== null) {
      clearTimeout(this.#debounceTimer);
      this.#debounceTimer = null;
    }
    if (this.#fallbackTimer !== null) {
      clearInterval(this.#fallbackTimer);
      this.#fallbackTimer = null;
    }
    if (this.#watcher !== null) {
      try {
        this.#watcher.close();
      } catch {
        // Ignore close errors.
      }
      this.#watcher = null;
    }
  }

  isWatching(): boolean {
    return this.#watching;
  }

  #scheduleChange(): void {
    if (this.#debounceTimer !== null) {
      clearTimeout(this.#debounceTimer);
    }
    this.#debounceTimer = setTimeout(() => {
      this.#debounceTimer = null;
      if (!this.#watching) return;
      this.#onChange();
    }, this.#debounceMs);
    this.#debounceTimer.unref();
  }
}
