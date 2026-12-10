/**
 * Tells the local engine that the models folder changed, so it serves the new list without a restart. Best effort: the
 * change itself never waits for it and never fails by it.
 */

import { safeReader, type EndpointReader, type InferenceEndpoint } from './endpoint.js';
import { refreshModels, REFRESH_MAX_MS, type RefreshAnswer } from './select-model.js';

/**
 * How long a change is tried when no engine takes it: an engine that starts now may have read the folder before the
 * change, and writes its endpoint file later. One that starts after this time reads the folder after the change.
 */
const WAIT_MS = 60_000;
const FIRST_RETRY_MS = 500;

export interface EngineRefreshOptions {
  readEndpoint: EndpointReader;
  /** The endpoint file names another device's engine; this device's engine is off and reads the folder when it starts. */
  remoteEngine: () => boolean;
  /** The engine took the change: the endpoint file holds the new list. */
  refreshed: () => void;
  refresh?: (endpoint: InferenceEndpoint) => Promise<RefreshAnswer>;
}

export class EngineRefresh {
  private readonly opts: EngineRefreshOptions;
  private readonly readEndpoint: EndpointReader;
  private readonly refresh: (endpoint: InferenceEndpoint) => Promise<RefreshAnswer>;
  private owed = false;
  private until = 0;
  private delay = FIRST_RETRY_MS;
  private running = false;
  private closed = false;
  private wake: (() => void) | null = null;

  constructor(opts: EngineRefreshOptions) {
    this.opts = opts;
    this.readEndpoint = safeReader(opts.readEndpoint);
    this.refresh = opts.refresh ?? ((endpoint) => refreshModels(endpoint, { maxMs: REFRESH_MAX_MS }));
  }

  /** A model was installed, updated or deleted. A change during a call is sent after it: the scan may have missed it. */
  changed(): void {
    if (this.closed || this.opts.remoteEngine()) return;
    this.owed = true;
    this.until = Date.now() + WAIT_MS;
    this.delay = FIRST_RETRY_MS;
    if (this.running) this.wake?.();
    else void this.run();
  }

  close(): void {
    this.closed = true;
    this.wake?.();
  }

  private async run(): Promise<void> {
    this.running = true;
    while (this.owed && !this.closed && !this.opts.remoteEngine()) {
      this.owed = false;
      const endpoint = await this.readEndpoint();
      const answer = endpoint === null ? 'socket' : await this.refresh(endpoint);
      if (typeof answer === 'object') {
        if (!this.closed) this.opts.refreshed();
      } else if (!this.closed && Date.now() < this.until) {
        this.owed = true;
        const delay = this.delay;
        this.delay *= 2;
        await this.pause(delay);
      }
    }
    this.owed = false;
    this.running = false;
  }

  private pause(ms: number): Promise<void> {
    return new Promise((resolve) => {
      const done = (): void => {
        clearTimeout(timer);
        this.wake = null;
        resolve();
      };
      const timer = setTimeout(done, ms);
      timer.unref?.();
      this.wake = done;
    });
  }
}
