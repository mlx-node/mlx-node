/**
 * Deletes what the user deleted a day ago, and once a day what is past its keeping time. It has a timer of its own, so
 * it works while Personal is off too. What it deletes is gone, so it does not trust a clock that is suddenly far ahead.
 */

import type { PersonalStore } from './ports.js';
import type { PersonalSettings } from './types.js';
import { dateIn, zoneOf } from './zone-time.js';

export const KEEP_MS = 5 * 60_000;
const HOUR_MS = 3_600_000;
const DAY_MS = 24 * HOUR_MS;
const SAID_DAYS = 365;
/** With Learn off. */
const SAID_DAYS_SHORT = 30;

const DAY_KEY = 'clock.day';
const TIME_KEY = 'keeper.time';

export interface KeeperOptions {
  store: PersonalStore;
  settings: () => PersonalSettings;
  now: () => number;
  /** Ends the notes whose day passed. Once a day. */
  endPassed: () => void;
  /** Deletes the files of agent sessions whose rows are gone. */
  removeSessions: (sessionIds: readonly string[]) => void;
  /** Calls `run` again and again until the answer is called. */
  every: (ms: number, run: () => void) => () => void;
  /** A step failed by an error of the app. Holds no text of the user. */
  onFault?: (where: string) => void;
}

/** The time of the last step, and since when a time far ahead of the one before it has held. */
interface Seen {
  at: number;
  aheadSince: number | null;
}

export class Keeper {
  private stopTimer: (() => void) | null = null;

  constructor(private readonly options: KeeperOptions) {}

  /** The first step comes a little after the start. */
  start(): void {
    this.stopTimer ??= this.options.every(KEEP_MS, () => this.step());
  }

  stop(): void {
    this.stopTimer?.();
    this.stopTimer = null;
  }

  step(): void {
    try {
      this.work();
    } catch {
      this.options.onFault?.('keeper');
    }
  }

  private work(): void {
    const { store } = this.options;
    const now = this.options.now();
    const before = this.seen();
    const isAhead = before !== null && now - before.at > DAY_MS;
    const wasAhead = before !== null && now >= before.at ? before.aheadSince : null;
    const aheadSince = isAhead ? now : wasAhead !== null && now - wasAhead < HOUR_MS ? wasAhead : null;
    store.setMeta(TIME_KEY, JSON.stringify({ at: now, aheadSince } satisfies Seen));
    // The computer was off for days, or its clock is wrong and is put right soon. The time before is sure.
    if (isAhead) store.dropDeleted(before.at);
    if (aheadSince !== null) return;
    store.dropDeleted(now);
    this.onceADay(now);
  }

  private seen(): Seen | null {
    const text = this.options.store.meta(TIME_KEY);
    return text === null ? null : (JSON.parse(text) as Seen);
  }

  private onceADay(now: number): void {
    const { store, settings, endPassed, removeSessions } = this.options;
    const { learn, timeZone } = settings();
    const today = dateIn(now, zoneOf(timeZone));
    if (store.meta(DAY_KEY) === today) return;
    endPassed();
    const { sessions } = store.trim(now, { saidDays: learn ? SAID_DAYS : SAID_DAYS_SHORT });
    store.setMeta(DAY_KEY, today);
    if (sessions.length > 0) removeSessions(sessions);
  }
}
