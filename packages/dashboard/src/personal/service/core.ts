/**
 * What every part of the service works with: the switches and settings, the open store with what works on it, the
 * clock and the zone. It also says what may be done now: 409 `personal-off` and `personal-store`.
 */

import { join } from 'node:path';

import { ApiError } from '../../api/errors.js';
import type { AskerDeps } from '../ask-json.js';
import type { Clock } from '../clock.js';
import type { DayClock } from '../day-words.js';
import type { EngineGateDeps } from '../engine-gate.js';
import type { Keeper } from '../keeper.js';
import type { MemoryWriter } from '../memory-writer.js';
import type { SearchBudget } from '../monitor/checker.js';
import type {
  MonitorChecker,
  PersonalMainPort,
  PersonalNotices,
  PersonalStore,
  Rev,
  RunHost,
  ThreadHost,
} from '../ports.js';
import type { Runner } from '../runner.js';
import { PERSONAL_SETTINGS_FILE, readPersonalSaved, writePersonalSaved, type PersonalSaved } from '../settings.js';
import type { StoreProblem } from '../store/open.js';
import type { PersonalSettings, PersonalState } from '../types.js';
import { dateIn, isZone, startOfDay } from '../zone-time.js';
import { computerZone } from './computer-zone.js';

export interface PersonalDeps {
  /** `~/.mlx-node/chat/personal`. */
  dir: string;
  thread: ThreadHost;
  runs: RunHost;
  notices: PersonalNotices;
  main: PersonalMainPort | null;
  /** Called once: one checker for the app. */
  checker(budget: SearchBudget): MonitorChecker;
  engine: Omit<EngineGateDeps, 'threadBusy' | 'runWorks' | 'asks' | 'typedAt' | 'presence' | 'modelId' | 'own' | 'now'>;
  /** What the work reads of the app is there, such as the web settings. Asked once, before the first work begins. */
  ready?: () => Promise<unknown>;
  /** Chat's web rules; null when no search provider is set. */
  webRules(): string | null;
  /** The model Chat would start on. */
  startModel(): string | null;
  /** The engine of another computer answers. */
  engineElsewhere(): boolean;
  /** Keys of the app that no text may hold. */
  secrets(): readonly string[];
  /** To the chat host's stream. Calls close together are one. */
  changed(state: PersonalState): void;
  skillsDir?: string;
  homeDir?: string;
  locale?(): string;
  now?(): number;
  /** Calls `run` again and again until the answer is called. */
  every?(ms: number, run: () => void): () => void;
  /** Sends one question of the app to the engine. Default: `sendMessage` of the chat's agent. */
  send?: AskerDeps['send'];
  /** The time zone of this computer. Default: what the system says now. */
  computerZone?(): string;
  /** A step failed by an error of the app. Holds no text of the user. */
  onFault?(where: string): void;
}

/** What lives as long as one open store. */
export interface Room {
  store: PersonalStore;
  runner: Runner;
  clock: Clock;
  writer: MemoryWriter;
  /** Works as long as the store is open, also while Personal is off. */
  keeper: Keeper;
}

const ZONE_MS = 60_000;

const STORE_SENTENCES: Readonly<Record<StoreProblem, string>> = {
  locked: 'Another copy of the app uses the data of Personal. Close it, then try again.',
  unreadable: 'The data of Personal is damaged and does not open.',
  newer: 'A newer version of the app wrote the data of Personal. Update this app.',
};

export class PersonalCore {
  saved: PersonalSaved;
  problem: StoreProblem | null = null;
  room: Room | null = null;
  /** The clock, the runs and the agent work. False from the first step of a stop. */
  isAtWork = false;
  /** The app quits: no store opens. */
  isShut = false;
  /** Opens the store and builds what works on it, or sets {@link problem}. */
  openStore: () => void = () => undefined;
  /** Lists that changed; none: something else of the state did. */
  moved: (lists?: Iterable<Rev>) => void = () => undefined;
  private readonly path: string;
  private computer: { zone: string; readAt: number } | null = null;

  constructor(readonly deps: PersonalDeps) {
    this.path = join(deps.dir, PERSONAL_SETTINGS_FILE);
    this.saved = readPersonalSaved(this.path);
  }

  // ---- Time ------------------------------------------------------------------------------------------------------

  now(): number {
    return this.deps.now?.() ?? Date.now();
  }

  zone(): string {
    const { timeZone } = this.saved.settings;
    return timeZone !== null && isZone(timeZone) ? timeZone : this.computerZone();
  }

  /** Read once a minute: the user can land in another zone while the app runs. */
  private computerZone(): string {
    const now = this.now();
    if (this.computer === null || Math.abs(now - this.computer.readAt) >= ZONE_MS) {
      this.computer = { zone: this.deps.computerZone?.() ?? computerZone(), readAt: now };
    }
    return this.computer.zone;
  }

  /** At a wake: the computer may be somewhere else. */
  readZoneAgain(): void {
    this.computer = null;
  }

  clock(): DayClock {
    return { now: this.now(), zone: this.zone() };
  }

  /** The local date of now, `YYYY-MM-DD`. */
  day(): string {
    return dateIn(this.now(), this.zone());
  }

  dayStart(): number {
    return startOfDay(this.day(), this.zone());
  }

  // ---- Settings --------------------------------------------------------------------------------------------------

  /** The settings with the zone that counts now: the runs, the clock and the tools read these. */
  settings(): PersonalSettings {
    return { ...this.saved.settings, timeZone: this.zone() };
  }

  isPaused(): boolean {
    const { isPaused, pausedUntil } = this.saved;
    return isPaused && (pausedUntil === null || pausedUntil > this.now());
  }

  /** The file first, so what is told is what stays. It is not in the store, so a problem of the store does not matter. */
  save(change: Partial<PersonalSaved>): void {
    const saved = { ...this.saved, ...change };
    writePersonalSaved(this.path, saved);
    this.saved = saved;
  }

  /** Another copy of the app may have written the file while it had the store. */
  readAgain(): void {
    this.saved = readPersonalSaved(this.path);
  }

  /** The model the thread answers with now. */
  modelId(): string | null {
    return this.saved.settings.modelId ?? this.deps.startModel();
  }

  /** The engine is on another computer, and the user has not allowed the notes to go there. */
  notesStay(): boolean {
    return this.deps.engineElsewhere() && !this.saved.settings.notesElsewhere;
  }

  // ---- The store -------------------------------------------------------------------------------------------------

  refuseProblem(): void {
    if (this.problem !== null) throw ApiError.conflict(STORE_SENTENCES[this.problem], 'personal-store');
  }

  /** The store, opened when it is needed the first time: who never uses Personal gets no file. */
  store(): PersonalStore {
    return this.open().store;
  }

  /** For all that Personal does only while it is on. */
  live(): Room {
    this.refuseProblem();
    if (!this.saved.on) throw ApiError.conflict('Personal is off.', 'personal-off');
    return this.open();
  }

  private open(): Room {
    if (this.room === null && this.problem === null && !this.isShut) this.openStore();
    this.refuseProblem();
    if (this.room === null) throw ApiError.unavailable('Personal is closing.');
    return this.room;
  }

  // ---- Steps -----------------------------------------------------------------------------------------------------

  every(ms: number, run: () => void): () => void {
    if (this.deps.every !== undefined) return this.deps.every(ms, run);
    const timer = setInterval(run, ms).unref();
    return () => clearInterval(timer);
  }

  /** The step's error is told of, and the next step goes on. False: it failed. */
  attempt(where: string, step: () => void): boolean {
    try {
      step();
      return true;
    } catch {
      this.deps.onFault?.(where);
      return false;
    }
  }

  async attemptWait(where: string, step: () => Promise<unknown>): Promise<boolean> {
    try {
      await step();
      return true;
    } catch {
      this.deps.onFault?.(where);
      return false;
    }
  }
}
