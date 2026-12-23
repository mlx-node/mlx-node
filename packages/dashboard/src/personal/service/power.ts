/**
 * On, off, pause, start, reset and quit. What stops, stops in one order: the clock, the questions of the app, the run,
 * the agent, the keys; only then the store changes. Each stop ends before the next thing starts, and what counts at its
 * end is what the user wants then.
 */

import { ApiError } from '../../api/errors.js';
import { whenAt } from '../day-words.js';
import type { PersonalApi, PersonalStore } from '../ports.js';
import { plainMessage } from '../run-end.js';
import { changedSettings, defaultPersonalSaved } from '../settings.js';
import type { PersonalSettings, PersonalStart, When } from '../types.js';
import { localOf } from '../zone-time.js';
import type { PersonalCore } from './core.js';
import type { EngineDesk } from './engine.js';
import { emptyFolder, hasStoreFile, setStoreAside } from './folder.js';
import type { ThreadDesk } from './thread.js';

const RETRY_MS = 20_000;
const NOT_PAUSED = { isPaused: false, pausedUntil: null };

export interface PowerParts {
  /** Opens the store and builds what works on it, or sets the problem. */
  openRoom(): void;
  engine: EngineDesk;
  thread: ThreadDesk;
  agent: { revokeAll(): void; close(): Promise<void> };
  board: { allMoved(): void; push(): void; close(): void };
}

export class Power {
  /** Each move waits for the one before it. */
  private tail: Promise<void> = Promise.resolve();
  private moves = 0;
  /** Personal was off, so what passed since then is not made up for. */
  private wasOff: boolean;
  private stopRetry: (() => void) | null = null;
  private closing: Promise<void> | null = null;
  private hasAsked = false;
  /** The date and the zone that the plans of the jobs were last told in. */
  private place: string;
  private quits = (): void => undefined;
  private readonly quit = new Promise<void>((resolve) => (this.quits = resolve));

  constructor(
    private readonly core: PersonalCore,
    private readonly parts: PowerParts,
  ) {
    this.wasOff = !core.saved.on;
    this.place = this.placeNow();
  }

  // ---- The app starts and ends -----------------------------------------------------------------------------------

  /** Who never used Personal gets no store. */
  open(): void {
    const { core } = this;
    if (core.saved.on || core.saved.isSetUp || hasStoreFile(core.deps.dir)) this.openStore();
    this.begin();
    this.parts.board.push();
  }

  /** Once for all who ask. */
  close(): Promise<void> {
    this.closing ??= this.shut();
    return this.closing;
  }

  private async shut(): Promise<void> {
    const { core, parts } = this;
    // What the menu bar knows last is what the user chose last.
    parts.board.push();
    core.isShut = true;
    core.isAtWork = false;
    this.quits();
    this.endRetry();
    await this.move(async () => {
      await this.halt('quit');
      await core.attemptWait('broker', () => parts.agent.close());
      parts.board.close();
      core.room?.keeper.stop();
      core.attempt('store', () => core.room?.store.close());
      core.room = null;
    });
  }

  /** For the first need of the store too. Another copy of the app may let go of it soon. */
  openStore(): void {
    const { core } = this;
    if (core.room !== null || core.isShut) return;
    this.parts.openRoom();
    if (core.problem === 'locked') this.stopRetry ??= core.every(RETRY_MS, () => this.retry());
    else this.endRetry();
  }

  private retry(): void {
    const { core } = this;
    // That copy may have changed the switches.
    core.readAgain();
    // Turned on while it waited here: what passed before is not made up for.
    this.wasOff ||= !core.saved.on;
    this.openStore();
    if (core.room === null) return core.moved();
    this.begin();
    this.parts.board.allMoved();
  }

  private endRetry(): void {
    this.stopRetry?.();
    this.stopRetry = null;
  }

  // ---- Work begins and stops -------------------------------------------------------------------------------------

  /** Starts the work when Personal is on, its store is open and nothing is still stopping. Safe at any time. */
  private begin(): void {
    const { core } = this;
    const { room } = core;
    if (room === null || !core.saved.on || core.isAtWork || core.isShut || this.moves > 0) return;
    // At once: a job that the user makes during the wait below did not pass while Personal was off.
    if (this.wasOff) core.attempt('turn-on', () => room.clock.turnOn());
    this.wasOff = false;
    if (this.waitsForApp()) return;
    core.isAtWork = true;
    // Each alone: without the clock's beat nothing would ever try again.
    core.attempt('start', () => room.runner.open());
    core.attempt('start', () => room.clock.start());
    core.moved();
  }

  /** A due job that reads the web must not hear that it is off, only because the app did not read its settings yet. */
  private waitsForApp(): boolean {
    const { ready } = this.core.deps;
    if (ready === undefined || this.hasAsked) return false;
    this.hasAsked = true;
    void this.move(async () => {
      await Promise.race([this.core.attemptWait('ready', ready), this.quit]);
    });
    return true;
  }

  private move(step: () => Promise<void>): Promise<void> {
    this.moves += 1;
    const done = this.tail.then(step).finally(() => {
      this.moves -= 1;
      this.begin();
    });
    this.tail = done.catch(() => undefined);
    return done;
  }

  /** `off`: what waits is dropped. `again` and `quit`: it goes on when the work begins again. */
  private async halt(how: 'off' | 'again' | 'quit'): Promise<void> {
    const { core, parts } = this;
    const { room } = core;
    if (room !== null) await core.attemptWait('clock', () => room.clock.stop());
    await core.attemptWait('asks', () => parts.engine.asker.stop());
    if (room !== null) {
      // The app does not end under this run, so it counts as no cut.
      if (how === 'again') room.runner.giveWay();
      await core.attemptWait('runs', () => (how === 'off' ? room.runner.off() : room.runner.close()));
    }
    await core.attemptWait('agent', () => core.deps.thread.stop());
    await parts.thread.settled();
    parts.agent.revokeAll();
  }

  /** The moves asked for so far have ended. */
  settled(): Promise<void> {
    return this.tail;
  }

  // ---- The switches ----------------------------------------------------------------------------------------------

  /** The first run's answers. A second press, or one on another device, changes nothing. */
  start({ userName, language, style, brief, quiet, learn }: PersonalStart): void {
    const { core } = this;
    core.refuseProblem();
    if (core.saved.on) return;
    const settings = this.settingsWith({ userName, language, style, brief, quiet, learn });
    const store = core.store();
    const learned = core.saved.settings.learn;
    core.save({ ...NOT_PAUSED, on: true, isSetUp: true, settings });
    if (learn !== learned) core.room?.writer.skip();
    core.attempt('hello', () => this.sayHello(store));
    this.begin();
    core.moved(['settings']);
  }

  /** The first card of the thread, for a new user only. They are looking at it, so it is no news. */
  private sayHello(store: PersonalStore): void {
    if (store.messages({ limit: 1 }).length > 0) return;
    const { agentName, learn } = this.core.saved.settings;
    const notes = learn ? 'keep notes of what you tell me' : 'keep the notes you ask me for';
    const text = `I am ${agentName}. I can remind you, watch a page for you, look things up at a time you choose, and ${notes}. I work only while Portato runs. Your notes stay on your computer.`;
    const now = this.core.now();
    store.readMessages([store.addMessage(plainMessage('hello', 'Hello', text), now).id], now);
  }

  /** Works also when the store has a problem: it opens again later, and what counts then is what the user wants. */
  async power(on: boolean): Promise<void> {
    const { core } = this;
    this.readShared();
    if (on) {
      if (core.problem === null) core.openStore();
      if (core.problem === null) core.store();
      if (core.saved.on) return;
      core.save({ ...NOT_PAUSED, on: true, isSetUp: true });
      this.begin();
      return core.moved(['settings']);
    }
    // A second Off waits for the first one.
    if (!core.saved.on) return this.tail;
    core.save({ ...NOT_PAUSED, on: false });
    core.isAtWork = false;
    this.wasOff = true;
    core.moved(['settings']);
    await this.move(() => this.halt('off'));
  }

  // Today leaves out what a pause holds, and it is read again when `settings` moves.

  pause(until: When | null): void {
    const { runner } = this.core.live();
    const at = until === null ? null : whenAt(until, this.core.clock(), this.core.saved.settings.quiet);
    if (at !== null && at <= this.core.now()) return this.resume();
    this.core.save({ isPaused: true, pausedUntil: at });
    runner.pause();
    this.core.moved(['settings']);
  }

  resume(): void {
    const { clock } = this.core.live();
    if (!this.core.saved.isPaused) return;
    this.core.save(NOT_PAUSED);
    clock.tick();
    this.core.moved(['settings']);
  }

  /** With each beat of the clock: a pause that has ended is over in the file too, and a new day has other words. */
  beat(): void {
    const { core } = this;
    this.followPlace();
    if (core.saved.isPaused && !core.isPaused()) {
      core.attempt('pause', () => core.save(NOT_PAUSED));
      core.moved(['settings']);
    }
    // Times pass without a change of any row.
    core.moved();
  }

  private placeNow(): string {
    return `${this.core.day()} ${this.core.zone()}`;
  }

  /** "Tomorrow at 17:00" in the plan of a job is "Today at 17:00" the next day, and another hour in another zone. */
  private followPlace(): void {
    const place = this.placeNow();
    if (place === this.place) return;
    this.place = place;
    this.core.moved(['jobs']);
  }

  /** Another copy of the app that has the store may have written the settings too. */
  private readShared(): void {
    if (this.core.problem !== null) this.core.readAgain();
  }

  change(patch: Partial<PersonalSettings>): void {
    const { core } = this;
    this.readShared();
    const before = core.saved.settings;
    const settings = this.settingsWith(patch);
    core.save({ settings });
    // What was typed on the other side of the switch is not read for notes.
    if (settings.learn !== before.learn) core.room?.writer.skip();
    if (core.isAtWork) core.room?.clock.tick();
    this.followPlace();
    core.moved(['settings']);
  }

  private settingsWith(patch: Partial<PersonalSettings>): PersonalSettings {
    const { settings, refused } = changedSettings(this.core.saved.settings, patch);
    if (refused.length > 0) throw ApiError.badRequest(`Field "${refused[0]}" is not valid.`);
    return settings;
  }

  // ---- Reset -----------------------------------------------------------------------------------------------------

  async reset(what: Parameters<PersonalApi['reset']>[0]): Promise<void> {
    if (what === 'aside') return this.setAside();
    this.core.refuseProblem();
    this.core.store();
    return what === 'memory' ? this.forget() : this.deleteAll();
  }

  /** The live session knows the notes, so it ends. Everything else goes on after it. */
  private forget(): Promise<void> {
    const { core, parts } = this;
    core.isAtWork = false;
    return this.move(async () => {
      await this.halt('again');
      const live = parts.thread.liveId();
      if (live !== null) await core.attemptWait('session', () => core.deps.thread.close(live));
      core.store().reset('memory');
      parts.thread.forget();
      core.moved();
    });
  }

  /** Off first, so an end of the app in the middle leaves it off. */
  private deleteAll(): Promise<void> {
    const { core, parts } = this;
    core.save({ ...NOT_PAUSED, on: false });
    core.isAtWork = false;
    this.wasOff = true;
    core.moved(['settings']);
    return this.move(async () => {
      await this.halt('off');
      const steps = [
        core.attempt('store', () => core.store().reset('all')),
        await core.attemptWait('agent', () => core.deps.thread.wipe()),
        core.attempt('files', () => emptyFolder(core.deps.dir)),
      ];
      parts.thread.forget();
      // After a failed step it still counts as set up: only then is there a button to try again.
      core.save({ ...defaultPersonalSaved(), isSetUp: steps.includes(false) });
      parts.board.allMoved();
      if (steps.includes(false)) throw ApiError.internal('Some files of Personal could not be deleted. Try again.');
    });
  }

  /** Only for a store that is damaged. Its file stays under another name. */
  private setAside(): Promise<void> {
    const { core, parts } = this;
    return this.move(async () => {
      if (core.problem !== 'unreadable') {
        core.refuseProblem();
        throw ApiError.conflict('The data of Personal opens, so there is nothing to set aside.');
      }
      const { date, time } = localOf(core.now(), core.zone());
      try {
        setStoreAside(core.deps.dir, `${date}-${time.replace(':', '')}`);
      } catch {
        throw ApiError.internal('The damaged file could not get another name.');
      }
      this.openStore();
      parts.board.allMoved();
      core.refuseProblem();
    });
  }
}
