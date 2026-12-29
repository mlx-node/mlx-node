/** Opens the store and builds what works on it: the runner, the clock, the keeper and the app's own questions. */

import { Clock } from '../clock.js';
import { Handover } from '../handover.js';
import { Keeper } from '../keeper.js';
import { MemoryWriter } from '../memory-writer.js';
import type { MonitorChecker } from '../ports.js';
import { Runner } from '../runner.js';
import { openPersonalStore } from '../store/open.js';
import { Tidy } from '../tidy.js';
import { dateIn } from '../zone-time.js';
import type { PersonalCore, Room } from './core.js';
import type { EngineDesk } from './engine.js';

export interface RoomParts {
  engine: EngineDesk;
  checker: MonitorChecker;
  isThreadBusy(): boolean;
  /** The keys of the tools, beside those of the app. */
  secrets(): readonly string[];
  /** With each beat of the clock. */
  onBeat(): void;
}

export function openRoom(core: PersonalCore, parts: RoomParts): void {
  const opened = openPersonalStore({
    dir: core.deps.dir,
    now: () => core.now(),
    dayOf: (at) => dateIn(at, core.zone()),
  });
  if ('problem' in opened) {
    core.problem = opened.problem;
    return;
  }
  core.problem = null;
  core.room = furnish(core, parts, opened.store);
  opened.store.onChange = (moved) => core.moved(moved);
  core.room.keeper.start();
}

function furnish(core: PersonalCore, parts: RoomParts, store: Room['store']): Room {
  const { deps } = core;
  const { engine } = parts;
  const shared = {
    store,
    notices: deps.notices,
    settings: () => core.settings(),
    isPaused: () => core.isPaused(),
    now: () => core.now(),
    onFault: (where: string) => deps.onFault?.(where),
  };
  const runner = new Runner({
    ...shared,
    host: engine.runs,
    checker: parts.checker,
    mayRun: (options) => engine.gate.forRun(options),
    webRules: () => deps.webRules(),
    sourceProblem: (source) => core.sourceProblem(source),
    secrets: () => [...deps.secrets(), ...parts.secrets()],
    ...(deps.locale === undefined ? {} : { locale: () => deps.locale!() }),
    onMove: () => core.moved(),
  });
  const quiet = {
    store,
    asker: engine.asker,
    busy: () => parts.isThreadBusy(),
    zone: () => core.zone(),
    now: () => core.now(),
  };
  const writer = new MemoryWriter({ ...quiet, learn: () => core.saved.settings.learn });
  const tidy = new Tidy(quiet);
  const clock = new Clock({
    ...shared,
    runner,
    chores: [writer, new Handover(quiet), tidy],
    every: (ms, run) =>
      core.every(ms, () => {
        run();
        parts.onBeat();
      }),
  });
  const keeper = new Keeper({
    ...shared,
    endPassed: () => void tidy.endPassed(),
    removeSessions: (ids) => void core.attemptWait('sessions', () => deps.thread.remove(ids)),
    every: (ms, run) => core.every(ms, run),
  });
  return { store, runner, clock, writer, keeper };
}
