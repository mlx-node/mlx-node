/**
 * The agent host, the monitors and the notices of Personal as a test plays them, and a runner with its clock on a real
 * store. Time stands still until the test moves it.
 */

import { Clock, type Chore } from '../../src/personal/clock.js';
import { Keeper } from '../../src/personal/keeper.js';
import type {
  HostRunEnd,
  HostRunInput,
  JobPatch,
  JobRow,
  MonitorChecker,
  MonitorLook,
  MonitorNews,
  NewJob,
  PersonalNotices,
  PersonalStore,
  RunGate,
  RunHost,
} from '../../src/personal/ports.js';
import { Runner, type RunnerOptions } from '../../src/personal/runner.js';
import type { MonitorTarget, PersonalSettings } from '../../src/personal/types.js';
import { START, testStore, type TestStore } from './personal-store.js';

export function testSettings(more: Partial<PersonalSettings> = {}): PersonalSettings {
  return {
    agentName: 'Ada',
    userName: 'Mara',
    style: 'short',
    styleNote: '',
    language: 'en',
    brief: { on: false, time: '08:00', days: 'daily', wishes: '' },
    quiet: { on: false, from: '22:00', to: '07:00' },
    perDay: 0,
    timeZone: 'Europe/Berlin',
    learn: true,
    modelId: null,
    onBattery: true,
    notesElsewhere: false,
    ...more,
  };
}

/** Lets every promise that is ready go on. */
export async function settle(): Promise<void> {
  for (let i = 0; i < 3; i++) await new Promise((resolve) => setImmediate(resolve));
}

/** The gate lets a run start on a model that is in memory. */
export const FREE = { free: true, modelId: 'model-1', loads: false } satisfies RunGate;

const NO_END: HostRunEnd = {
  sessionId: null,
  outcome: 'completed',
  value: null,
  text: null,
  cut: null,
  error: null,
  pages: [],
  opened: [],
  tokens: 100,
};

export interface FakeRun {
  input: HostRunInput;
  sessionId: string | null;
  end(end?: Partial<HostRunEnd>): Promise<void>;
}

/** A run ends when the test ends it, or as cancelled when the app stops it. */
export class FakeRunHost implements RunHost {
  readonly runs: FakeRun[] = [];
  /** The next runs cannot start. */
  refuses = false;
  /** The code of a start that failed. */
  startError = 'agent';

  get last(): FakeRun {
    const run = this.runs.at(-1);
    if (run === undefined) throw new Error('no run started');
    return run;
  }

  run(input: HostRunInput): Promise<HostRunEnd> {
    const sessionId = this.refuses ? null : `run-${this.runs.length + 1}`;
    return new Promise((resolve) => {
      const end = async (given: Partial<HostRunEnd> = {}): Promise<void> => {
        resolve({ ...NO_END, sessionId, ...given });
        await settle();
      };
      this.runs.push({ input, sessionId, end });
      if (sessionId === null) return void end({ outcome: 'not-started', error: this.startError });
      input.signal.addEventListener('abort', () => void end({ outcome: 'cancelled' }));
      input.onSession(sessionId);
    });
  }
}

export class FakeNotices implements PersonalNotices {
  told: Array<Parameters<PersonalNotices['tell']>[0]> = [];
  many: string[][] = [];
  gone: string[] = [];
  tell(message: Parameters<PersonalNotices['tell']>[0]): void {
    this.told.push(message);
  }
  tellMany(_count: number, _at: number, ids: readonly string[] = []): void {
    this.many.push([...ids]);
  }
  over(ids: readonly string[]): void {
    this.gone.push(...ids);
  }
}

export function news(slot: string, more: Partial<MonitorNews> = {}): MonitorNews {
  return {
    slot,
    summary: `Changed to ${slot}`,
    data: `New: ${slot}`,
    sources: [{ title: 'Shop', url: 'https://shop.example/5090' }],
    ...more,
  };
}

/** Each look waits for the test, or takes the answer of `answers` at once. */
export class FakeChecker implements MonitorChecker {
  readonly looks: Array<{ target: MonitorTarget; seen: string | null; answer(look: MonitorLook): Promise<void> }> = [];
  answer: ((target: MonitorTarget, seen: string | null) => MonitorLook) | null = null;

  look(target: MonitorTarget, seen: string | null, signal: AbortSignal): Promise<MonitorLook> {
    return new Promise((resolve) => {
      const answer = async (look: MonitorLook): Promise<void> => {
        resolve(look);
        await settle();
      };
      this.looks.push({ target, seen, answer });
      signal.addEventListener('abort', () => resolve({ type: 'failed', code: 'closed', reason: '', retryAt: null }));
      if (this.answer !== null) resolve(this.answer(target, seen));
    });
  }

  problem(): Promise<string | null> {
    return Promise.resolve(null);
  }
}

export interface Parts extends Pick<TestStore, 'clock' | 'dir'> {
  store: PersonalStore;
  runner: Runner;
  ticker: Clock;
  /** It never works by itself here. */
  keeper: Keeper;
  host: FakeRunHost;
  checker: FakeChecker;
  notices: FakeNotices;
  settings: PersonalSettings;
  gate: { now: RunGate; asked: Array<{ mayUseBattery: boolean }> };
  isPaused: boolean;
  chores: Chore[];
  /** How often the notes of a passed day were ended. */
  ended: number;
  removed: string[];
  faults: string[];
  /** Moves the time, ticks once and lets everything go on. */
  after(ms: number): Promise<void>;
  at(moment: number): Promise<void>;
  /** The app ends and starts again on the same store. `kill`: without a word to the run. */
  restart(kill?: boolean): Promise<void>;
}

/** A runner and a clock, started. */
export async function personalParts(
  settings: Partial<PersonalSettings> = {},
  prepare?: (store: PersonalStore) => void,
  options: Partial<RunnerOptions> = {},
): Promise<Parts> {
  const test = testStore();
  const parts: Parts = {
    ...test,
    store: test.store,
    clock: test.clock,
    host: new FakeRunHost(),
    checker: new FakeChecker(),
    notices: new FakeNotices(),
    settings: testSettings(settings),
    gate: { now: FREE, asked: [] },
    isPaused: false,
    chores: [],
    ended: 0,
    removed: [],
    faults: [],
    runner: undefined as unknown as Runner,
    ticker: undefined as unknown as Clock,
    keeper: undefined as unknown as Keeper,
    after: (ms) => parts.at(test.clock.now + ms),
    async at(moment) {
      test.clock.now = moment;
      parts.ticker.tick();
      await settle();
    },
    async restart(kill = false) {
      await parts.ticker.stop();
      if (!kill) await parts.runner.close();
      parts.host = new FakeRunHost();
      parts.checker = new FakeChecker();
      parts.store = test.reopen();
      start();
      await settle();
    },
  };
  const onFault = (where: string): void => void parts.faults.push(where);
  const start = (): void => {
    const shared = {
      store: parts.store,
      notices: parts.notices,
      settings: () => parts.settings,
      isPaused: () => parts.isPaused,
      now: () => test.clock.now,
      onFault,
    };
    parts.runner = new Runner({
      ...shared,
      host: parts.host,
      checker: parts.checker,
      mayRun: (asked) => {
        parts.gate.asked.push(asked);
        return Promise.resolve(parts.gate.now);
      },
      webRules: () => '# Web rules',
      ...options,
    });
    parts.ticker = new Clock({
      ...shared,
      runner: parts.runner,
      chores: parts.chores,
      every: () => () => undefined,
    });
    parts.keeper = new Keeper({
      ...shared,
      endPassed: () => void parts.ended++,
      removeSessions: (ids) => void parts.removed.push(...ids),
      every: () => () => undefined,
    });
    parts.runner.open();
    parts.ticker.start();
  };
  test.clock.now = START;
  prepare?.(parts.store);
  start();
  await settle();
  return parts;
}

/** A job as it is after some time at work. */
export function put(store: PersonalStore, job: NewJob, more: JobPatch): JobRow {
  return store.patchJob(store.addJob(job).id, more)!;
}

/** The value of a run that tells `message`. */
export function told(message: string, more: Record<string, unknown> = {}): Record<string, unknown> {
  return { result: 'tell', message, reason: 'It fits.', ...more };
}
