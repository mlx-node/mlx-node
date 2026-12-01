/**
 * The host stream sends each window a state when it differs from the last one that window was sent. An engine
 * heartbeat that moves only its clock and memory, which no host state field reads, sends the same state again only once
 * five seconds passed since that window's last state: the page's relative times and due labels tick on it.
 */

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { ChatService } from '../src/chat/service.js';
import type { ChatHostEvent, ChatHostState } from '../src/chat/types.js';
import type { LiveEvent, RuntimeLive } from '../src/live.js';
import { fakeService, until } from './helpers/chat-fake.js';
import { GIB, live, liveModel, liveTurn, process as liveProcess } from './helpers/observability-fixtures.js';

afterEach(() => {
  vi.restoreAllMocks();
});

const MODEL = 'qwen3.5-4b';
const STARTED = Date.now() - 60_000;

function heartbeat(beat: number, generated: number): RuntimeLive {
  const ts = STARTED + beat * 1_000;
  return live({
    now: ts,
    processes: [
      liveProcess({
        pid: process.pid,
        ts,
        mem: { active: (18 + beat / 10) * GIB, peak: 21 * GIB, cache: 2 * GIB, wiredLimit: 30 * GIB, rss: GIB },
        models: [liveModel(MODEL, { inFlight: 1, loadedAt: STARTED, pool: null })],
        turns: [liveTurn('t1', { model: MODEL, startedAt: STARTED, generatedTokens: generated })],
      }),
    ],
  }) as unknown as RuntimeLive;
}

const statesOf = (events: readonly ChatHostEvent[]): ChatHostState[] =>
  events.flatMap((event) => (event.type === 'state' ? [event.state] : []));

const generatedOf = (state: ChatHostState | undefined): number | null | undefined => state?.requests[0]?.generated;

/** The clock the push floor reads: it stands still until the test moves it. */
function standingClock(): { at: number } {
  const clock = { at: 1_000_000 };
  vi.spyOn(performance, 'now').mockImplementation(() => clock.at);
  return clock;
}

interface Rig {
  svc: ChatService;
  generated: number;
  /** One engine heartbeat; resolves once the state it schedules went to every window. */
  tick: () => Promise<void>;
  close: () => Promise<void>;
}

function hostRig(): Rig {
  let beat = 0;
  const listeners = new Set<(event: LiveEvent) => void>();
  const rig: Partial<Rig> & { generated: number } = { generated: 100 };
  const fake = fakeService('chat-basic', {
    live: {
      subscribe: (listener) => {
        listeners.add(listener);
        return () => listeners.delete(listener);
      },
      readNow: async () => heartbeat(beat, rig.generated),
    },
  });
  const svc = fake.service;
  const compute = svc.state.bind(svc);
  let computed = 0;
  vi.spyOn(svc, 'state').mockImplementation(async () => {
    const state = await compute();
    computed += 1;
    return state;
  });
  rig.svc = svc;
  rig.tick = async () => {
    beat += 1;
    const before = computed;
    for (const listener of listeners) listener({ type: 'runtime', snapshot: heartbeat(beat, rig.generated) });
    await until(() => computed > before);
  };
  rig.close = () => fake.close();
  return rig as Rig;
}

describe('host state pushes', () => {
  it('a state equal to the last one a window got is not sent; a changed one is; a new window gets the current one', async () => {
    standingClock();
    const rig = hostRig();
    const first: ChatHostEvent[] = [];
    const offFirst = rig.svc.watchHost((event) => first.push(event));
    try {
      await until(() => statesOf(first).length === 1);
      expect(generatedOf(statesOf(first)[0])).toBe(100);

      for (let k = 0; k < 10; k += 1) await rig.tick();
      rig.generated = 140;
      await rig.tick();
      await until(() => statesOf(first).length === 2);
      expect(statesOf(first).map(generatedOf)).toEqual([100, 140]);

      const second: ChatHostEvent[] = [];
      const offSecond = rig.svc.watchHost((event) => second.push(event));
      try {
        await until(() => statesOf(second).length === 1);
        expect(generatedOf(statesOf(second)[0])).toBe(140);

        for (let k = 0; k < 5; k += 1) await rig.tick();
        rig.generated = 180;
        await rig.tick();
        await until(() => statesOf(first).length === 3 && statesOf(second).length === 2);
        expect(statesOf(first).map(generatedOf)).toEqual([100, 140, 180]);
        expect(statesOf(second).map(generatedOf)).toEqual([140, 180]);
      } finally {
        offSecond();
      }
    } finally {
      offFirst();
      await rig.close();
    }
  }, 20_000);

  // Mutations: no floor (an equal state never goes again); one floor for all windows; a changed state that waits.
  it('an equal state goes again once five seconds passed since that window got one; a changed one goes at once', async () => {
    const clock = standingClock();
    const rig = hostRig();
    const first: ChatHostEvent[] = [];
    const offFirst = rig.svc.watchHost((event) => first.push(event));
    try {
      await until(() => statesOf(first).length === 1);
      for (const step of [1_000, 2_000, 1_999]) {
        clock.at += step;
        await rig.tick();
      }
      expect(statesOf(first)).toHaveLength(1);
      clock.at += 1;
      await rig.tick();
      expect(statesOf(first)).toHaveLength(2);
      clock.at += 1_000;
      await rig.tick();
      expect(statesOf(first)).toHaveLength(2);
      rig.generated = 140;
      clock.at += 500;
      await rig.tick();
      expect(statesOf(first).map(generatedOf)).toEqual([100, 100, 140]);

      clock.at += 500;
      const second: ChatHostEvent[] = [];
      const offSecond = rig.svc.watchHost((event) => second.push(event));
      try {
        await until(() => statesOf(second).length === 1);
        clock.at += 4_500;
        await rig.tick();
        expect(statesOf(first)).toHaveLength(4);
        expect(statesOf(second)).toHaveLength(1);
        clock.at += 500;
        await rig.tick();
        expect(statesOf(first)).toHaveLength(4);
        expect(statesOf(second)).toHaveLength(2);
        expect(statesOf(first).map(generatedOf)).toEqual([100, 100, 140, 140]);
        expect(statesOf(second).map(generatedOf)).toEqual([140, 140]);
      } finally {
        offSecond();
      }
    } finally {
      offFirst();
      await rig.close();
    }
  }, 20_000);
});
