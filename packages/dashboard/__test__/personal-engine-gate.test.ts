/** Who comes before the app's own work on the engine: the user, their other programs, their battery and their memory. */

import { describe, expect, it } from 'vite-plus/test';

import { pressureOf } from '../src/personal/app.js';
import {
  type AskGate,
  AWAY_SECONDS,
  EngineGate,
  type EngineGateDeps,
  type EngineState,
} from '../src/personal/engine-gate.js';
import type { Presence, RunGate } from '../src/personal/ports.js';
import { live, process as liveProcess } from './helpers/observability-fixtures.js';

const NOW = 1_800_000_000_000;

const model = (id: string, contextTokens: number | null = 65_536): EngineState['models'][number] => ({
  id,
  base: id,
  variant: '4-bit',
  format: 'mlx',
  contextTokens,
  sizeBytes: null,
  images: false,
  family: null,
});

const IDLE: EngineState = {
  inference: 'ready',
  loading: [],
  resident: [{ modelId: 'big', sizeBytes: null }],
  answers: [{ modelId: 'big', inFlight: 0, maxConcurrent: 4, queued: 0, lastStart: null }],
  requests: [],
  models: [model('big'), model('small', null)],
  defaultModelId: 'big',
  active: [],
};

const AWAY: Presence = { asleep: false, onBattery: false, locked: false, idleSeconds: AWAY_SECONDS };

const conversation = (over: Partial<EngineState['active'][number]>): EngineState['active'][number] => ({
  conversationId: 'c-1',
  mode: 'chat',
  busy: false,
  promptedAt: null,
  waiting: false,
  asks: 0,
  background: false,
  helpers: false,
  tasks: 0,
  op: null,
  ...over,
});

const request = (session: string | null): EngineState['requests'][number] => ({
  session,
  modelId: 'big',
  phase: 'decode',
  startedAt: NOW,
  prefillDone: null,
  prefillTotal: null,
  generated: 4,
});

function gate(state: Partial<EngineState> = {}, over: Partial<EngineGateDeps> = {}): EngineGate {
  return new EngineGate({
    endpoint: async () => ({ url: 'http://127.0.0.1:1', token: 't' }),
    remote: () => false,
    state: async () => ({ ...IDLE, ...state }),
    pressure: async () => 'normal',
    pictures: () => false,
    views: () => false,
    threadBusy: () => false,
    runWorks: () => false,
    asks: () => false,
    typedAt: () => 0,
    presence: () => AWAY,
    modelId: () => null,
    own: new Set(),
    now: () => NOW,
    ...over,
  });
}

const engineGovernor = {
  hostPressure: 'normal' as const,
  growthAllowed: true,
  hostSpareBytes: null,
  hostSpareReserveBytes: 0,
  hostHeadroomBytes: null,
  publicationsRefused: 0,
  diskStatePublications: 0,
  deniedReservations: 0,
  metalOutOfMemory: 0,
};

const whyOf = (result: AskGate | RunGate): string => (result.free ? 'free' : result.why);
const ask = async (g: EngineGate): Promise<string> => whyOf(await g.forAsk('quiet', false));
const run = async (g: EngineGate): Promise<string> => whyOf(await g.forRun({ mayUseBattery: false }));

describe('the user comes first', () => {
  it('is free on an idle engine, with what a question needs', async () => {
    expect(await gate().forAsk('quiet', false)).toEqual({
      free: true,
      url: 'http://127.0.0.1:1',
      token: 't',
      modelId: 'big',
      loads: false,
      window: 65_536,
    });
    expect(await gate().forRun({ mayUseBattery: false })).toEqual({ free: true, modelId: 'big', loads: false });
  });

  it('waits for a turn in any mode, a view that is built, a load, a picture, another program and a key just pressed', async () => {
    const taken: Array<[Partial<EngineState>, Partial<EngineGateDeps>]> = [
      [{ active: [conversation({ busy: true, mode: 'work' })] }, {}],
      [{ active: [conversation({ background: true })] }, {}],
      [{ active: [conversation({ op: 'compact' })] }, {}],
      [{ requests: [request('somebody')] }, {}],
      [{ requests: [request(null)] }, {}],
      [{ answers: [{ ...IDLE.answers[0], queued: 1 }] }, {}],
      [{ loading: [{ modelId: 'big', startedAt: NOW, phase: 'weights', stepsDone: null, steps: null }] }, {}],
      [{}, { pictures: () => true }],
      [{}, { views: () => true }],
      [{}, { threadBusy: () => true }],
      [{}, { typedAt: () => NOW - 1_000 }],
    ];
    for (const [state, over] of taken) {
      expect(await ask(gate(state, over))).toBe('busy');
      expect(await run(gate(state, over))).toBe('busy');
    }
  });

  it('sees a key that was pressed while it still read the engine', async () => {
    let typedAt = 0;
    const g = gate({}, { typedAt: () => typedAt, pressure: async () => ((typedAt = NOW), 'normal') });
    expect(await ask(g)).toBe('busy');
  });

  it('does not wait for a card that waits for the user, a command that was left running, or its own request', async () => {
    const idle: Array<Partial<EngineState>> = [
      { active: [conversation({ busy: true, waiting: true, asks: 1 })] },
      { active: [conversation({ tasks: 2 })] },
      { requests: [request('mine')] },
      { active: [conversation({ conversationId: 'mine', busy: true })] },
    ];
    for (const state of idle) expect(await ask(gate(state, { own: new Set(['mine']) }))).toBe('free');
  });

  it('never lets a run and a question work side by side', async () => {
    expect(await ask(gate({}, { runWorks: () => true }))).toBe('busy');
    const asks = { asks: () => true };
    expect(await run(gate({}, asks))).toBe('busy');
    // The asker is asking when it looks at the gate itself.
    expect(await ask(gate({}, asks))).toBe('free');
  });
});

describe('which model', () => {
  it('asks the one in memory, not the one of the settings', async () => {
    const result = await gate({}, { modelId: () => 'small' }).forAsk('quiet', false);
    expect(result).toMatchObject({ modelId: 'big', loads: false });
  });

  it('with none in memory lets only the tidy and a run load one', async () => {
    const empty = { resident: [] };
    expect(await ask(gate(empty))).toBe('no-model');
    expect(await gate(empty, { modelId: () => 'small' }).forAsk('away', true)).toMatchObject({
      free: true,
      modelId: 'small',
      loads: true,
      window: null,
    });
    expect(await gate(empty, { modelId: () => 'deleted' }).forRun({ mayUseBattery: false })).toEqual({
      free: true,
      modelId: 'big',
      loads: true,
    });
    expect(await run(gate({ ...empty, models: [], defaultModelId: null }))).toBe('no-model');
  });
});

describe('the computer', () => {
  it('needs an engine of its own', async () => {
    expect(await ask(gate({ inference: 'stopped' }))).toBe('engine-off');
    expect(await ask(gate({}, { endpoint: async () => null }))).toBe('engine-off');
    expect(await ask(gate({}, { state: () => Promise.reject(new Error('gone')) }))).toBe('engine-off');
    expect(await ask(gate({}, { remote: () => true }))).toBe('other-computer');
  });

  it('loads nothing when memory is short, and does nothing when it is very short', async () => {
    const warning = { pressure: async () => 'warning' as const };
    expect(await ask(gate({}, warning))).toBe('free');
    expect(await run(gate({ resident: [] }, warning))).toBe('memory');
    expect(await ask(gate({}, { pressure: async () => 'critical' }))).toBe('memory');
  });

  it('asks macOS for the memory while no model is in memory: the engine says nothing then', async () => {
    const asked: string[] = [];
    const macOS = async () => (asked.push('macOS'), 'warning' as const);
    const engine = (more: Parameters<typeof liveProcess>[0]) => ({
      ...liveProcess(more),
      models: [],
      intervalMs: 1_000,
    });
    const pressure = (...processes: ReturnType<typeof engine>[]) =>
      pressureOf({ readNow: async () => ({ ...live(), processes }) }, macOS);
    const governor = (level: 'normal' | 'critical') => ({ ...engineGovernor, pressure: level });
    expect(await pressure(engine({ governor: governor('normal') }), engine({ governor: governor('critical') }))).toBe(
      'critical',
    );
    expect(asked).toEqual([]);
    const idle = engine({ governor: null });
    expect(await pressure(idle)).toBe('warning');
    expect(await pressure()).toBe('warning');
    // An engine that has ended says nothing about now.
    expect(await pressure(engine({ status: 'dead', governor: governor('normal') }))).toBe('warning');
    expect(await run(gate({ resident: [] }, { pressure: () => pressure(idle) }))).toBe('memory');
  });

  it('keeps runs off the battery unless they may use it', async () => {
    const onBattery = gate({}, { presence: () => ({ ...AWAY, onBattery: true }) });
    expect(await run(onBattery)).toBe('battery');
    expect(whyOf(await onBattery.forRun({ mayUseBattery: true }))).toBe('free');
    expect(whyOf(await onBattery.forAsk('quiet', false))).toBe('free');
    expect(whyOf(await onBattery.forAsk('away', true))).toBe('battery');
  });

  it('takes nobody for away until the app knows', async () => {
    const cases: Array<[Presence | null, string]> = [
      [null, 'present'],
      [{ ...AWAY, idleSeconds: AWAY_SECONDS - 1 }, 'present'],
      [{ ...AWAY, idleSeconds: 0, locked: true }, 'free'],
      [{ ...AWAY, asleep: true }, 'present'],
      [AWAY, 'free'],
    ];
    for (const [presence, why] of cases) {
      expect(whyOf(await gate({}, { presence: () => presence }).forAsk('away', true))).toBe(why);
    }
  });
});
