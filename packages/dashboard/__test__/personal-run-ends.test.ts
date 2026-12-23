/** The ends of a run that the agent does not give: it hangs, it dies, or the time of the run is over. */

import { afterEach, expect, it, vi } from 'vite-plus/test';

import { ACP_TIMEOUTS } from '../src/chat/acp/client.js';
import type { AgentHost, TurnResult } from '../src/chat/agent/agent-host.js';
import { PersonalRuns } from '../src/chat/agent/personal-run.js';
import type { HostRunInput } from '../src/personal/ports.js';
import { FakePersonal, fakeService, type FakeService, type Json } from './helpers/chat-fake.js';

const open: FakeService[] = [];
const limits = { ...ACP_TIMEOUTS };
afterEach(async () => {
  for (const fake of open.splice(0)) await fake.close();
  Object.assign(ACP_TIMEOUTS, limits);
  vi.useRealTimers();
});

const SLEEPS = { steps: [{ text: 'Half of it.' }, { sleepMs: 60_000 }] };

function rig(faults: Json): { fake: FakeService; personal: FakePersonal } {
  const personal = new FakePersonal();
  const fake = fakeService('chat-basic', {
    personal,
    mutate: (scenario) => {
      scenario.personal = { runs: [SLEEPS] };
      scenario.faults = faults;
    },
    timings: { cancelReplyMs: 200 },
  });
  open.push(fake);
  return { fake, personal };
}

const input = (more: Partial<HostRunInput> = {}): HostRunInput => ({
  runId: 'run-1',
  modelId: 'qwen3.5-4b',
  system: 'PERSONAL RUN SYSTEM',
  prompt: 'Job',
  addresses: [],
  web: false,
  schema: { type: 'object' },
  askAgain: 'Once more.',
  maxTurns: 6,
  maxMs: 300,
  thinking: 'low',
  signal: new AbortController().signal,
  onSession: () => {},
  onStep: () => {},
  ...more,
});

it.each<[string, Json, object]>([
  ['does not end its turn when it is told to', { ignoreCancel: true }, { value: null, cut: 'time' }],
  ['dies at the prompt', { exitOnPrompt: 1 }, { value: null, error: 'agent-crashed' }],
  ['never answers a new session', { hangOn: 'session/new' }, { sessionId: null, outcome: 'not-started' }],
])('an agent that %s', async (_name, faults, end) => {
  Object.assign(ACP_TIMEOUTS, { 'session/new': 300 });
  const { fake, personal } = rig(faults);
  expect(await fake.service.runHost.run(input())).toMatchObject(end);
  expect(personal.liveKeys()).toEqual([]);
  expect(fake.service.busyConversations()).toEqual([]);
});

it('a stop ends a run whose agent does not listen', async () => {
  const { fake } = rig({ ignoreCancel: true });
  const stop = new AbortController();
  const signal = stop.signal;
  const end = await fake.service.runHost.run(
    input({ signal, maxMs: 60_000, onSession: () => void setTimeout(() => stop.abort(), 300) }),
  );
  expect(end).toMatchObject({ value: null });
});

it('the time of a run is the time that the computer is awake', async () => {
  vi.useFakeTimers({ now: 0 });
  let expired = 0;
  let end = (_turn: TurnResult): void => undefined;
  const host = {
    createSession: async () => ({ sessionId: 's-1', web: false }),
    startTurn: (_id: string, _text: string, _load: unknown, _files: unknown, options: { sendable(): boolean }) => {
      options.sendable();
      return { done: new Promise<TurnResult>((resolve) => (end = resolve)) };
    },
    expireRun: () => {
      expired = Date.now();
      end({ turnId: 't-1', outcome: 'cancelled' });
    },
    cancel: () => undefined,
    closeSession: async () => undefined,
  } as unknown as AgentHost;
  const running = new PersonalRuns(host, () => []).run(input({ maxMs: 300_000 }));
  await vi.advanceTimersByTimeAsync(60_000);
  // The lid is closed for an hour: at the wake the one timer at work is over, whatever was left of it.
  await vi.advanceTimersToNextTimerAsync();
  await vi.advanceTimersByTimeAsync(230_000);
  expect(expired).toBe(0);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(expired).toBe(300_000);
  expect(await running).toMatchObject({ cut: 'time' });
});
