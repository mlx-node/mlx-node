/** The ends of a run that the agent does not give: it hangs, it dies, or the time of the run is over. */

import { afterEach, expect, it, vi } from 'vite-plus/test';

import { ACP_TIMEOUTS } from '../src/chat/acp/client.js';
import type { AgentHost, RunTap, TurnResult } from '../src/chat/agent/agent-host.js';
import { PersonalRuns, RUN_LAST_MS } from '../src/chat/agent/personal-run.js';
import type { WebResult } from '../src/chat/web/result-text.js';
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
  reads: 'nothing',
  schema: { type: 'object' },
  askAgain: 'Once more.',
  maxTurns: 6,
  maxMs: 300,
  thinking: 'low',
  signal: new AbortController().signal,
  onSession: () => {},
  onPrompt: () => {},
  onText: () => {},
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

/** An agent whose turns end when the test says so, or when the time of the run is over. */
function played() {
  const sent: string[] = [];
  const expired: number[] = [];
  let tap: RunTap | undefined;
  let end = (_turn: TurnResult): void => undefined;
  const host = {
    createSession: async (made: { run: { tap: RunTap } }) => {
      ({ tap } = made.run);
      return { sessionId: 's-1', web: false, accounts: { mail: false, messages: false, github: false } };
    },
    startTurn: (_id: string, text: string, _load: unknown, _files: unknown, options: { sendable(): boolean }) => {
      sent.push(text);
      options.sendable();
      return { done: new Promise<TurnResult>((resolve) => (end = resolve)) };
    },
    expireRun: () => {
      expired.push(Date.now());
      end({ turnId: 't-1', outcome: 'turn-timeout' });
    },
    cancel: () => end({ turnId: 't-1', outcome: 'cancelled' }),
    closeSession: async () => undefined,
  } as unknown as AgentHost;
  const says = (text: string): void => {
    const update = { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text } };
    tap!.onUpdate({ xai: false, update } as unknown as Parameters<RunTap['onUpdate']>[0]);
  };
  return {
    runs: new PersonalRuns(host, () => []),
    sent,
    expired,
    says,
    get tap(): RunTap {
      return tap!;
    },
    end: (turn: Partial<TurnResult>): void => end({ turnId: 't-1', outcome: 'completed', ...turn }),
  };
}

it('the time of a run is the time that the computer is awake', async () => {
  vi.useFakeTimers({ now: 0 });
  const { runs, expired, end } = played();
  const running = runs.run(input({ maxMs: 300_000 }));
  await vi.advanceTimersByTimeAsync(60_000);
  // The lid is closed for an hour: at the wake the one timer at work is over, whatever was left of it.
  await vi.advanceTimersToNextTimerAsync();
  await vi.advanceTimersByTimeAsync(230_000);
  expect(expired).toEqual([]);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(expired).toEqual([300_000]);
  end({});
  expect(await running).toMatchObject({ cut: 'time' });
});

it('at the end of its time a run is asked once for what it has, and gets a little time for it', async () => {
  vi.useFakeTimers({ now: 0 });
  const late = async (last: (agent: ReturnType<typeof played>) => void | Promise<void>, more = {}) => {
    const agent = played();
    const running = agent.runs.run(input({ maxMs: 60_000, ...more }));
    await vi.advanceTimersByTimeAsync(0);
    agent.says('Let me read one more');
    await vi.advanceTimersByTimeAsync(60_000);
    expect(agent.expired).toHaveLength(1);
    await last(agent);
    return { ...(await running), sent: agent.sent };
  };
  const value = { result: 'tell', message: 'Two papers.' };
  expect(await late((agent) => agent.end({ value }))).toMatchObject({ value, cut: null, sent: ['Job', 'Once more.'] });
  // Its last words are no half of a thought: no limit cut that turn.
  const words = await late((agent) => {
    agent.says('Two papers.');
    agent.end({});
  });
  expect(words).toMatchObject({ outcome: 'completed', value: null, text: 'Two papers.', cut: null });
  const nothing = await late((agent) => agent.end({}));
  expect(nothing).toMatchObject({ value: null, text: 'Let me read one more', cut: 'time' });
  const silent = await late(async () => void (await vi.advanceTimersByTimeAsync(RUN_LAST_MS)));
  expect(silent).toMatchObject({ outcome: 'turn-timeout', cut: 'time', sent: ['Job', 'Once more.'] });
  // The user stopped it: nobody waits for its words.
  const stop = new AbortController();
  const stopped = await late(() => stop.abort(), { signal: stop.signal });
  expect(stopped).toMatchObject({ outcome: 'cancelled', value: null });
});

it('tells when the model gets the message, when it writes, and which pages it read', async () => {
  const agent = played();
  const told: string[] = [];
  const running = agent.runs.run(
    input({
      onSession: () => told.push('session'),
      onPrompt: () => told.push('prompt'),
      onText: () => told.push('text'),
      onStep: (tool) => told.push(tool),
    }),
  );
  await vi.waitFor(() => expect(agent.sent).toHaveLength(1));
  const found = { title: 'Found', url: 'https://found.example/' };
  const read = { title: 'Read', url: 'https://read.example/' };
  agent.says('Let me ');
  agent.says('look.');
  agent.tap.onStep('web_fetch');
  agent.tap.onWebResult({ kind: 'search', results: [found, read] } as unknown as WebResult);
  agent.tap.onWebResult({ kind: 'page', ...read } as unknown as WebResult);
  agent.says('It is out.');
  agent.end({ value: {} });
  expect(await running).toMatchObject({ pages: [found, read], opened: [read] });
  expect(told).toEqual(['session', 'prompt', 'text', 'web_fetch', 'text']);
});
