/**
 * A model the engine began to serve after the running agent read its list (a download while the app runs), on the
 * scripted fake agent: a conversation can be set to it, and its next message, or a new conversation, starts a new agent
 * that lists it. Other work in the process is never stopped for it. The fake keeps its list in `models_cache.json` as
 * the real agent does, so a start that leaves that file there is told the old list again.
 */

import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { AgentHostError } from '../src/chat/agent/agent-host.js';
import type { InferenceEndpoint } from '../src/chat/agent/endpoint.js';
import { routeError } from '../src/chat/route-errors.js';
import {
  endpointModel,
  fakeHost,
  fakeService,
  until,
  type FakeHost,
  type FakeHostOptions,
  type FakeService,
  type Json,
} from './helpers/chat-fake.js';

const OLD = 'qwen3.5-4b';
const NEW = 'gemma-4-12b';
const OK = [{ text: 'ok' }, { end: { stopReason: 'end_turn' } }];

const gates: string[] = [];
afterEach(() => {
  for (const dir of gates.splice(0)) rmSync(dir, { recursive: true, force: true });
});

/** A file the fake agent waits for. */
function gate(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-new-model-'));
  gates.push(dir);
  return join(dir, 'open');
}

const codeOf = (promise: Promise<unknown>): Promise<unknown> =>
  promise.then(
    () => null,
    (error: unknown) => (error instanceof AgentHostError ? error.code : (routeError('chat', error).reason ?? error)),
  );

function starts(fake: { records(): Json[] }): number {
  return fake.records().filter((r) => r.kind === 'start').length;
}

function calls(fake: { sent(): Json[] }, method: string): Json[] {
  return fake
    .sent()
    .filter((m) => m.method === method)
    .map((m) => m.params as Json);
}

function cached(scenario: Json): void {
  scenario.initialize = { models: [{ modelId: OLD, totalContextTokens: 32768 }], modelsCache: true };
}

function listInAgent(root: string, models: string[]): void {
  const path = join(root, 'scenario.json');
  const scenario = JSON.parse(readFileSync(path, 'utf8')) as Json;
  scenario.initialize = {
    ...(scenario.initialize as Json),
    models: models.map((modelId) => ({ modelId, totalContextTokens: 32768 })),
  };
  writeFileSync(path, JSON.stringify(scenario));
}

/** The engine's list after a download: the endpoint file keeps its address and token, and the next agent reads it. */
function serve(fake: { root: string; endpoint: { current: InferenceEndpoint | null } }, models: string[]): void {
  fake.endpoint.current = {
    ...fake.endpoint.current!,
    models: models.map((name) => endpointModel(name, `/models/${name}`)),
  };
  listInAgent(fake.root, models);
}

async function withHost(
  mode: 'chat' | 'work',
  run: (fake: FakeHost) => Promise<void>,
  prompts: Json[] = [],
  options: FakeHostOptions = {},
): Promise<void> {
  const fake = await fakeHost(mode === 'chat' ? 'chat-basic' : 'work-workflow-run', {
    mode,
    mutate: (scenario) => {
      cached(scenario);
      scenario.prompts = [...prompts, { match: '', steps: OK }];
    },
    ...options,
  });
  try {
    await run(fake);
  } finally {
    await fake.close();
  }
}

const create = async (fake: FakeHost, modelId = OLD): Promise<string> =>
  (await fake.host.createSession({ modelId, ...(fake.host.mode === 'work' ? { cwd: fake.project } : {}) })).sessionId;

const send = (fake: FakeHost, id: string, text: string, modelId: string) =>
  fake.host.startTurn(id, text, { modelId, ...(fake.host.mode === 'work' ? { cwd: fake.project } : {}) });

describe('a model the engine began to serve after the agent started', () => {
  // Mutation: leave `models_cache.json` in the agent's home at a start → red (the new agent lists the old model only).
  it('a conversation set to it runs its next message on a new agent, and the pick alone restarts nothing', async () => {
    await withHost('chat', async (fake) => {
      const id = await create(fake);
      expect((await send(fake, id, 'hi', OLD).done).outcome).toBe('completed');
      expect(existsSync(join(fake.paths.chatAgent, 'models_cache.json'))).toBe(true);
      expect(await codeOf(fake.host.setModel(id, NEW))).toBe('model-unavailable');

      serve(fake, [OLD, NEW]);
      expect(await fake.host.offers(NEW)).toBe(true);
      await fake.host.setModel(id, NEW);
      expect(starts(fake)).toBe(1);

      expect((await send(fake, id, 'again', NEW).done).outcome).toBe('completed');
      expect(starts(fake)).toBe(2);
      expect(fake.host.models()!.map((m) => m.modelId)).toEqual([OLD, NEW]);
      expect(fake.host.sessionModel(id)).toBe(NEW);
      expect(calls(fake, 'session/load')).toHaveLength(1);

      // The new agent lists both: back and forth needs no other start.
      await fake.host.setModel(id, OLD);
      expect((await send(fake, id, 'back', OLD).done).outcome).toBe('completed');
      expect(starts(fake)).toBe(2);
    });
  });

  it('a new conversation with it starts a new agent, and the idle one before it reopens on that agent', async () => {
    await withHost('chat', async (fake) => {
      const before = await create(fake);
      expect((await send(fake, before, 'hi', OLD).done).outcome).toBe('completed');
      serve(fake, [OLD, NEW]);
      const id = await create(fake, NEW);
      expect(starts(fake)).toBe(2);
      expect(fake.host.sessionModel(id)).toBe(NEW);
      expect((await send(fake, before, 'more', OLD).done).outcome).toBe('completed');
      expect(starts(fake)).toBe(2);
    });
  });

  it('an agent that starts later, for any reason, reads the new list', async () => {
    await withHost('chat', async (fake) => {
      await create(fake);
      await fake.host.restart();
      serve(fake, [OLD, NEW]);
      await fake.host.start();
      expect(fake.host.models()!.map((m) => m.modelId)).toEqual([OLD, NEW]);
    });
  });

  // Mutation: stop the process without the `hasWork` check → red (the first answer ends `interrupted`).
  it('another answer holds the agent: the new model is refused until it ended, and the answer is whole', async () => {
    const open = gate();
    await withHost(
      'chat',
      async (fake) => {
        const a = await create(fake);
        const b = await create(fake);
        const slow = send(fake, a, 'slow', OLD);
        await until(() => calls(fake, 'session/prompt').length === 1);
        serve(fake, [OLD, NEW]);
        expect(await codeOf(create(fake, NEW))).toBe('agent-busy');
        await fake.host.setModel(b, NEW);
        expect(await send(fake, b, 'hi', NEW).done).toMatchObject({ unsent: true, failure: { code: 'agent-busy' } });
        // A conversation on a model the agent lists goes on beside it.
        expect((await send(fake, b, 'hi', OLD).done).outcome).toBe('completed');
        expect(starts(fake)).toBe(1);
        writeFileSync(open, '');
        expect((await slow.done).outcome).toBe('completed');
        expect((await send(fake, b, 'hi', NEW).done).outcome).toBe('completed');
        expect(starts(fake)).toBe(2);
      },
      [{ match: 'slow', steps: [{ holdOn: open }, ...OK] }],
    );
  });

  it.each([
    ['command', (endOn: string) => ({ background: { endOn, wake: false } })],
    ['monitor', (endOn: string) => ({ background: { monitor: true, endOn, wake: false } })],
    ['helper', (endOn: string) => ({ helper: { endOn, wake: false } })],
  ])('Work: a live %s of any conversation, its own too, is not stopped for it', async (_kind, step) => {
    const end = gate();
    await withHost(
      'work',
      async (fake) => {
        const id = await create(fake);
        expect((await send(fake, id, 'bg', OLD).done).outcome).toBe('completed');
        serve(fake, [OLD, NEW]);
        expect(await send(fake, id, 'hi', NEW).done).toMatchObject({ failure: { code: 'agent-busy' } });
        expect(await codeOf(create(fake, NEW))).toBe('agent-busy');
        expect(starts(fake)).toBe(1);
        expect(fake.host.isWorking(id)).toBe(true);
        writeFileSync(end, '');
        await until(() => !fake.host.isWorking(id), 5_000);
        expect((await send(fake, id, 'hi', NEW).done).outcome).toBe('completed');
        expect(starts(fake)).toBe(2);
      },
      [{ match: 'bg', steps: [step(end), ...OK] }],
    );
  });

  // Mutation: drop the `runWaits` check → red (only the process that paused the run can resume it).
  it('Work: a paused run of another conversation holds the agent and stays resumable', async () => {
    const paused = { runId: 'wf_1', ask: false, completeAfterMs: 0, status: 'user_paused', wake: false };
    await withHost(
      'work',
      async (fake) => {
        const id = await create(fake);
        expect((await send(fake, id, 'run', OLD).done).outcome).toBe('completed');
        await until(() => fake.host.runs(id)[0]?.status === 'user_paused');
        const other = await create(fake);
        serve(fake, [OLD, NEW]);
        expect(await send(fake, other, 'hi', NEW).done).toMatchObject({
          unsent: true,
          failure: { code: 'agent-busy' },
        });
        expect(fake.host.runs(id)[0]).toMatchObject({ status: 'user_paused', waiting: true });
        expect(starts(fake)).toBe(1);
      },
      [{ match: 'run', steps: [{ workflow: paused }, ...OK] }],
    );
  });

  // Mutation: drop the `wakeComes` check → red (the restart drops the turn that answers the ended command).
  it('Work: a command that ended and whose wake turn has not started yet holds the agent', async () => {
    const [end, wakeEnd] = [gate(), gate()];
    await withHost(
      'work',
      async (fake) => {
        const id = await create(fake);
        expect((await send(fake, id, 'bg', OLD).done).outcome).toBe('completed');
        serve(fake, [OLD, NEW]);
        writeFileSync(end, '');
        await until(() => fake.host.wakeDue(id), 5_000);
        expect(fake.host.isWorking(id)).toBe(false);
        expect(await codeOf(create(fake, NEW))).toBe('agent-busy');
        await until(() => fake.events.turns.some((t) => t.turn?.origin === 'wake'), 5_000);
        writeFileSync(wakeEnd, '');
        await until(() => !fake.host.isWorking(id), 5_000);
        await create(fake, NEW);
        expect(starts(fake)).toBe(2);
      },
      [{ match: 'bg', steps: [{ background: { endOn: end, wakeAfterMs: 400, wakeEndOn: wakeEnd } }, ...OK] }],
    );
  }, 20_000);

  // Mutation: let `stopProcess` mark the turn that restarts it as cancelled → red (its steer is left out of the ledger).
  it('Work: the message that restarted the agent runs as any other: text sent into its answer is remembered', async () => {
    const open = gate();
    await withHost(
      'work',
      async (fake) => {
        const id = await create(fake);
        serve(fake, [OLD, NEW]);
        const turn = send(fake, id, 'slow', NEW);
        await until(() => calls(fake, 'session/prompt').length === 1);
        expect(starts(fake)).toBe(2);
        const known = fake.host.ledger(id)!.size;
        expect(await fake.host.steer(id, 'Read https://new.example/page too')).toBe('sent');
        expect(fake.host.ledger(id)!.size).toBeGreaterThan(known);
        writeFileSync(open, '');
        expect((await turn.done).outcome).toBe('completed');
      },
      [{ match: 'slow', steps: [{ holdOn: open }, { readSteers: true }, ...OK] }],
    );
  });

  it('a model the agent does not list although the engine served it at its start is refused with no restart', async () => {
    await withHost('chat', async (fake) => {
      fake.endpoint.current = {
        ...fake.endpoint.current!,
        models: [endpointModel(OLD, '/models/old'), endpointModel(NEW, '/models/new')],
      };
      expect(await codeOf(create(fake, NEW))).toBe('model-unavailable');
      const id = await create(fake);
      expect(await fake.host.offers(NEW)).toBe(false);
      expect(await codeOf(fake.host.setModel(id, NEW))).toBe('model-unavailable');
      expect(starts(fake)).toBe(1);
    });
  });

  it('a new model the next agent does not list either costs one restart, not one for each message', async () => {
    await withHost('chat', async (fake) => {
      const id = await create(fake);
      serve(fake, [OLD, NEW]);
      listInAgent(fake.root, [OLD]);
      for (let n = 0; n < 3; n++) {
        expect(await send(fake, id, 'hi', NEW).done).toMatchObject({ failure: { code: 'model-unavailable' } });
      }
      expect(starts(fake)).toBe(2);
    });
  });

  it('a decision model is not a chat model, and one the engine dropped is not offered any more', async () => {
    await withHost('chat', async (fake) => {
      await create(fake);
      fake.endpoint.current = {
        ...fake.endpoint.current!,
        models: [{ ...endpointModel(NEW, '/models/new'), kind: 'decision' }],
      };
      expect(await fake.host.offers(NEW)).toBe(false);
      expect(await fake.host.offers(OLD)).toBe(false);
      expect(await codeOf(create(fake, NEW))).toBe('model-unavailable');
      expect(starts(fake)).toBe(1);
    });
  });

  it('an agent that lists nothing, on an engine with no chat model, is a missing model and not a broken engine', async () => {
    await withHost('chat', async (fake) => {
      serve(fake, []);
      expect(await codeOf(create(fake))).toBe('no-models');
      serve(fake, [NEW]);
      expect(fake.host.sessionModel(await create(fake, NEW))).toBe(NEW);
    });
  });
});

describe('the Chat service with a model that came while it runs', () => {
  async function withService(run: (fake: FakeService) => Promise<void>): Promise<void> {
    const fake = fakeService('chat-basic', {
      endpointModels: [endpointModel(OLD, `/models/${OLD}`)],
      mutate: (scenario) => {
        cached(scenario);
        scenario.prompts = [{ match: '', steps: OK }];
      },
    });
    try {
      await run(fake);
    } finally {
      await fake.close();
    }
  }

  // Mutation: take the running agent's list over the engine's for a cold conversation → red (`model-unavailable`).
  it('a conversation the running agent has not opened is set to it, and its next message runs on it', async () => {
    await withService(async (fake) => {
      const svc = fake.service;
      const idle = async (): Promise<void> => until(() => svc.busyConversations().length === 0, 5_000);
      const { conversation: cold } = await svc.create({ mode: 'chat', text: 'one' });
      await idle();
      await svc.agentAction({ action: 'restart', mode: 'chat' });
      const { conversation: hot } = await svc.create({ mode: 'chat', text: 'two' });
      await idle();
      expect(await codeOf(svc.patch(cold.id, { modelId: NEW }))).toBe('model-unavailable');

      serve(fake, [OLD, NEW]);
      expect((await svc.state()).models.map((m) => m.id)).toEqual([OLD, NEW]);
      expect((await svc.patch(cold.id, { modelId: NEW })).modelId).toBe(NEW);
      expect((await svc.patch(hot.id, { modelId: NEW })).modelId).toBe(NEW);
      expect(starts(fake)).toBe(2);
      for (const id of [cold.id, hot.id]) {
        await svc.prompt(id, 'go on');
        await idle();
      }
      expect(starts(fake)).toBe(3);
      const loads = calls(fake, 'session/load').slice(-2);
      expect(loads.map((l) => l.sessionId)).toEqual([cold.id, hot.id]);
      expect(calls(fake, 'session/prompt')).toHaveLength(4);
    });
  });
});
