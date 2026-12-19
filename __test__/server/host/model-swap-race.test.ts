import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

import type { ResponseStore } from '@mlx-node/core';
import type { LoadableModel } from '@mlx-node/lm';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import { createHandler } from '../../../packages/server/src/handler.js';
import type { DiscoveredModel } from '../../../packages/server/src/host/discover.js';
import { makeSwapController } from '../../../packages/server/src/host/swap.js';
import { ModelWorkCoordinator } from '../../../packages/server/src/model-work-coordinator.js';
import { ModelRegistry } from '../../../packages/server/src/registry.js';

/**
 * Two or more models on a host that keeps one loaded: the real handler, registry, coordinator and swap controller over
 * fake models whose loads and turns end when a test says so.
 */

const KEEP_MS = 2_000;

interface Gate {
  promise: Promise<void>;
  open: () => void;
}
function gate(): Gate {
  let open!: () => void;
  const promise = new Promise<void>((resolve) => {
    open = resolve;
  });
  return { promise, open };
}

/** Polls without a timer, so it works under fake timers too. */
async function until(done: () => boolean, what: string): Promise<void> {
  const deadline = performance.now() + 5_000;
  while (!done()) {
    if (performance.now() > deadline) throw new Error(`timed out waiting for ${what}`);
    await new Promise<void>((resolve) => setImmediate(resolve));
  }
}
async function settle(): Promise<void> {
  for (let i = 0; i < 50; i += 1) await new Promise<void>((resolve) => setImmediate(resolve));
}

let servers: Server[] = [];
afterEach(async () => {
  vi.useRealTimers();
  const open = servers;
  servers = [];
  for (const server of open) {
    server.closeAllConnections();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

function entry(name: string): DiscoveredModel {
  return {
    name,
    path: `/fake/${name}`,
    modelType: name.startsWith('decide') ? 'clef' : 'qwen3_5',
    preset: { sampling: {}, maxOutputTokens: 1024 },
    contextWindow: 4096,
    supportsImages: false,
    base: name,
    variant: 'Q8',
    format: 'gguf',
  } as unknown as DiscoveredModel;
}

interface Options {
  /** Turns that run at once on one model; 1 is the exclusive lane. */
  lanes?: number;
  maxQueueDepth?: number;
  loadsAlone?: boolean;
  store?: ResponseStore;
}

async function start({ lanes = 4, maxQueueDepth, loadsAlone = false, store }: Options = {}) {
  const registry = new ModelRegistry({ maxQueueDepth });
  const coordinator = new ModelWorkCoordinator(registry.queueDepthLimit);
  const events: string[] = [];
  /** Models in memory at the start of each load. */
  const liveAtLoad: string[][] = [];
  const live = new Set<string>();
  const loadGates = new Map<string, Gate>();
  const turnGates = new Map<string, Gate>();
  const broken = new Set<string>();

  const load = async (path: string): Promise<LoadableModel> => {
    const name = path.slice(path.lastIndexOf('/') + 1);
    events.push(`load ${name}`);
    liveAtLoad.push([...live]);
    await loadGates.get(name)?.promise;
    if (broken.has(name)) throw new Error(`no weights for ${name}`);
    live.add(name);
    const turn = async (messages: Array<{ content?: unknown }>) => {
      const text = messages.map((message) => (typeof message.content === 'string' ? message.content : '')).join(' ');
      events.push(`${name}: ${text}`);
      await turnGates.get(text)?.promise;
      return {
        text: 'ok',
        toolCalls: [],
        thinkingEnabled: false,
        numTokens: 1,
        promptTokens: 1,
        reasoningTokens: 0,
        finishReason: 'stop',
        rawText: 'ok',
        cachedTokens: 0,
      };
    };
    const dispose = async (): Promise<void> => {
      live.delete(name);
    };
    if (name.startsWith('decide')) {
      return {
        kind: 'decision',
        decideRaw: async () => {
          events.push(`${name}: decision`);
          return { answers: {}, usage: { input_tokens: 1, output_tokens: 0 } };
        },
        dispose,
      } as unknown as LoadableModel;
    }
    return {
      hasBlockPagedCache: () => lanes > 1,
      maxConcurrentSequences: () => lanes,
      chatSessionStart: turn,
      chatSessionContinue: turn,
      chatSessionContinueTool: turn,
      applyChatTemplate: async () => {
        events.push(`${name}: count`);
        return new Uint32Array(3);
      },
      resetCaches: async () => undefined,
      dispose,
    } as unknown as LoadableModel;
  };

  const controller = makeSwapController(
    ['a', 'b', 'c', 'decide'].map(entry),
    registry,
    load,
    'a',
    undefined,
    () => loadsAlone,
  );
  const handler = createHandler(registry, {
    store: store ?? null,
    resolveModel: controller.resolveModel,
    bindLoadedModel: controller.bindLoadedAlias,
    modelWorkCoordinator: coordinator,
    unloadModels: async () => {
      const name = controller.residentName();
      await controller.releaseAll();
      events.push('unload');
      return name === null ? [] : [name];
    },
  });
  const server = createServer((req, res) => void handler(req, res));
  servers.push(server);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

  const post = async (path: string, body: unknown, signal?: AbortSignal): Promise<number> => {
    const response = await fetch(`${base}${path}`, { method: 'POST', body: JSON.stringify(body), signal });
    await response.text();
    return response.status;
  };
  const request = {
    messages: (model: string, text: string, signal?: AbortSignal) =>
      post('/v1/messages', { model, max_tokens: 8, messages: [{ role: 'user', content: text }] }, signal),
    responses: (model: string, text: string, signal?: AbortSignal) =>
      post('/v1/responses', { model, input: text }, signal),
    count: (model: string, _text = '', signal?: AbortSignal) =>
      post('/v1/messages/count_tokens', { model, messages: [{ role: 'user', content: '.' }] }, signal),
    decide: (model: string, signal?: AbortSignal) =>
      post('/v1/systemone', { model, state: 'x', questions: { flag: { type: 'noul' } } }, signal),
  };
  const gated = (gates: Map<string, Gate>, key: string): Gate => {
    const held = gate();
    gates.set(key, held);
    return held;
  };
  return {
    registry,
    coordinator,
    events,
    liveAtLoad,
    live,
    broken,
    request,
    unload: () => post('/v1/models/unload', {}),
    holdTurn: (text: string) => gated(turnGates, text),
    holdLoad: (name: string) => gated(loadGates, name),
    openLoad: (name: string) => loadGates.delete(name),
    seen: (event: string) => until(() => events.includes(event), event),
    /** Requests that run on a model or wait for one, however the server accounts for them. */
    inside: (count: number) =>
      until(() => coordinator.waitingWriters + registry.dispatchLeaseCount === count, `${count} requests inside`),
    loads: () => events.filter((event) => event.startsWith('load ')).map((event) => event.slice(5)),
    idle: () => {
      expect(coordinator.readerCount).toBe(0);
      expect(coordinator.waitingWriters).toBe(0);
      expect(coordinator.writerActive).toBe(false);
      expect(coordinator.requestLoadAdmissionCount).toBe(0);
      expect(registry.preDispatchAdmitCount).toBe(0);
      expect(registry.dispatchLeaseCount).toBe(0);
    },
  };
}

const fakeKeepTimer = (): void => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
};

describe('two conversations on two models', () => {
  it('each load serves its own request, and no load starts with another model in memory', async () => {
    fakeKeepTimer();
    const host = await start();
    const first = host.holdTurn('a1');
    const a1 = host.request.messages('a', 'a1');
    await host.seen('a: a1');

    const loadB = host.holdLoad('b');
    const selectB = host.request.count('b');
    await host.inside(2);
    const a2 = host.request.messages('a', 'a2');
    await host.inside(3);
    first.open();
    expect(await a1).toBe(200);
    await host.seen('load b');
    loadB.open();
    expect(await selectB).toBe(200);
    expect(await host.request.messages('b', 'b1')).toBe(200);
    vi.advanceTimersByTime(KEEP_MS);
    expect(await a2).toBe(200);

    expect(host.events).toEqual(['load a', 'a: a1', 'load b', 'b: count', 'b: b1', 'load a', 'a: a2']);
    expect(host.liveAtLoad).toEqual([[], [], []]);
    host.idle();
  });

  it('a title request under an alias runs beside the prompt, and the old model still leaves before the next load', async () => {
    fakeKeepTimer();
    const host = await start({ loadsAlone: true });
    expect(await host.request.messages('mlx-local', 'title a')).toBe(200);
    const first = host.holdTurn('a1');
    const a1 = host.request.messages('a', 'a1');
    await host.seen('a: a1');
    const selectB = host.request.count('b');
    await host.inside(2);
    const a2 = host.request.messages('a', 'a2');
    await host.inside(3);
    first.open();
    expect(await selectB).toBe(200);

    const prompt = host.holdTurn('b1');
    const b1 = host.request.messages('b', 'b1');
    await host.seen('b: b1');
    expect(await host.request.messages('mlx-local', 'title b')).toBe(200);
    prompt.open();
    vi.advanceTimersByTime(KEEP_MS);
    expect(await Promise.all([a1, b1, a2])).toEqual([200, 200, 200]);

    expect(host.events).toContain('b: title b');
    expect(host.loads()).toEqual(['a', 'b', 'a']);
    expect(host.liveAtLoad).toEqual([[], [], []]);
    host.idle();
  });

  it.each(['messages', 'responses', 'count'] as const)(
    'a /%s request on the loaded model behind a queued load of another model runs after the swap back',
    async (endpoint) => {
      fakeKeepTimer();
      const host = await start();
      const first = host.holdTurn('a1');
      const a1 = host.request.messages('a', 'a1');
      await host.seen('a: a1');
      const b1 = host.request.messages('b', 'b1');
      await host.inside(2);
      const a2 = host.request[endpoint]('a', 'a2');
      await host.inside(3);
      first.open();
      expect(await Promise.all([a1, b1, a2])).toEqual([200, 200, 200]);
      expect(host.events).toEqual([
        'load a',
        'a: a1',
        'load b',
        'b: b1',
        'load a',
        endpoint === 'count' ? 'a: count' : 'a: a2',
      ]);
      expect(host.liveAtLoad).toEqual([[], [], []]);
      host.idle();
    },
  );

  it('a System One request on the loaded model behind a queued load runs after the swap back', async () => {
    const host = await start();
    expect(await host.request.decide('decide')).toBe(200);
    const held = gate();
    const reader = host.coordinator.withInference(() => held.promise);
    const b1 = host.request.messages('b', 'b1');
    await host.inside(1);
    const decision = host.request.decide('decide');
    await host.inside(2);
    held.open();
    await reader;
    expect(await Promise.all([b1, decision])).toEqual([200, 200]);
    expect(host.events).toEqual([
      'load decide',
      'decide: decision',
      'load b',
      'b: b1',
      'load decide',
      'decide: decision',
    ]);
    expect(host.liveAtLoad).toEqual([[], [], []]);
    host.idle();
  });

  it.each(['messages', 'responses'] as const)(
    'a /%s turn in the lane of its model ends before a load of another model that arrived after it',
    async (endpoint) => {
      const host = await start({ lanes: 1 });
      const first = host.holdTurn('a1');
      const a1 = host.request[endpoint]('a', 'a1');
      await host.seen('a: a1');
      const a2 = host.request[endpoint]('a', 'a2');
      await host.inside(2);
      expect(host.registry.getSessionRegistry('a')!.queueDepth).toBe(1);
      const b1 = host.request[endpoint]('b', 'b1');
      await host.inside(3);
      first.open();
      expect(await Promise.all([a1, a2, b1])).toEqual([200, 200, 200]);
      expect(host.events).toEqual(['load a', 'a: a1', 'a: a2', 'load b', 'b: b1']);
      host.idle();
    },
  );

  it('one load serves two requests for a cold model with another model queued between them', async () => {
    const host = await start();
    const first = host.holdTurn('a1');
    const a1 = host.request.messages('a', 'a1');
    await host.seen('a: a1');
    const turns = [host.holdTurn('b1'), host.holdTurn('b2')];
    const b1 = host.request.messages('b', 'b1');
    await host.inside(2);
    const c1 = host.request.messages('c', 'c1');
    await host.inside(3);
    const b2 = host.request.messages('b', 'b2');
    await host.inside(4);
    first.open();
    await Promise.all([host.seen('b: b1'), host.seen('b: b2')]);
    expect(host.coordinator.readerCount).toBe(2);
    turns[0]!.open();
    expect(await b1).toBe(200);
    await settle();
    expect(host.loads()).toEqual(['a', 'b']);
    turns[1]!.open();
    expect(await Promise.all([a1, b2, c1])).toEqual([200, 200, 200]);
    expect(host.loads()).toEqual(['a', 'b', 'c']);
    host.idle();
  });
});

describe('a select, then its prompt, while another model waits', () => {
  /** `b` selected and in memory, with a turn of `a` waiting for its load. */
  async function selected() {
    fakeKeepTimer();
    const host = await start();
    const first = host.holdTurn('a1');
    const a1 = host.request.messages('a', 'a1');
    await host.seen('a: a1');
    const selectB = host.request.count('b');
    await host.inside(2);
    const a2 = host.request.messages('a', 'a2');
    await host.inside(3);
    first.open();
    expect(await Promise.all([a1, selectB])).toEqual([200, 200]);
    await host.inside(1);
    return { host, a2 };
  }

  it('one load serves both, and the other model loads once the prompt ends', async () => {
    const { host, a2 } = await selected();
    const prompt = host.holdTurn('b1');
    const b1 = host.request.messages('b', 'b1');
    await host.seen('b: b1');
    vi.advanceTimersByTime(KEEP_MS);
    await settle();
    expect(host.loads()).toEqual(['a', 'b']);
    prompt.open();
    expect(await Promise.all([b1, a2])).toEqual([200, 200]);
    expect(host.loads()).toEqual(['a', 'b', 'a']);
    host.idle();
  });

  it('with no prompt the other model loads after the keep', async () => {
    const { host, a2 } = await selected();
    vi.advanceTimersByTime(KEEP_MS - 1);
    await settle();
    expect(host.loads()).toEqual(['a', 'b']);
    vi.advanceTimersByTime(1);
    expect(await a2).toBe(200);
    expect(host.loads()).toEqual(['a', 'b', 'a']);
    host.idle();
  });

  it('later token counts do not extend the keep', async () => {
    const { host, a2 } = await selected();
    vi.advanceTimersByTime(KEEP_MS / 2);
    expect(await host.request.count('b')).toBe(200);
    vi.advanceTimersByTime(KEEP_MS / 2 - 1);
    expect(await host.request.count('b')).toBe(200);
    expect(host.loads()).toEqual(['a', 'b']);
    vi.advanceTimersByTime(1);
    expect(await a2).toBe(200);
    expect(host.loads()).toEqual(['a', 'b', 'a']);
    host.idle();
  });

  it('an unload does not wait for the keep', async () => {
    const { host, a2 } = await selected();
    expect(await host.unload()).toBe(200);
    expect(await a2).toBe(200);
    expect(host.events.slice(-3)).toEqual(['unload', 'load a', 'a: a2']);
    host.idle();
  });

  it('a select whose client is gone keeps nothing', async () => {
    fakeKeepTimer();
    const host = await start();
    const loadB = host.holdLoad('b');
    const client = new AbortController();
    const selectB = host.request.count('b', '', client.signal).catch(() => 'gone');
    await host.seen('load b');
    const a1 = host.request.messages('a', 'a1');
    await host.inside(1);
    client.abort();
    expect(await selectB).toBe('gone');
    await settle();
    loadB.open();
    expect(await a1).toBe(200);
    host.idle();
  });
});

describe('a waiting request that ends early', () => {
  it.each(['messages', 'responses', 'count'] as const)(
    'a /%s client that leaves the queue costs no load and blocks nobody',
    async (endpoint) => {
      const host = await start();
      const first = host.holdTurn('a1');
      const a1 = host.request.messages('a', 'a1');
      await host.seen('a: a1');
      const client = new AbortController();
      const b1 = host.request[endpoint]('b', 'b1', client.signal).catch(() => 'gone');
      await host.inside(2);
      const a2 = host.request.messages('a', 'a2');
      await host.inside(3);
      client.abort();
      expect(await b1).toBe('gone');
      // `a` is loaded and nobody waits before it any more: the second turn joins the running one.
      expect(await a2).toBe(200);
      first.open();
      expect(await a1).toBe(200);
      expect(host.loads()).toEqual(['a']);
      host.idle();
    },
  );

  it('a client that leaves during its own load hands the slot to the next request', async () => {
    const host = await start();
    const loadB = host.holdLoad('b');
    const client = new AbortController();
    const b1 = host.request.messages('b', 'b1', client.signal).catch(() => 'gone');
    await host.seen('load b');
    const a1 = host.request.messages('a', 'a1');
    await host.inside(1);
    client.abort();
    expect(await b1).toBe('gone');
    await settle();
    expect(host.loads()).toEqual(['b']);
    loadB.open();
    expect(await a1).toBe(200);
    expect(host.events).toEqual(['load b', 'load a', 'a: a1']);
    host.idle();
  });

  it('a failed load answers 500 and the next request loads its own model', async () => {
    const host = await start();
    host.broken.add('b');
    const loadB = host.holdLoad('b');
    const b1 = host.request.messages('b', 'b1');
    await host.seen('load b');
    const a1 = host.request.messages('a', 'a1');
    await host.inside(1);
    loadB.open();
    expect(await Promise.all([b1, a1])).toEqual([500, 200]);
    expect(host.loads()).toEqual(['b', 'a']);
    host.idle();
  });
});

describe('the queue limits across a swap', () => {
  it('answer 429 at the same count on the old model, between the models and on the new one', async () => {
    // One turn at a time and two waiters: three requests fit.
    const host = await start({ lanes: 1, maxQueueDepth: 2 });
    const first = host.holdTurn('a1');
    const a1 = host.request.messages('a', 'a1');
    await host.seen('a: a1');
    const loadB = host.holdLoad('b');
    const b1 = host.request.messages('b', 'b1');
    await host.inside(2);
    const second = host.holdTurn('a2');
    const a2 = host.request.messages('a', 'a2');
    await host.inside(3);
    const a3 = host.request.responses('a', 'a3');
    await host.inside(4);
    expect(await host.request.messages('a', 'over 1')).toBe(429);
    expect(await host.request.responses('a', 'over 1')).toBe(429);

    first.open();
    expect(await a1).toBe(200);
    await host.seen('load b');
    const a4 = host.request.messages('a', 'a4');
    await host.inside(3);
    expect(await host.request.messages('a', 'over 2')).toBe(429);
    expect(await host.request.responses('a', 'over 2')).toBe(429);

    loadB.open();
    await host.seen('a: a2');
    expect(await host.request.messages('a', 'over 3')).toBe(429);
    second.open();
    expect(await Promise.all([b1, a2, a3, a4])).toEqual([200, 200, 200, 200]);
    expect(host.events.some((event) => event.includes('over'))).toBe(false);
    expect(host.loads()).toEqual(['a', 'b', 'a']);
    host.idle();
  });
});

describe('a stored response', () => {
  it('holds back no load while its write is stuck', async () => {
    const write = gate();
    const host = await start({
      store: { store: () => write.promise, getChain: async () => [] } as unknown as ResponseStore,
    });
    const a1 = host.request.responses('a', 'a1');
    await host.seen('a: a1');
    expect(await host.request.messages('b', 'b1')).toBe(200);
    write.open();
    expect(await a1).toBe(200);
    expect(host.loads()).toEqual(['a', 'b']);
  });
});
