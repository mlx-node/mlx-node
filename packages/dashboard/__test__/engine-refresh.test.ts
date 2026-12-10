/**
 * After a model is installed, updated or deleted the app tells its own engine, and Chat shows the new list at once. The
 * queue on fake timers, then the runtime around it with a fake engine on 127.0.0.1.
 */

import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { InferenceEndpoint } from '../src/chat/agent/endpoint.js';
import { EngineRefresh } from '../src/chat/agent/engine-refresh.js';
import type { RefreshAnswer } from '../src/chat/agent/select-model.js';
import type { ChatHostEvent, ConversationEvent } from '../src/chat/types.js';
import type * as Download from '../src/download.js';
import { defaultUnavailableRemoteState } from '../src/remote/feed.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import { endpointModel } from './helpers/chat-fake.js';
import { gate, REFRESH_PATH, startFakeEngine, type FakeEngine } from './helpers/fake-engine.js';

const installed = vi.hoisted(() => ({ tell: undefined as (() => void) | undefined }));
vi.mock('../src/download.js', async (original) => {
  const real = await original<typeof Download>();
  return {
    ...real,
    DownloadManager: class extends real.DownloadManager {
      constructor(opts: ConstructorParameters<typeof real.DownloadManager>[0]) {
        super(opts);
        installed.tell = opts.onInstalled;
      }
    },
  };
});

const TOKEN = 'tok-REFRESH-0123456789';
const endpoint = (url: string, names: string[]): InferenceEndpoint => ({
  version: 1,
  pid: process.pid,
  url,
  token: TOKEN,
  models: names.map((name) => endpointModel(name, `/models/${name}`)),
});

describe('the refresh after a change of the models folder', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  function queue(answers: Array<RefreshAnswer | Promise<RefreshAnswer>>) {
    const state = { endpoint: endpoint('http://127.0.0.1:9', []) as InferenceEndpoint | null, remote: false };
    const calls: number[] = [];
    const refreshed = vi.fn();
    const refresh = new EngineRefresh({
      readEndpoint: async () => state.endpoint,
      remoteEngine: () => state.remote,
      refreshed,
      refresh: async () => {
        calls.push(Date.now());
        return (await answers.shift()) ?? { models: 1 };
      },
    });
    return { state, calls, refreshed, refresh };
  }

  it('asks the engine once, then tells Chat', async () => {
    const { calls, refreshed, refresh } = queue([]);
    refresh.changed();
    await vi.advanceTimersByTimeAsync(120_000);
    expect(calls).toHaveLength(1);
    expect(refreshed).toHaveBeenCalledTimes(1);
  });

  // Mutation: give up when there is no endpoint file → red (the engine that was starting never hears of the model).
  it('an engine that is starting, or that fails once, gets it when it is up', async () => {
    const { state, calls, refreshed, refresh } = queue(['failed']);
    state.endpoint = null;
    refresh.changed();
    await vi.advanceTimersByTimeAsync(10_000);
    expect(calls).toHaveLength(0);
    state.endpoint = endpoint('http://127.0.0.1:9', []);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(calls).toHaveLength(2);
    expect(refreshed).toHaveBeenCalledTimes(1);
  });

  it('with no engine it ends after a minute and holds no timer', async () => {
    const { state, calls, refresh } = queue([]);
    state.endpoint = null;
    refresh.changed();
    await vi.advanceTimersByTimeAsync(130_000);
    expect(vi.getTimerCount()).toBe(0);
    state.endpoint = endpoint('http://127.0.0.1:9', []);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(calls).toHaveLength(0);
    // The next change starts over.
    refresh.changed();
    await vi.advanceTimersByTimeAsync(0);
    expect(calls).toHaveLength(1);
  });

  // Mutation: drop a change that comes during a call → red (the scan that ran may have read the folder before it).
  it('a change during the call is asked again after it, and two changes share that call', async () => {
    const first = gate();
    const { calls, refreshed, refresh } = queue([first.promise.then(() => ({ models: 1 }))]);
    refresh.changed();
    await vi.advanceTimersByTimeAsync(0);
    refresh.changed();
    refresh.changed();
    await vi.advanceTimersByTimeAsync(0);
    expect(calls).toHaveLength(1);
    first.open();
    await vi.advanceTimersByTimeAsync(0);
    expect(calls).toHaveLength(2);
    expect(refreshed).toHaveBeenCalledTimes(2);
  });

  it('does nothing while another device answers, and stops on close', async () => {
    const { state, calls, refresh } = queue([]);
    state.remote = true;
    refresh.changed();
    await vi.advanceTimersByTimeAsync(120_000);
    expect(calls).toHaveLength(0);

    state.remote = false;
    state.endpoint = null;
    refresh.changed();
    await vi.advanceTimersByTimeAsync(100);
    refresh.close();
    await vi.advanceTimersByTimeAsync(0);
    expect(vi.getTimerCount()).toBe(0);
    refresh.changed();
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe('the runtime', () => {
  let base: string;
  let modelsDir: string;
  let engine: FakeEngine;
  let runtime: DashboardRuntime;
  let served: string[];
  const events: Array<ChatHostEvent | ConversationEvent> = [];

  beforeEach(async () => {
    base = mkdtempSync(join(tmpdir(), 'dash-refresh-'));
    modelsDir = join(base, 'models');
    for (const name of ['alpha', 'beta']) {
      mkdirSync(join(modelsDir, name), { recursive: true });
      writeFileSync(join(modelsDir, name, 'config.json'), JSON.stringify({ model_type: 'qwen3' }));
      writeFileSync(join(modelsDir, name, 'model.safetensors'), Buffer.alloc(64));
    }
    served = ['alpha', 'beta'];
    // As the real engine: its list is the folder's at the scan, and its endpoint file holds it before the answer.
    engine = await startFakeEngine((request) => {
      if (request.path !== REFRESH_PATH) return { status: 404 };
      served = ['alpha', 'beta', 'gamma'].filter((name) => existsSync(join(modelsDir, name)));
      return { json: { models: served.length } };
    });
    events.length = 0;
    runtime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      modelsDir,
      tracesDir: join(base, 'traces'),
      runtimeDir: join(base, 'runtime'),
      supervisorPath: join(base, 'supervisor.json'),
      agentHome: join(base, 'agent-home'),
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        homeDir: join(base, 'home'),
        readEndpoint: async () => endpoint(engine.url, served),
        modelSize: async () => 64,
        stateCoalesceMs: 1,
      },
    });
    runtime.watchChat({ scope: 'host' }, (event) => events.push(event));
    await vi.waitFor(() => expect(shown()).toEqual(['alpha', 'beta']));
  });

  afterEach(async () => {
    await runtime.close();
    await engine.close();
    rmSync(base, { recursive: true, force: true });
  });

  const shown = (): string[] | undefined => {
    const last = events.filter((e) => e.type === 'state').at(-1);
    return last?.type === 'state' && 'state' in last ? last.state.models.map((m) => m.id) : undefined;
  };
  const refreshes = () => engine.requests.filter((r) => r.path === REFRESH_PATH);

  it('a deleted model leaves the engine and the Chat page with no other event', async () => {
    const response = await runtime.call({ method: 'DELETE', path: '/api/models/beta' });
    expect(response.ok).toBe(true);
    await vi.waitFor(() => expect(shown()).toEqual(['alpha']));
    expect(refreshes()).toHaveLength(1);
    expect(refreshes()[0]!.headers['x-api-key']).toBe(TOKEN);
  });

  it('a delete that failed asks nothing', async () => {
    expect((await runtime.call({ method: 'DELETE', path: '/api/models/ghost' })).ok).toBe(false);
    expect((await runtime.call({ method: 'GET', path: '/api/models' })).ok).toBe(true);
    expect(refreshes()).toHaveLength(0);
  });

  it('a finished download reaches them too', async () => {
    mkdirSync(join(modelsDir, 'gamma'));
    installed.tell!();
    await vi.waitFor(() => expect(shown()).toEqual(['alpha', 'beta', 'gamma']));
    expect(refreshes()).toHaveLength(1);
  });

  it('a delete while another device answers does not call the endpoint file’s engine, which is that device', async () => {
    const local = defaultUnavailableRemoteState();
    const active = { ...local.active, mode: 'remote-engine', hostId: 'host-1', status: 'connected' } as const;
    expect(runtime.setRemoteState({ ...local, active })).toBe(true);
    expect((await runtime.call({ method: 'DELETE', path: '/api/models/beta' })).ok).toBe(true);
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(refreshes()).toHaveLength(0);
  });
});
