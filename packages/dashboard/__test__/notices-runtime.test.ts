/**
 * The notices of the whole runtime: one sink gets what the Chat service, the Images page and the downloads tell, a
 * paired device's screen is a peer's, and a device that takes push keeps a request open. The runtime takes no cache
 * folder and keeps the `fetch` it starts with, so Hugging Face is a stub and `fetch` knows this machine alone: a real
 * download would go to the person's own cache.
 */

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { catalogBuildSlug, MODEL_CATALOG } from '@mlx-node/agent/catalog';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { chatPaths } from '../src/chat/paths.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { ConversationEvent, Interaction } from '../src/chat/types.js';
import type { Notice, NoticeEvent } from '../src/notices/types.js';
import { defaultUnavailableRemoteState } from '../src/remote/feed.js';
import { createRemoteScopedRuntime } from '../src/remote/scope.js';
import type { HostSharingMode } from '../src/remote/types.js';
import { createDashboardRuntime, type ApiCall, type DashboardRuntime } from '../src/runtime.js';
import { endpointModel, FAKE_AGENT, INFERENCE_TOKEN, readScenario, until, type Json } from './helpers/chat-fake.js';
import { startFakeEngine, type FakeEngine } from './helpers/fake-engine.js';

vi.mock('@huggingface/hub', () => {
  const refuse = (): never => {
    throw new Error('no network in tests');
  };
  return { downloadFileToCacheDir: refuse, getRepoFolderName: refuse, listFiles: refuse, modelInfo: refuse };
});

const ASK = { permission: { toolName: 'run_terminal_command', kind: 'execute', rawInput: { command: 'ls' } } };
const END = [{ text: 'Done.' }, { end: { stopReason: 'end_turn' } }];

let base: string;
let events: NoticeEvent[];
let runtime: DashboardRuntime;
let engine: FakeEngine;

beforeEach(async () => {
  engine = await startFakeEngine();
  const real = globalThis.fetch;
  vi.stubGlobal('fetch', (input: string | URL | Request, init?: RequestInit) => {
    const url = input instanceof Request ? input.url : String(input);
    return url.startsWith(engine.url) ? real(input, init) : Promise.reject(new Error('no network in tests'));
  });
  base = mkdtempSync(join(tmpdir(), 'dash-notices-'));
  events = [];
  const home = join(base, 'home');
  mkdirSync(join(home, 'code', 'app'), { recursive: true });
  const scenario = join(base, 'scenario.json');
  writeFileSync(
    scenario,
    JSON.stringify({ ...readScenario('work-workflow-run'), prompts: [{ match: '', steps: [ASK, ...END] }] }),
  );
  runtime = createDashboardRuntime({
    dbPath: ':memory:',
    tracesDir: join(base, 'traces'),
    modelsDir: join(base, 'models'),
    runtimeDir: join(base, 'runtime'),
    imagesDir: join(base, 'images'),
    supervisorPath: join(base, 'supervisor.json'),
    agentHome: join(base, 'agent-home'),
    noticeControl: (event) => events.push(event),
    chat: {
      root: chatPaths(join(base, 'chat')).root,
      homeDir: home,
      tempRoots: [],
      baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: home },
      agentCommand: { command: process.execPath, args: [FAKE_AGENT, scenario] },
      secrets: new MemorySecretStore(),
      readEndpoint: async () => ({
        version: 1,
        pid: process.pid,
        url: engine.url,
        token: INFERENCE_TOKEN,
        models: [endpointModel('qwen3.5-4b', '/models/qwen3.5-4b')],
      }),
      timings: { stopEofMs: 300, stopTermMs: 300, mcpReadyMs: 50 },
      pageGoneMs: 40,
      flushMs: 5,
      stateCoalesceMs: 5,
    },
  });
});

afterEach(async () => {
  await runtime.close();
  await engine.close();
  vi.unstubAllGlobals();
  rmSync(base, { recursive: true, force: true });
});

const shown = (): Notice[] => events.flatMap((event) => (event.op === 'show' ? [event.notice] : []));

async function ok(call: ApiCall): Promise<Json> {
  const response = await runtime.call(call);
  if (!response.ok) throw new Error(`${call.method} ${call.path}: ${response.code} ${response.message}`);
  return response.body as Json;
}

async function asks(): Promise<{ id: string; seen: ConversationEvent[] }> {
  // Attaching is asynchronous: with no window, the request can be denied before `seen` hears of it.
  const leave = runtime.watchChat({ scope: 'host' }, () => {});
  const body = { mode: 'work', text: 'List the files', cwd: join(base, 'home', 'code', 'app') };
  const made = await ok({ method: 'POST', path: '/api/chat/conversations', body });
  const id = (made.conversation as Json).id as string;
  const seen: ConversationEvent[] = [];
  runtime.watchChat({ scope: 'conversation', conversationId: id }, (event) => seen.push(event as ConversationEvent));
  await until(() => cards(seen).length > 0, 10_000);
  leave();
  return { id, seen };
}

const cards = (seen: readonly ConversationEvent[]): Interaction[] =>
  seen.flatMap((e) => (e.type === 'interaction' ? [e.interaction] : e.type === 'sync' ? e.interactions : []));

function device(push: boolean, mode: HostSharingMode): unknown {
  const state = defaultUnavailableRemoteState();
  const row = {
    id: 'd1',
    name: 'iPhone',
    scope: 'control',
    createdAt: 1,
    lastSeenAt: null,
    peerHostId: null,
    connected: false,
    ...(push ? { push } : {}),
  };
  return { ...state, host: { ...state.host, mode, devices: [row] } };
}

describe('the runtime', () => {
  it('hands on what Chat tells, and knows whose screen shows a conversation', async () => {
    runtime.setRemoteState(device(true, 'control'));
    const { id } = await asks();
    expect(shown()).toMatchObject([{ subject: id, kind: 'permission', title: 'List the files' }]);
    const off = createRemoteScopedRuntime(runtime).watchChat!({ scope: 'conversation', conversationId: id }, () => {});
    const viewers = (): unknown[] => events.flatMap((event) => (event.op === 'viewers' ? [event.viewers] : []));
    await until(() => viewers().length === 2, 5_000);
    off();
    expect(viewers()).toEqual([
      { local: [id], peer: [] },
      { local: [id], peer: [id] },
      { local: [id], peer: [] },
    ]);
  }, 20_000);

  it('keeps a request open for a paired device that takes push, until the sharing is off', async () => {
    runtime.setRemoteState(device(true, 'control'));
    const { seen } = await asks();
    await new Promise((resolve) => setTimeout(resolve, 150));
    expect(seen.some((e) => e.type === 'interaction-closed')).toBe(false);
    runtime.setRemoteState(device(true, 'off'));
    await until(() => seen.some((e) => e.type === 'interaction-closed'), 5_000);
  }, 20_000);

  it('does not wait for a device that takes none', async () => {
    runtime.setRemoteState(device(false, 'control'));
    const { seen } = await asks();
    await until(() => seen.some((e) => e.type === 'interaction-closed'), 5_000);
  }, 20_000);

  it('hands on the end of a download, and nothing once it closes', async () => {
    const build = catalogBuildSlug(MODEL_CATALOG[0]!.builds[0]!);
    await ok({ method: 'POST', path: '/api/downloads', body: { slug: build } });
    await until(() => shown().length > 0, 5_000);
    expect(shown()).toMatchObject([{ kind: 'download', title: MODEL_CATALOG[0]!.label, mode: null }]);
    const told = events.length;
    await asks();
    await runtime.close();
    // The request it ends on the way out is not taken back: MAIN drops the list of a child that is gone.
    expect(events.slice(told).filter((event) => event.op === 'withdraw')).toEqual([]);
  }, 20_000);
});
