/**
 * The whole app with Personal: the runtime with its routes, its database worker, the agent processes and the local
 * socket of the tools. The engine, MAIN and the Keychain are played, and the clock of Personal stands still until the
 * test moves it.
 */

import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { expect, onTestFinished, vi } from 'vite-plus/test';

import type { RuntimeLiveFile } from '../../../server/src/runtime-trace.js';
import { chatPaths, type ChatPaths } from '../../src/chat/paths.js';
import { MemorySecretStore } from '../../src/chat/providers/secrets.js';
import type { ChatHostEvent, ConversationEvent } from '../../src/chat/types.js';
import type { NoticeEvent } from '../../src/notices/types.js';
import type { PersonalTests } from '../../src/personal/app.js';
import type { PersonalState } from '../../src/personal/types.js';
import {
  createDashboardRuntime,
  type ChatRuntimeOptions,
  type DashboardRuntime,
  type DashboardRuntimeOptions,
} from '../../src/runtime.js';
import { endpointModel, INFERENCE_TOKEN, type Json, until } from './chat-fake.js';
import { settle } from './personal-fakes.js';
import { FakeMain, FIRST_RUN } from './personal-service.js';
import { START } from './personal-store.js';

export interface PersonalApp {
  runtime: DashboardRuntime;
  paths: ChatPaths;
  readonly clock: { now: number };
  main: FakeMain | null;
  notices: NoticeEvent[];
  /** The states of Personal, as the host stream sent them. */
  states: PersonalState[];
  /** The models the engine serves. */
  models: string[];
  /** What Personal logged. A test that expects a line takes it out. */
  faults: string[];
  get(path: string): Promise<Json>;
  post(path: string, body?: Json): Promise<Json>;
  send(method: string, path: string, body?: Json): Promise<Json>;
  /** The reason, or the code, of a call that is refused. */
  refused(method: string, path: string, body?: Json): Promise<string>;
  state(): Promise<PersonalState>;
  /** The first run of Personal, with `more` in place of its answers. */
  start(more?: Json): Promise<void>;
  /** A message in the thread. */
  say(text: string, more?: Json): Promise<string>;
  /** Until the thread is quiet again. */
  idle(): Promise<void>;
  events(conversationId: string): { seen: ConversationEvent[]; off: () => void };
  after(ms: number): Promise<void>;
  /** The engine's own file says that a model is in memory with this many lanes. */
  hold(model: string, lanes: number): void;
  /** The app quits and starts again on the same folders. */
  restart(): Promise<void>;
}

/** The engine's heartbeat, dated ahead so it stays alive for a whole test. */
function liveFile(name: string, lanes: number): RuntimeLiveFile {
  const now = Date.now();
  return {
    v: 3,
    pid: process.pid,
    startedAt: now - 60_000,
    ts: now + 600_000,
    intervalMs: 1_000,
    host: 'desktop',
    version: '0.0.0',
    port: 1,
    formFactor: null,
    persistPagedCache: false,
    coldCapture: null,
    stateCache: { dir: null, limitBytes: null },
    health: 'ok',
    mem: { active: 1, peak: 1, cache: 1, wiredLimit: 1, rss: 1 },
    governor: null,
    work: { ms: { loading: 0, waiting: 0, prepare: 0, prefill: 0, decode: 0, running: 0 } },
    rates: { windowMs: 10_000, outputTps: null, prefillTps: null },
    loading: [],
    counters: { ok: 0, error: 0, cancelled: 0, outputTokens: 0, loads: 1, rejected: 0 },
    models: [
      {
        name,
        modelType: 'qwen3_5',
        ctxWindow: 262_144,
        paged: true,
        maxConcurrent: lanes,
        loadedAt: now - 50_000,
        loadMs: 1_000,
        inFlight: 0,
        queued: 0,
        queueLimit: 32,
        pool: null,
        stateNamespace: null,
        experts: null,
        images: false,
      },
    ],
    turns: [],
  };
}

/** Until an answer of the app is yes. */
export async function eventually(check: () => Promise<boolean>, ms = 20_000): Promise<void> {
  const end = Date.now() + ms;
  while (!(await check())) {
    if (Date.now() > end) throw new Error('condition not reached');
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
}

export interface PersonalAppOptions {
  agent: NonNullable<ChatRuntimeOptions['agentCommand']>;
  engineUrl: string;
  models?: string[];
  web?: PersonalTests['web'];
  /** No port to MAIN, as in the dev harness. */
  noMain?: boolean;
  /** Before the app starts. */
  prepare?: (paths: ChatPaths) => void;
  env?: Record<string, string>;
  chat?: Partial<ChatRuntimeOptions>;
  /** The engine of the views, as the real app has it. */
  genui?: DashboardRuntimeOptions['genui'];
}

export async function personalApp(options: PersonalAppOptions): Promise<PersonalApp> {
  const base = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-app-')));
  const home = join(base, 'home');
  const agentTmp = join(base, 'tmp');
  mkdirSync(home);
  mkdirSync(agentTmp);
  const clock = { now: START };
  const beats = new Set<() => void>();
  const errors = vi.spyOn(console, 'error').mockImplementation((line) => {
    if (String(line).includes('Personal')) app.faults.push(String(line));
  });
  const make = (): void => {
    beats.clear();
    app.main = options.noMain === true ? null : new FakeMain();
    app.runtime = createDashboardRuntime({
      dbPath: join(base, 'metrics.sqlite'),
      tracesDir: join(base, 'traces'),
      modelsDir: join(base, 'models'),
      runtimeDir: join(base, 'runtime'),
      imagesDir: join(base, 'images'),
      supervisorPath: join(base, 'supervisor.json'),
      agentHome: join(base, 'agent-home'),
      noticeControl: (event) => app.notices.push(event),
      genui: options.genui,
      ...(app.main === null ? {} : { personal: app.main }),
      chat: {
        root: app.paths.root,
        contextSizes: join(base, 'context-sizes'),
        homeDir: home,
        tempRoots: [],
        baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: home, TMPDIR: `${agentTmp}/`, ...options.env },
        agentCommand: options.agent,
        node: { command: process.execPath },
        secrets: new MemorySecretStore(),
        readEndpoint: async () => ({
          version: 1,
          pid: process.pid,
          url: options.engineUrl,
          token: INFERENCE_TOKEN,
          models: app.models.map((model) => endpointModel(model, `/models/${model}`)),
        }),
        timings: { stopEofMs: 300, stopTermMs: 300, mcpReadyMs: 2_000 },
        flushMs: 5,
        stateCoalesceMs: 5,
        ...options.chat,
        personal: {
          now: () => clock.now,
          every: (_ms, run) => {
            beats.add(run);
            return () => beats.delete(run);
          },
          computerZone: () => 'Europe/Berlin',
          // The memory of the computer that runs the tests holds no run back.
          hostPressure: async () => 'normal',
          web: options.web,
        },
      },
    });
    app.runtime.watchChat({ scope: 'host' }, (event) => {
      const told = event as ChatHostEvent;
      if (told.type === 'personal') app.states.push(told.state);
    });
  };
  const app: PersonalApp = {
    runtime: undefined as unknown as DashboardRuntime,
    paths: chatPaths(join(base, 'chat')),
    clock,
    main: null,
    notices: [],
    states: [],
    models: options.models ?? ['qwen3.5-4b'],
    faults: [],
    get: (path) => app.send('GET', path),
    post: (path, body = {}) => app.send('POST', path, body),
    async send(method, path, body) {
      const response = await app.runtime.call({ method, path: `/api/personal/${path}`, body });
      if (!response.ok) throw new Error(`${method} ${path}: ${response.code} ${response.message}`);
      return response.body as Json;
    },
    async refused(method, path, body) {
      const response = await app.runtime.call({ method, path, body });
      if (response.ok) throw new Error(`${method} ${path} was taken`);
      return response.reason ?? response.code;
    },
    state: async () => (await app.get('state')).state as PersonalState,
    async start(more = {}) {
      await app.post('start', { ...FIRST_RUN, ...more });
      await atWork();
    },
    async say(text, more = {}) {
      const sent = await app.post('prompt', { text, pasted: [], ...more });
      return sent.conversationId as string;
    },
    idle: () => eventually(async () => (await app.state()).now.turn === null, 60_000),
    events(conversationId) {
      const seen: ConversationEvent[] = [];
      const scope = { scope: 'conversation', conversationId } as const;
      const off = app.runtime.watchChat(scope, (event) => seen.push(event as ConversationEvent));
      return { seen, off };
    },
    async after(ms) {
      clock.now += ms;
      // A beat can add another one, which is not due yet.
      const due = [...beats];
      for (const beat of due) beat();
      await settle();
    },
    hold(model, lanes) {
      const runtimeDir = join(base, 'runtime');
      mkdirSync(runtimeDir, { recursive: true });
      const text = JSON.stringify(liveFile(model, lanes));
      writeFileSync(join(runtimeDir, `live-${process.pid}.json`), text);
    },
    async restart() {
      await app.runtime.close();
      make();
      await atWork();
    },
  };
  /** The work begins when the provider settings are read. The keeper has its beat before, from the opening of the store. */
  const atWork = async (): Promise<void> => {
    await until(() => beats.size > 1);
    await settle();
  };
  options.prepare?.(app.paths);
  make();
  onTestFinished(async () => {
    await app.runtime.close();
    rmSync(base, { recursive: true, force: true });
    errors.mockRestore();
    expect(app.faults).toEqual([]);
  });
  return app;
}
