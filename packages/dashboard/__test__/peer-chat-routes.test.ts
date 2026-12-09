/**
 * Every Chat route a paired peer can reach that starts agent work or gives it words, through the remote scope and the
 * real runtime on the scripted fake agent, a fake 1Password helper and a fake MAIN: the peer's call starts no
 * 1Password read (no `resolve-key`, no fill), and the same call from this Mac makes the read its path makes. Who sent a
 * call is the runtime's own fact (`ApiRequest.peer`), never the body's. A temp folder; no 1Password, no network.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { ROUTES } from '../src/api/routes.js';
import type { InferenceEndpoint } from '../src/chat/agent/endpoint.js';
import { pdfToolId } from '../src/chat/attachment-rule.js';
import { askLogins, type BrokerTarget } from '../src/chat/logins/broker-client.js';
import { chatPaths } from '../src/chat/paths.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { ConversationEvent } from '../src/chat/types.js';
import { BookStore, emptyBook } from '../src/onepassword/book.js';
import type { PeekRequest, PeekTarget } from '../src/onepassword/peek-types.js';
import type { OnePasswordHelperRequest } from '../src/onepassword/types.js';
import { createRemoteScopedRuntime } from '../src/remote/scope.js';
import type { RpcRuntime } from '../src/rpc/host.js';
import { createDashboardRuntime, type ApiCall, type DashboardRuntime } from '../src/runtime.js';
import { endpointModel, FAKE_AGENT, INFERENCE_TOKEN, readScenario, until, type Json } from './helpers/chat-fake.js';
import { startFakeEngine, type FakeEngine } from './helpers/fake-engine.js';

const LINKED = 'exa-linked-key-7f3a9c2e';
const LOGIN_ID = 'pb_00000201';
const ACCOUNT = { id: 'Personal', label: 'Personal', url: null, addedAt: 1 };
const MODEL = { ...endpointModel('qwen3.5-4b', '/models/qwen3.5-4b'), images: true };
const JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0, 0]).toString('base64');
const END = [{ text: 'Done.' }, { end: { stopReason: 'end_turn' } }];
const CHILD = 'helper-1';
/** A family that skips the PDF tool: in Auto or Bypass the host starts the read when the turn that sent it ends. */
const GEMMA = { ...MODEL, modelType: 'gemma4' };
const QUESTION = { questions: [{ question: 'Go on?', options: [{ label: 'Yes', description: '' }] }] };
const COMMAND = { toolName: 'run_terminal_command', kind: 'execute', rawInput: { command: 'ls' }, output: 'done' };

let base: string;
let engine: FakeEngine;
let runtime: DashboardRuntime | undefined;

beforeEach(async () => {
  base = mkdtempSync(join(tmpdir(), 'dash-peer-routes-'));
  engine = await startFakeEngine();
});

afterEach(async () => {
  await runtime?.close();
  runtime = undefined;
  await engine.close();
  rmSync(base, { recursive: true, force: true });
});

interface Host {
  local: DashboardRuntime;
  peer: RpcRuntime;
  project: string;
  gate: string;
  /** The `resolve-key` requests the helper got. */
  resolves(): number;
  /** The fills MAIN was asked for. */
  fills(): number;
  /** What the agent got, in order. */
  sent(): Json[];
  /** MAIN's code grant is for conversation `id`'s agent from now on. */
  grants(id: string): void;
}

/**
 * Exa linked in the Password book and selected; the GitHub login, agents on; MAIN shows a code form on github.com with
 * the grant of whatever session asks, so a fill from this Mac needs no card. `hold` waits for the gate file.
 */
async function start(
  mode: 'chat' | 'work',
  mutate: (scenario: Json) => void = () => {},
  model: InferenceEndpoint['models'][number] = MODEL,
): Promise<Host> {
  const paths = chatPaths(join(base, 'chat'));
  mkdirSync(paths.root, { recursive: true });
  writeFileSync(paths.providers, JSON.stringify({ version: 1, search: 'exa', firecrawl: false, checks: {} }));
  await new BookStore(paths.passwordBook).change(() => ({
    ...emptyBook(),
    keys: [
      {
        id: 'pb_00000101',
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'item-exa',
        sectionId: null,
        fieldId: 'credential',
        item: 'Exa',
        field: 'credential',
        vault: 'Personal',
        use: { kind: 'provider', provider: 'exa' },
        addedAt: 1,
      },
    ],
    logins: [
      {
        id: LOGIN_ID,
        account: 'Personal',
        vaultId: 'v1',
        itemId: 'github',
        title: 'GitHub',
        username: 'octo',
        vault: 'Personal',
        websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
        methods: { password: true, otp: true, passkey: false },
        addedAt: 1,
      },
    ],
    settings: { peek: true, agents: true },
  }));
  const home = join(base, 'home');
  const project = join(home, 'code', 'app');
  mkdirSync(project, { recursive: true });
  const gate = join(base, 'gate');
  const recordTo = join(base, 'record.jsonl');
  const scenario: Json = { ...readScenario(mode === 'chat' ? 'chat-basic' : 'work-workflow-run'), recordTo };
  // `mlx_web` and `mlx_logins` in Chat. The fake agent reports `mlx_logins` ready only beside `mlx_web`, which Work
  // does not have: Work waits `mcpReadyMs` for it.
  if (mode === 'chat') (scenario.session as Json).mcpServers = 2;
  scenario.prompts = [
    { match: 'hold', steps: [{ holdOn: gate }, ...END] },
    { match: '', steps: END },
  ];
  mutate(scenario);
  const scenarioPath = join(base, 'scenario.json');
  writeFileSync(scenarioPath, JSON.stringify(scenario));
  const requests: OnePasswordHelperRequest[] = [];
  const peeked: PeekRequest[] = [];
  let asking: string | null = null;
  const target = (): PeekTarget => ({
    guest: 7,
    title: 'GitHub',
    mainOrigin: 'https://github.com',
    focusedAt: 1,
    forms: [{ frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'code', top: true, getForm: false }],
    grant:
      asking === null
        ? null
        : {
            account: 'Personal',
            vaultId: 'v1',
            itemId: 'github',
            title: 'GitHub',
            site: 'github.com',
            until: Date.now() + 60_000,
            codeDone: false,
            owner: `agent:${asking}`,
          },
    httpLogin: false,
  });
  runtime = createDashboardRuntime({
    dbPath: ':memory:',
    tracesDir: join(base, 'traces'),
    modelsDir: join(base, 'models'),
    runtimeDir: join(base, 'runtime'),
    supervisorPath: join(base, 'supervisor.json'),
    agentHome: join(base, 'agent-home'),
    onePasswordControl: (request) => {
      requests.push(request);
      return Promise.resolve(
        request.op === 'resolve-key' ? { kind: 'key-secret', value: LINKED } : { kind: 'code', code: 'failed' },
      );
    },
    onePassword: {
      accounts: {
        list: () => Promise.resolve([ACCOUNT]),
        put: () => Promise.resolve(true),
        remove: () => Promise.resolve(true),
      },
    },
    peekControl: (request) => {
      if (request.op === 'capture') return Promise.resolve({ kind: 'ok' });
      peeked.push(request);
      if (request.op === 'targets') return Promise.resolve({ kind: 'targets', targets: [target()] });
      if (request.op === 'fill') return Promise.resolve({ kind: 'filled', filled: ['one-time code'] });
      return Promise.resolve({ kind: 'ok' });
    },
    chat: {
      root: paths.root,
      homeDir: home,
      tempRoots: [],
      ...(mode === 'work' ? { baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: home } } : {}),
      agentCommand: { command: process.execPath, args: [FAKE_AGENT, scenarioPath] },
      secrets: new MemorySecretStore(),
      readEndpoint: async () => ({
        version: 1,
        pid: process.pid,
        url: engine.url,
        token: INFERENCE_TOKEN,
        models: [model],
      }),
      timings: { stopEofMs: 300, stopTermMs: 300, ...(mode === 'work' ? { mcpReadyMs: 50 } : {}) },
      flushMs: 5,
      stateCoalesceMs: 5,
    },
  });
  const sent = (): Json[] => {
    let text = '';
    try {
      text = readFileSync(recordTo, 'utf8');
    } catch {
      return [];
    }
    return text
      .split('\n')
      .filter((line) => line !== '')
      .map((line) => JSON.parse(line) as Json)
      .filter((record) => record.kind === 'in')
      .map((record) => record.msg as Json);
  };
  return {
    local: runtime,
    peer: createRemoteScopedRuntime(runtime),
    project,
    gate,
    resolves: () => requests.filter((request) => request.op === 'resolve-key').length,
    fills: () => peeked.filter((request) => request.op === 'fill').length,
    sent,
    grants: (id) => {
      asking = id;
    },
  };
}

/** `fill_login` from the conversation's `mlx_logins`, as its newest start or load handed it the key. */
function fillLogin(h: Host, id: string): Promise<unknown> {
  h.grants(id);
  const starts = h
    .sent()
    .filter((m) => m.method === 'session/new' || m.method === 'session/load')
    .map((m) => (m.params as Json).mcpServers as Array<{ name: string; env: Array<{ name: string; value: string }> }>)
    .map((servers) => servers.find((server) => server.name === 'mlx_logins'))
    .filter((server) => server !== undefined);
  const env = starts.at(-1)!.env;
  const value = (name: string): string => env.find((e) => e.name === name)!.value;
  const target: BrokerTarget = { endpoint: value('MLX_LOGINS_ENDPOINT'), key: value('MLX_LOGINS_KEY') };
  return askLogins(target, { tool: 'fill_login', id: LOGIN_ID, reason: null });
}

function count(h: Host, method: string): number {
  return h.sent().filter((m) => m.method === method).length;
}

/** Waits until no turn of conversation `id` runs. */
async function idle(id: string): Promise<void> {
  const events: ConversationEvent[] = [];
  const off = runtime!.watchChat({ scope: 'conversation', conversationId: id }, (e) =>
    events.push(e as ConversationEvent),
  );
  try {
    await until(() => events.some((e) => (e.type === 'turn' || e.type === 'sync') && e.turn === null), 10_000);
  } finally {
    off();
  }
}

/** The events of conversation `id` until `check` holds on them. */
async function seen(id: string, check: (events: ConversationEvent[]) => boolean): Promise<ConversationEvent[]> {
  const events: ConversationEvent[] = [];
  const off = runtime!.watchChat({ scope: 'conversation', conversationId: id }, (e) =>
    events.push(e as ConversationEvent),
  );
  try {
    await until(() => check(events), 10_000);
    return events;
  } finally {
    off();
  }
}

async function ok(rpc: Pick<RpcRuntime, 'call'>, call: ApiCall): Promise<Json> {
  const response = await rpc.call(call);
  if (!response.ok) throw new Error(`${call.method} ${call.path}: ${response.code} ${response.message}`);
  return response.body as Json;
}

/** Makes a conversation through `rpc`, and waits until its first turn ended unless it holds or asks. */
async function made(h: Host, rpc: RpcRuntime, mode: 'chat' | 'work', text: string, extra: Json = {}): Promise<string> {
  const body = mode === 'chat' ? { mode, text, ...extra } : { mode, text, cwd: h.project, ...extra };
  const id = ((await ok(rpc, { method: 'POST', path: '/api/chat/conversations', body })).conversation as Json)
    .id as string;
  if (!text.startsWith('hold') && !text.startsWith('ask')) await idle(id);
  return id;
}

const at = (id: string, rest = ''): string => `/api/chat/conversations/${id}${rest}`;

/** The cards the events opened. */
function cards(events: ConversationEvent[]): string[] {
  return events.flatMap((e) =>
    e.type === 'interaction' ? [e.interaction.id] : e.type === 'sync' ? e.interactions.map((i) => i.id) : [],
  );
}

/**
 * A Chat conversation made through `maker` whose first turn ended while its first queued row (of `texts`) was open for
 * edit there: the rows wait for that edit, and `row` is that row. A page stays open on it until the runtime closes (the
 * last page leaving ends every edit).
 */
async function editedQueue(h: Host, maker: RpcRuntime, texts: string[]): Promise<{ id: string; row: string }> {
  const id = await made(h, maker, 'chat', 'hold first');
  runtime!.watchChat({ scope: 'conversation', conversationId: id }, () => {});
  const rows: string[] = [];
  for (const text of texts) {
    rows.push(
      (await ok(maker, { method: 'POST', path: at(id, '/prompt'), body: { text, whenBusy: 'queue' } }))
        .queued as string,
    );
  }
  await ok(maker, { method: 'PATCH', path: at(id, `/queue/${rows[0]!}`), body: { editing: true } });
  writeFileSync(h.gate, '');
  await idle(id);
  return { id, row: rows[0]! };
}

interface Row {
  /** The route, as `ROUTES` names it. */
  route: string;
  mode: 'chat' | 'work';
  mutate?: (scenario: Json) => void;
  /**
   * The read the call makes from this Mac. `resolve-key`: its own start or load reads the linked key, so the
   * conversation is made by the peer first (nothing read, nothing kept). `fill`: it gives the agent words or starts a
   * row's turn, so the conversation is made here and `fill_login` fills for it.
   */
  reads: 'resolve-key' | 'fill';
  /** The conversation the call goes to, and what the call needs; `maker` is who makes it. */
  setup?: (h: Host, maker: RpcRuntime) => Promise<{ id: string; [k: string]: unknown }>;
  call: (h: Host, ctx: { id: string; [k: string]: unknown }) => ApiCall;
  /** Resolves once the work the call started went to the agent and ended. */
  done: (h: Host, ctx: { id: string; [k: string]: unknown }, reply: Json) => Promise<void>;
  /**
   * `fill` rows: the work has ended when `fill_login` comes, so nothing live runs for it. This Mac's call passes the
   * peer check and stops at the live-owner one (`not_answered`, MAIN not asked); the peer's stops at the peer check.
   */
  ended?: true;
}

const ROWS: Row[] = [
  {
    route: 'POST /api/chat/conversations',
    mode: 'chat',
    reads: 'resolve-key',
    call: () => ({ method: 'POST', path: '/api/chat/conversations', body: { mode: 'chat', text: 'hi' } }),
    done: async (_h, _ctx, reply) => idle((reply.conversation as Json).id as string),
  },
  {
    route: 'POST /api/chat/conversations/:id/prompt',
    mode: 'chat',
    reads: 'resolve-key',
    setup: async (h, maker) => ({ id: await made(h, maker, 'chat', 'hi') }),
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/prompt'), body: { text: 'again' } }),
    done: async (h, { id }) => {
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/goal',
    mode: 'work',
    reads: 'resolve-key',
    setup: async (h, maker) => ({ id: await made(h, maker, 'work', 'hi') }),
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/goal'), body: { action: 'clear' } }),
    done: async (h, { id }) => {
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/pdf-read',
    mode: 'work',
    reads: 'resolve-key',
    setup: async (h, maker) => {
      const { stage } = await ok(h.local, {
        method: 'POST',
        path: '/api/chat/pdf-stage',
        body: { stage: null, page: 1, pages: 1, data: JPEG },
      });
      const pdf = { kind: 'pdf', name: 'report.pdf', stage, pages: 1 };
      return { id: await made(h, maker, 'work', 'read', { attachments: [pdf] }), pdf: pdfToolId(stage as string, 1) };
    },
    call: (_h, { id, pdf }) => ({ method: 'POST', path: at(id, '/pdf-read'), body: { pdf } }),
    done: async (h, { id }) => {
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/compact',
    mode: 'chat',
    mutate: (scenario) => {
      scenario.compactNow = { ms: 50 };
    },
    reads: 'resolve-key',
    setup: async (h, maker) => ({ id: await made(h, maker, 'chat', 'hi') }),
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/compact') }),
    done: async (_h, { id }) => {
      await seen(id, (events) => events.some((e) => e.type === 'compaction' && e.end !== undefined));
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/recap',
    mode: 'chat',
    mutate: (scenario) => {
      scenario.recap = { ms: 50, summary: 'Where things stand.' };
    },
    reads: 'resolve-key',
    setup: async (h, maker) => ({ id: await made(h, maker, 'chat', 'hi') }),
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/recap') }),
    done: async (_h, { id }) => {
      await seen(id, (events) => events.some((e) => e.type === 'recap' && e.end !== undefined));
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/rewind/plan',
    mode: 'work',
    reads: 'resolve-key',
    setup: async (h, maker) => {
      const id = await made(h, maker, 'work', 'one');
      const events = await seen(id, (all) => all.some((e) => e.type === 'sync'));
      const sync = events.find((e) => e.type === 'sync');
      return { id, ts: sync?.type === 'sync' ? sync.entries[0]!.ts : -1 };
    },
    call: (_h, { id, ts }) => ({ method: 'POST', path: at(id, '/rewind/plan'), body: { entry: 0, ts } }),
    done: async (h) => {
      await until(() => count(h, '_x.ai/rewind/execute') === 1, 10_000);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/rewind',
    mode: 'chat',
    reads: 'resolve-key',
    setup: async (h, maker) => {
      const id = await made(h, maker, 'chat', 'one');
      const events = await seen(id, (all) => all.some((e) => e.type === 'sync'));
      const sync = events.find((e) => e.type === 'sync');
      const ts = sync?.type === 'sync' ? sync.entries[0]!.ts : -1;
      // The plan in Chat asks the agent nothing; the peer shows it.
      const plan = await ok(h.peer, { method: 'POST', path: at(id, '/rewind/plan'), body: { entry: 0, ts } });
      return { id, token: plan.token };
    },
    call: (_h, { id, token }) => ({ method: 'POST', path: at(id, '/rewind'), body: { token, mode: 'conversation' } }),
    done: async (_h, { id }) => {
      await seen(id, (events) => events.some((e) => e.type === 'rewind'));
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/fork',
    mode: 'chat',
    reads: 'resolve-key',
    setup: async (h, maker) => ({ id: await made(h, maker, 'chat', 'hi') }),
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/fork'), body: {} }),
    done: async (h) => {
      await until(() => count(h, '_x.ai/session/fork') === 1, 10_000);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/schedules/:scheduleId/delete',
    mode: 'work',
    mutate: (scenario) => {
      (scenario.prompts as Json[]).unshift({
        match: 'Schedule',
        steps: [{ schedule: { taskId: 's1' } }, { text: 'Scheduled.' }, { end: { stopReason: 'end_turn' } }],
      });
    },
    reads: 'resolve-key',
    setup: async (h, maker) => ({ id: await made(h, maker, 'work', 'Schedule it') }),
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/schedules/s1/delete') }),
    done: async (h) => {
      await until(() => count(h, '_x.ai/scheduler/delete') === 1, 10_000);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/prompt',
    mode: 'chat',
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => {
      const id = await made(h, maker, 'chat', 'hold first');
      await until(() => count(h, 'session/prompt') === 1, 10_000);
      return { id };
    },
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/prompt'), body: { text: 'second', whenBusy: 'queue' } }),
    done: async (h, { id }) => {
      writeFileSync(h.gate, '');
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
    },
  },
  {
    route: 'PATCH /api/chat/conversations/:id/queue/:qid',
    mode: 'chat',
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => {
      const id = await made(h, maker, 'chat', 'hold first');
      const row = await ok(maker, {
        method: 'POST',
        path: at(id, '/prompt'),
        body: { text: 'later', whenBusy: 'queue' },
      });
      return { id, row: row.queued };
    },
    call: (_h, { id, row }) => ({ method: 'PATCH', path: at(id, `/queue/${row as string}`), body: { text: 'second' } }),
    done: async (h, { id }) => {
      writeFileSync(h.gate, '');
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
    },
  },
  {
    route: 'PATCH /api/chat/conversations/:id/queue/:qid',
    mode: 'chat',
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => editedQueue(h, maker, ['later']),
    call: (_h, { id, row }) => ({ method: 'PATCH', path: at(id, `/queue/${row as string}`), body: { editing: false } }),
    done: async (h, { id }) => {
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
    },
  },
  {
    route: 'DELETE /api/chat/conversations/:id/queue/:qid',
    mode: 'chat',
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => editedQueue(h, maker, ['later', 'second']),
    call: (_h, { id, row }) => ({ method: 'DELETE', path: at(id, `/queue/${row as string}`) }),
    done: async (h, { id }) => {
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/queue/release',
    mode: 'chat',
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => {
      const id = await made(h, maker, 'chat', 'hold first');
      await ok(maker, { method: 'POST', path: at(id, '/prompt'), body: { text: 'second', whenBusy: 'queue' } });
      await until(() => count(h, 'session/prompt') === 1, 10_000);
      // The Stop holds the list until Send next.
      await ok(maker, { method: 'POST', path: at(id, '/cancel') });
      await idle(id);
      return { id };
    },
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/queue/release') }),
    done: async (h, { id }) => {
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/queue/:qid/send',
    mode: 'work',
    reads: 'fill',
    setup: async (h, maker) => {
      const id = await made(h, maker, 'work', 'hold first');
      const row = await ok(maker, {
        method: 'POST',
        path: at(id, '/prompt'),
        body: { text: 'later', whenBusy: 'queue' },
      });
      await until(() => count(h, 'session/prompt') === 1, 10_000);
      return { id, row: row.queued };
    },
    call: (_h, { id, row }) => ({ method: 'POST', path: at(id, `/queue/${row as string}/send`), body: { how: 'now' } }),
    done: async (h) => {
      await until(() => count(h, '_x.ai/interject') === 1, 10_000);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/prompt',
    mode: 'work',
    reads: 'fill',
    setup: async (h, maker) => {
      const id = await made(h, maker, 'work', 'hold first');
      await until(() => count(h, 'session/prompt') === 1, 10_000);
      return { id };
    },
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/prompt'), body: { text: 'and this', whenBusy: 'now' } }),
    done: async (h) => {
      await until(() => count(h, '_x.ai/interject') === 1, 10_000);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/subagents/:childId/message',
    mode: 'work',
    mutate: (scenario) => {
      (scenario.prompts as Json[]).unshift({
        match: 'Start',
        steps: [{ helper: { child: CHILD, wake: false } }, { text: 'Started.' }, { end: { stopReason: 'end_turn' } }],
      });
    },
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => {
      const id = await made(h, maker, 'work', 'Start it');
      await seen(id, (events) =>
        events.some((e) => (e.type === 'sync' || e.type === 'activity') && e.live.agents.length > 0),
      );
      return { id };
    },
    call: (_h, { id }) => ({ method: 'POST', path: at(id, `/subagents/${CHILD}/message`), body: { text: 'Go on.' } }),
    done: async (h) => {
      await until(() => count(h, '_x.ai/subagent/message') === 1, 10_000);
    },
  },
  {
    route: 'POST /api/chat/conversations/:id/interactions/:iid',
    mode: 'work',
    mutate: (scenario) => {
      (scenario.prompts as Json[]).unshift({ match: 'ask', steps: [{ question: QUESTION }, ...END] });
    },
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => {
      const id = await made(h, maker, 'work', 'ask');
      const events = await seen(id, (all) => cards(all).length > 0);
      return { id, card: cards(events)[0] };
    },
    call: (_h, { id, card }) => ({
      method: 'POST',
      path: at(id, `/interactions/${card as string}`),
      body: { reply: 'skip' },
    }),
    done: async (_h, { id }) => idle(id),
  },
  {
    route: 'POST /api/chat/conversations/:id/permission-mode',
    mode: 'work',
    mutate: (scenario) => {
      (scenario.prompts as Json[]).unshift({ match: 'ask', steps: [{ permission: COMMAND }, ...END] });
    },
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => {
      const id = await made(h, maker, 'work', 'ask');
      await seen(id, (all) => cards(all).length > 0);
      return { id };
    },
    // The move to Bypass answers the open card with allow-once, and the turn goes on.
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/permission-mode'), body: { mode: 'bypass', up: true } }),
    done: async (_h, { id }) => idle(id),
  },
  {
    route: 'POST /api/chat/conversations/:id/permission-mode',
    mode: 'work',
    mutate: (scenario) => {
      const always = [{ optionId: 'always-allow', name: 'always allow', kind: 'allow_always' }];
      (scenario.prompts as Json[]).unshift({
        match: 'ask',
        steps: [{ permission: { ...COMMAND, options: always } }, ...END],
      });
    },
    reads: 'fill',
    ended: true,
    setup: async (h, maker) => {
      const id = await made(h, maker, 'work', 'ask');
      await seen(id, (all) => cards(all).length > 0);
      return { id };
    },
    // A card with no allow-once and no reject-once: the move to Bypass withdraws it.
    call: (_h, { id }) => ({ method: 'POST', path: at(id, '/permission-mode'), body: { mode: 'bypass', up: true } }),
    done: async (_h, { id }) => idle(id),
  },
];

/** The Chat routes that start no agent work and give it no words: a peer's call to one reads nothing. */
const NO_AGENT_WORK = new Set([
  'GET /api/chat/state',
  'GET /api/chat/conversations',
  'POST /api/chat/conversations/:id/cancel',
  'DELETE /api/chat/conversations/:id/queue',
  'GET /api/chat/conversations/:id/context',
  'POST /api/chat/conversations/:id/runs/:runId/stop',
  'POST /api/chat/conversations/:id/tasks/:taskId/stop',
  'POST /api/chat/conversations/:id/subagents/:childId/stop',
  'POST /api/chat/conversations/:id/subagents/:childId/watch',
  'DELETE /api/chat/conversations/:id/subagents/:childId/watch',
  'GET /api/chat/conversations/:id/never',
  'DELETE /api/chat/conversations/:id/never/:ruleId',
  'POST /api/chat/drafts/:draft/permission-mode',
  'DELETE /api/chat/drafts/:draft/permission-mode',
  'POST /api/chat/pdf-stage',
  'DELETE /api/chat/pdf-stage/:stage',
  'GET /api/chat/work/hooks',
  'GET /api/chat/work/git',
  'GET /api/chat/work/attach-folder',
  'POST /api/chat/work/git/switch',
  'GET /api/chat/work/settings',
  'PUT /api/chat/work/settings',
  'PATCH /api/chat/conversations/:id',
  'DELETE /api/chat/conversations/:id',
  'POST /api/chat/agent',
  'POST /api/chat/engine/unload',
]);

describe("a paired peer's Chat calls and the host's 1Password", () => {
  it('names every Chat route: one that starts agent work or gives it words is in the table', () => {
    const chat = ROUTES.filter((route) => route.segments[0] === 'api' && route.segments[1] === 'chat').map(
      (route) => `${route.method} /${route.segments.join('/')}`,
    );
    const table = new Set(ROWS.map((row) => row.route));
    expect(chat.filter((route) => !table.has(route) && !NO_AGENT_WORK.has(route))).toEqual([]);
    expect([...table, ...NO_AGENT_WORK].filter((route) => !chat.includes(route))).toEqual([]);
  });

  // Mutations: the scope calls `call` in place of `callPeer`; the runtime drops `peer` on the way to the handler; a
  // handler passes no mark (each row's own); `answer` takes the peer's answer as this Mac's; a row the peer let go or
  // gave words to follows the session as this Mac's → that row's peer case reads.
  it.each(ROWS.map((row, n) => [`${row.route} (${row.mode}, ${row.reads}) #${n}`, row] as const))(
    '%s: the peer reads nothing, this Mac makes its read',
    async (_name, row) => {
      for (const who of ['peer', 'local'] as const) {
        const h = await start(row.mode, row.mutate);
        const maker = row.reads === 'resolve-key' ? h.peer : h.local;
        const ctx = row.setup === undefined ? { id: '' } : await row.setup(h, maker);
        const before = { resolves: h.resolves(), fills: h.fills() };
        const reply = await ok(who === 'peer' ? h.peer : h.local, row.call(h, ctx));
        await row.done(h, ctx, reply);
        const id = ctx.id !== '' ? ctx.id : ((reply.conversation as Json).id as string);
        const fill = await fillLogin(h, id);
        const reads = { resolves: h.resolves() - before.resolves, fills: h.fills() - before.fills };
        if (who === 'peer') {
          expect([who, reads, fill]).toEqual([who, { resolves: 0, fills: 0 }, { ok: false, reason: 'unavailable' }]);
        } else if (row.reads === 'resolve-key') {
          expect([who, reads.resolves]).toEqual([who, 1]);
        } else if (row.ended === true) {
          expect([who, reads.fills, fill]).toEqual([who, 0, { ok: false, reason: 'not_answered' }]);
        } else {
          expect([who, reads.fills, fill]).toEqual([
            who,
            1,
            expect.objectContaining({ ok: true, filled: ['one-time code'] }),
          ]);
        }
        writeFileSync(h.gate, '');
        await runtime!.close();
        runtime = undefined;
        rmSync(base, { recursive: true, force: true });
        mkdirSync(base, { recursive: true });
      }
    },
    60_000,
  );

  // Mutation: the scope forwards a call with a body error → the bodyless Compact runs as this Mac's and reads the key.
  it("refuses a peer's call whose body could not be sent, before any handler: Compact reads nothing", async () => {
    const h = await start('chat', (scenario) => {
      scenario.compactNow = { ms: 50 };
    });
    const id = await made(h, h.peer, 'chat', 'hi');
    expect(
      await h.peer.call({ method: 'POST', path: at(id, '/compact'), bodyError: 'Request body is not valid JSON' }),
    ).toEqual({ ok: false, code: 'E_BAD_REQUEST', status: 400, message: 'Request body is not valid JSON' });
    expect([h.resolves(), count(h, '_x.ai/compact_conversation')]).toEqual([0, 0]);
  }, 30_000);

  // Mutation: `answer` asks `peerAnswers` after the answer method (or not at all) → the refused answer leaves the
  // session this Mac's and the fill goes on.
  it("a peer's answer to a Work card takes the session before the answer goes on, even one the card refuses", async () => {
    const h = await start('work', (scenario) => {
      (scenario.prompts as Json[]).unshift({ match: 'ask', steps: [{ question: QUESTION }, ...END] });
    });
    const id = await made(h, h.local, 'work', 'ask');
    const [card] = cards(await seen(id, (all) => cards(all).length > 0));
    expect(await fillLogin(h, id)).toMatchObject({ ok: true, filled: ['one-time code'] });
    const refused = await h.peer.call({
      method: 'POST',
      path: at(id, `/interactions/${card!}`),
      body: { decision: 'approved' },
    });
    expect(refused.ok).toBe(false);
    const fills = h.fills();
    expect(await fillLogin(h, id)).toEqual({ ok: false, reason: 'unavailable' });
    expect(h.fills()).toBe(fills);
  }, 30_000);

  // Mutation: a row with no mark starts as this Mac's (`'local'` in place of `'follow'` in `drainQueue`, or `follow`
  // read as never the peer's in `startTurn`) → the row gives the session back and the fill goes on.
  it("a row this Mac queued, sent after the peer gave the running answer words, stays the peer's", async () => {
    const h = await start('work');
    const id = await made(h, h.local, 'work', 'hold first');
    await ok(h.local, { method: 'POST', path: at(id, '/prompt'), body: { text: 'second', whenBusy: 'queue' } });
    await until(() => count(h, 'session/prompt') === 1, 10_000);
    await ok(h.peer, { method: 'POST', path: at(id, '/prompt'), body: { text: 'and this', whenBusy: 'now' } });
    await until(() => count(h, '_x.ai/interject') === 1, 10_000);
    writeFileSync(h.gate, '');
    await until(() => count(h, 'session/prompt') === 2, 10_000);
    await idle(id);
    expect([await fillLogin(h, id), h.fills()]).toEqual([{ ok: false, reason: 'unavailable' }, 0]);
  }, 30_000);

  // Mutation: the host's PDF read starts as this Mac's (`'local'` in place of `'follow'` in `hostStartPdf`) → it
  // gives the session back and the fill goes on.
  it("the host's PDF read after a turn the peer gave words to stays the peer's", async () => {
    const h = await start('work', undefined, GEMMA);
    await ok(h.local, {
      method: 'POST',
      path: '/api/chat/drafts/d1/permission-mode',
      body: { mode: 'bypass', up: true, cwd: h.project },
    });
    const { stage } = await ok(h.local, {
      method: 'POST',
      path: '/api/chat/pdf-stage',
      body: { stage: null, page: 1, pages: 1, data: JPEG },
    });
    const pdf = { kind: 'pdf', name: 'report.pdf', stage, pages: 1 };
    const id = await made(h, h.local, 'work', 'hold read', { attachments: [pdf], draft: 'd1', shownMode: 'bypass' });
    // The host reads whether the model called the PDF from the conversation a page shows.
    const off = runtime!.watchChat({ scope: 'conversation', conversationId: id }, () => {});
    try {
      await until(() => count(h, 'session/prompt') === 1, 10_000);
      await ok(h.peer, { method: 'POST', path: at(id, '/prompt'), body: { text: 'and this', whenBusy: 'now' } });
      await until(() => count(h, '_x.ai/interject') === 1, 10_000);
      writeFileSync(h.gate, '');
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
      expect([await fillLogin(h, id), h.fills()]).toEqual([{ ok: false, reason: 'unavailable' }, 0]);
    } finally {
      off();
    }
  }, 30_000);

  // Mutation: only a peer's move to Bypass with open cards takes the session (`peer` dropped on the way to a move with
  // no card) → the host's PDF read the peer's Auto let start runs as this Mac's and the fill goes on.
  it("a peer's move from Ask to Auto during this Mac's turn takes the session: the host's PDF read after it is the peer's", async () => {
    const h = await start('work', undefined, GEMMA);
    const { stage } = await ok(h.local, {
      method: 'POST',
      path: '/api/chat/pdf-stage',
      body: { stage: null, page: 1, pages: 1, data: JPEG },
    });
    const pdf = { kind: 'pdf', name: 'report.pdf', stage, pages: 1 };
    const id = await made(h, h.local, 'work', 'hold read', { attachments: [pdf] });
    const off = runtime!.watchChat({ scope: 'conversation', conversationId: id }, () => {});
    try {
      await until(() => count(h, 'session/prompt') === 1, 10_000);
      expect(
        await ok(h.peer, { method: 'POST', path: at(id, '/permission-mode'), body: { mode: 'auto', up: true } }),
      ).toEqual({ mode: 'auto' });
      writeFileSync(h.gate, '');
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
      expect([await fillLogin(h, id), h.fills()]).toEqual([{ ok: false, reason: 'unavailable' }, 0]);
    } finally {
      off();
    }
  }, 30_000);

  // Mutation: the queue keeps no record of who opened an edit, or the stream's end lets the rows go as no one's → the
  // row the peer's open edit held starts as this Mac's.
  it("rows a peer's open edit held, let go when the last page leaves, start as the peer's; this Mac's edit, as before", async () => {
    for (const who of ['peer', 'local'] as const) {
      const h = await start('chat');
      const id = await made(h, h.local, 'chat', 'hold first');
      const off = runtime!.watchChat({ scope: 'conversation', conversationId: id }, () => {});
      const row = (
        await ok(h.local, { method: 'POST', path: at(id, '/prompt'), body: { text: 'later', whenBusy: 'queue' } })
      ).queued as string;
      const opener = who === 'peer' ? h.peer : h.local;
      await ok(opener, { method: 'PATCH', path: at(id, `/queue/${row}`), body: { editing: true } });
      writeFileSync(h.gate, '');
      await idle(id);
      expect(count(h, 'session/prompt')).toBe(1);
      off();
      await until(() => count(h, 'session/prompt') === 2, 10_000);
      await idle(id);
      const reason = who === 'peer' ? 'unavailable' : 'not_answered';
      expect([who, await fillLogin(h, id), h.fills()]).toEqual([who, { ok: false, reason }, 0]);
      await runtime!.close();
      runtime = undefined;
      rmSync(base, { recursive: true, force: true });
      mkdirSync(base, { recursive: true });
    }
  }, 60_000);

  // Mutation: a peer's move down skips the mark → this Mac's running turn keeps the session and fills.
  it("a peer's move down takes the session too", async () => {
    const h = await start('work');
    await ok(h.local, {
      method: 'POST',
      path: '/api/chat/drafts/d1/permission-mode',
      body: { mode: 'bypass', up: true, cwd: h.project },
    });
    const id = await made(h, h.local, 'work', 'hold first', { draft: 'd1', shownMode: 'bypass' });
    await until(() => count(h, 'session/prompt') === 1, 10_000);
    expect(
      await ok(h.peer, { method: 'POST', path: at(id, '/permission-mode'), body: { mode: 'ask', up: false } }),
    ).toEqual({ mode: 'ask' });
    expect([await fillLogin(h, id), h.fills()]).toEqual([{ ok: false, reason: 'unavailable' }, 0]);
    writeFileSync(h.gate, '');
    await idle(id);
  }, 30_000);
});
