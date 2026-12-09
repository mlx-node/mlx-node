/**
 * A paired peer's Chat work and `mlx_logins`, through the remote scope and the real runtime on the scripted fake agent,
 * the session's own key over the real socket: while a peer had the session's last say, `fill_login` starts no 1Password
 * read, not even the one-time code this session's grant from a turn on this Mac would cover with no card, and a list
 * still answers from the Password book. A turn on this Mac gives the session back; once it ended, nothing runs for a
 * fill to belong to, so the fill is not answered. A fake MAIN (`peekControl`); a temp folder; no 1Password, no network.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { askLogins, type BrokerTarget } from '../src/chat/logins/broker-client.js';
import { chatPaths } from '../src/chat/paths.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { ConversationEvent } from '../src/chat/types.js';
import { BookStore, emptyBook } from '../src/onepassword/book.js';
import type { PeekRequest, PeekTarget } from '../src/onepassword/peek-types.js';
import { createRemoteScopedRuntime } from '../src/remote/scope.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import { endpointModel, FAKE_AGENT, INFERENCE_TOKEN, readScenario, until, type Json } from './helpers/chat-fake.js';
import { startFakeEngine, type FakeEngine } from './helpers/fake-engine.js';

const LOGIN_ID = 'pb_00000201';
const ACCOUNT = { id: 'Personal', label: 'Personal', url: null, addedAt: 1 };

let base: string;
let engine: FakeEngine;
let runtime: DashboardRuntime | undefined;

beforeEach(async () => {
  base = mkdtempSync(join(tmpdir(), 'dash-peer-logins-'));
  engine = await startFakeEngine();
});

afterEach(async () => {
  await runtime?.close();
  runtime = undefined;
  await engine.close();
  rmSync(base, { recursive: true, force: true });
});

/** The GitHub login in the Password book, agents on; MAIN shows a code form on github.com with this session's grant. */
async function start(): Promise<{
  peeked: PeekRequest[];
  grantFor: (sessionId: string) => void;
  sessions: () => Json[];
}> {
  const paths = chatPaths(join(base, 'chat'));
  mkdirSync(paths.root, { recursive: true });
  await new BookStore(paths.passwordBook).change(() => ({
    ...emptyBook(),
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
  const recordTo = join(base, 'record.jsonl');
  const scenarioPath = join(base, 'chat-basic.json');
  const scenario: Json = { ...readScenario('chat-basic'), recordTo };
  // `mlx_web` and `mlx_logins`.
  (scenario.session as Json).mcpServers = 2;
  writeFileSync(scenarioPath, JSON.stringify(scenario));
  const peeked: PeekRequest[] = [];
  let owner: string | null = null;
  const target = (): PeekTarget => ({
    guest: 7,
    title: 'GitHub',
    mainOrigin: 'https://github.com',
    focusedAt: 1,
    forms: [{ frame: 'f1', origin: 'https://github.com', host: 'github.com', kind: 'code', top: true, getForm: false }],
    grant:
      owner === null
        ? null
        : {
            account: 'Personal',
            vaultId: 'v1',
            itemId: 'github',
            title: 'GitHub',
            site: 'github.com',
            until: Date.now() + 60_000,
            codeDone: false,
            owner: owner as `agent:${string}`,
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
    onePasswordControl: () => Promise.resolve({ kind: 'code', code: 'failed' }),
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
      homeDir: join(base, 'home'),
      tempRoots: [],
      agentCommand: { command: process.execPath, args: [FAKE_AGENT, scenarioPath] },
      secrets: new MemorySecretStore(),
      readEndpoint: async () => ({
        version: 1,
        pid: process.pid,
        url: engine.url,
        token: INFERENCE_TOKEN,
        models: [endpointModel('qwen3.5-4b', '/models/qwen3.5-4b')],
      }),
      timings: { stopEofMs: 300, stopTermMs: 300 },
      flushMs: 5,
      stateCoalesceMs: 5,
    },
  });
  const sessions = (): Json[] => {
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
      .filter((record) => record.kind === 'in' && (record.msg as Json).method === 'session/new')
      .map((record) => record.msg as Json);
  };
  return { peeked, grantFor: (sessionId) => (owner = `agent:${sessionId}`), sessions };
}

/** Where the session's `mlx_logins` asks, from its `session/new`. */
function loginsTarget(session: Json): BrokerTarget {
  const servers = (session.params as Json).mcpServers as Array<{
    name: string;
    env: Array<{ name: string; value: string }>;
  }>;
  const env = servers.find((server) => server.name === 'mlx_logins')!.env;
  const value = (name: string): string => env.find((e) => e.name === name)!.value;
  return { endpoint: value('MLX_LOGINS_ENDPOINT'), key: value('MLX_LOGINS_KEY') };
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

/** Runs `send`, a prompt to the idle conversation `id`, and waits until its turn ended. */
async function turn(id: string, send: () => Promise<unknown>): Promise<void> {
  let ended = false;
  const off = runtime!.watchChat({ scope: 'conversation', conversationId: id }, (event) => {
    const e = event as ConversationEvent;
    if (e.type === 'turn' && e.turn === null) ended = true;
  });
  try {
    expect(await send()).toMatchObject({ ok: true });
    await until(() => ended, 10_000);
  } finally {
    off();
  }
}

describe("a paired peer's Chat work and mlx_logins", () => {
  it('fills nothing, not even the code a grant covers with no card: unavailable while the peer leads, not answered once this Mac leads but no turn runs; lists still answer', async () => {
    const { peeked, grantFor, sessions } = await start();
    const peer = createRemoteScopedRuntime(runtime!);
    const response = await peer.call({
      method: 'POST',
      path: '/api/chat/conversations',
      body: { mode: 'chat', text: 'hi' },
    });
    expect(response).toMatchObject({ ok: true, status: 201 });
    const id = ((response as { body: Json }).body.conversation as Json).id as string;
    await idle(id);
    const target = loginsTarget(sessions()[0]!);
    // A turn on this Mac got Fill once: MAIN holds this session's grant for the code.
    grantFor(id);
    const fill = { tool: 'fill_login', id: LOGIN_ID, reason: null } as const;

    expect(await askLogins(target, fill)).toEqual({ ok: false, reason: 'unavailable' });
    expect(peeked.filter((request) => request.op === 'fill')).toEqual([]);
    expect(await askLogins(target, { tool: 'list_logins', site: 'github.com' })).toEqual([
      { id: LOGIN_ID, title: 'GitHub', username: 'octo' },
    ]);

    // This Mac's turn takes the session back; it ended, so nothing runs for the fill to belong to.
    await turn(id, () =>
      runtime!.call({ method: 'POST', path: `/api/chat/conversations/${id}/prompt`, body: { text: 'hi again' } }),
    );
    expect(await askLogins(target, fill)).toEqual({ ok: false, reason: 'not_answered' });

    await turn(id, () =>
      peer.call({ method: 'POST', path: `/api/chat/conversations/${id}/prompt`, body: { text: 'and again' } }),
    );
    expect(await askLogins(target, fill)).toEqual({ ok: false, reason: 'unavailable' });
    expect(peeked.filter((request) => request.op === 'fill')).toEqual([]);
  }, 30_000);
});
