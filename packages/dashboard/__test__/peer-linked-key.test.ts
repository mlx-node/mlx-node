/**
 * A paired peer's Chat work and a web search key linked from 1Password, through the remote scope and the real runtime
 * on the scripted fake agent: the peer's turn never sends `resolve-key` (1Password may ask for Touch ID on the host's
 * screen) and its agent gets no key, a turn on this Mac still reads it, and the peer's next turn uses that value. A
 * fake 1Password helper; a temp folder; no 1Password, no network.
 */

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { chatPaths } from '../src/chat/paths.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { ConversationEvent } from '../src/chat/types.js';
import { BookStore, emptyBook } from '../src/onepassword/book.js';
import type { OnePasswordHelperRequest } from '../src/onepassword/types.js';
import { createRemoteScopedRuntime } from '../src/remote/scope.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import { endpointModel, FAKE_AGENT, INFERENCE_TOKEN, readScenario, until, type Json } from './helpers/chat-fake.js';
import { startFakeEngine, type FakeEngine } from './helpers/fake-engine.js';

const LINKED = 'exa-linked-key-7f3a9c2e';
const ACCOUNT = { id: 'Personal', label: 'Personal', url: null, addedAt: 1 };

let base: string;
let engine: FakeEngine;
let runtime: DashboardRuntime | undefined;

beforeEach(async () => {
  base = mkdtempSync(join(tmpdir(), 'dash-peer-linked-'));
  engine = await startFakeEngine();
});

afterEach(async () => {
  await runtime?.close();
  runtime = undefined;
  await engine.close();
  rmSync(base, { recursive: true, force: true });
});

/** Exa selected, its key linked in the Password book; the runtime with a helper that answers each `resolve-key`. */
async function start(
  mutate: (scenario: Json) => void = () => {},
): Promise<{ requests: OnePasswordHelperRequest[]; sessions: () => Json[] }> {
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
  }));
  const recordTo = join(base, 'record.jsonl');
  const scenarioPath = join(base, 'chat-basic.json');
  const scenario = { ...readScenario('chat-basic'), recordTo };
  mutate(scenario);
  writeFileSync(scenarioPath, JSON.stringify(scenario));
  const requests: OnePasswordHelperRequest[] = [];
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
  return { requests, sessions };
}

/** The web search key the agent was given for a new session. */
function searchKey(session: Json): string | undefined {
  const env = ((session.params as Json).mcpServers as Json[])[0]!.env as Array<{ name: string; value: string }>;
  return env.find((e) => e.name === 'MLX_WEB_SEARCH_KEY')?.value;
}

/** Makes a Chat conversation through `rpc`; its id once its first turn started. */
async function posted(rpc: Pick<DashboardRuntime, 'call'>, text = 'hi'): Promise<string> {
  const response = await rpc.call({
    method: 'POST',
    path: '/api/chat/conversations',
    body: { mode: 'chat', text },
  });
  expect(response).toMatchObject({ ok: true, status: 201 });
  return ((response as { body: Json }).body.conversation as Json).id as string;
}

/** Waits until the first turn of conversation `id` ended. */
async function ended(id: string): Promise<void> {
  const events: ConversationEvent[] = [];
  const off = runtime!.watchChat({ scope: 'conversation', conversationId: id }, (e) =>
    events.push(e as ConversationEvent),
  );
  try {
    await until(() => events.some((e) => (e.type === 'turn' || e.type === 'sync') && e.turn === null), 5_000);
  } finally {
    off();
  }
}

/** Makes a Chat conversation through `rpc` and waits until its first turn ended. */
async function created(rpc: Pick<DashboardRuntime, 'call'>): Promise<void> {
  await ended(await posted(rpc));
}

describe("a paired peer's Chat work and a key linked from 1Password", () => {
  it('a peer turn asks the host 1Password nothing; a turn on this Mac reads the key; the next peer turn uses it', async () => {
    const { requests, sessions } = await start();
    const peer = createRemoteScopedRuntime(runtime!);
    const resolves = (): number => requests.filter((request) => request.op === 'resolve-key').length;

    await created(peer);
    expect(resolves()).toBe(0);
    expect(sessions().map(searchKey)).toEqual(['']);

    await created(runtime!);
    expect(resolves()).toBe(1);
    expect(sessions().map(searchKey)).toEqual(['', LINKED]);

    await created(peer);
    expect(resolves()).toBe(1);
    expect(sessions().map(searchKey)).toEqual(['', LINKED, LINKED]);
    expect(JSON.stringify(requests)).not.toContain(LINKED);
  }, 30_000);

  // Mutation: drop the create from `AgentHost.hasWork` → the key read marks the host stale under the peer's turn, and
  // that turn's end stops the agent while this Mac's `session/new` is in flight: the create fails `agent-crashed`.
  it("a chat on this Mac started while the peer's turn runs is made, and the peer's turn ends", async () => {
    const gate = join(base, 'gate');
    const { requests, sessions } = await start((scenario) => {
      scenario.faults = { delayMs: { 'session/new': 600 } };
      scenario.prompts = [
        { match: 'hold', steps: [{ holdOn: gate }, { text: 'Done.' }, { end: { stopReason: 'end_turn' } }] },
        ...(scenario.prompts as Json[]),
      ];
    });
    const peer = createRemoteScopedRuntime(runtime!);
    const peerId = await posted(peer, 'hold');
    const local = posted(runtime!);
    await until(() => sessions().length === 2, 10_000);
    writeFileSync(gate, '');
    await ended(peerId);
    await ended(await local);
    expect(requests.filter((request) => request.op === 'resolve-key')).toHaveLength(1);
    expect(sessions().map(searchKey)).toEqual(['', LINKED]);
  }, 30_000);
});
