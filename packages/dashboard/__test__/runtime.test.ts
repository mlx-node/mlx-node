/**
 * The transport-independent runtime: bootstrap, `call`, the thread split, and
 * shutdown ordering.
 */

import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { MessageChannel } from 'node:worker_threads';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { MainApiContext, WorkerApiContext } from '../src/api/context.js';
import { dispatchMain, dispatchWorker, routeThreadFor } from '../src/api/dispatch.js';
import { ROUTES } from '../src/api/routes.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { ChatHostState } from '../src/chat/types.js';
import type { LiveEvent } from '../src/live.js';
import { AccountStore } from '../src/onepassword/accounts.js';
import type { PeekRequest } from '../src/onepassword/peek-types.js';
import type { PasswordBookState } from '../src/onepassword/types.js';
import { defaultUnavailableRemoteState } from '../src/remote/feed.js';
import type { SavedRemoteHost } from '../src/remote/types.js';
import { createRpcClient } from '../src/rpc/client.js';
import { serveRuntimeOverPort } from '../src/rpc/host.js';
import { bindEventTargetPort } from '../src/rpc/port.js';
import { createDashboardRuntime, type DashboardRuntime, type RuntimeLifecycleEvent } from '../src/runtime.js';
import { startDbWorker } from '../src/worker/client.js';
import { startInProcessDbWorker } from '../src/worker/in-process.js';

let base: string;
let tracesDir: string;
let modelsDir: string;
let runtime: DashboardRuntime;
/**
 * Shutdown witnesses in the order they happened. The database now lives on the
 * worker, so its close is observed through the lifecycle notification the worker
 * posts AFTER closing the handle; main-thread steps push into the same array.
 */
let order: string[];

/** Enough real trace files that an ingest spans several I/O turns. */
const TRACE_FILE_COUNT = 120;

function seedTraces(dir: string, count: number): void {
  mkdirSync(dir, { recursive: true });
  for (let i = 0; i < count; i++) {
    const line = JSON.stringify({ traceId: `rt-${i}`, ts: 1, model: 'qwen3_5' });
    writeFileSync(join(dir, `2026-07-01-${i}.jsonl`), `${line}\n`);
  }
}

/** Fake checkpoints `DELETE /api/models/:name` can act on. */
function seedModels(dir: string, ids: string[]): void {
  for (const id of ids) {
    const modelDir = join(dir, id);
    mkdirSync(modelDir, { recursive: true });
    writeFileSync(join(modelDir, 'config.json'), '{}');
  }
}

/** Settle `promise`, or resolve to `'HUNG'` — a hang must fail fast, not at the 2 min test timeout. */
async function withDeadline<T>(promise: Promise<T>, ms: number): Promise<T | 'HUNG'> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<'HUNG'>((resolve) => {
    timer = setTimeout(() => resolve('HUNG'), ms);
  });
  try {
    return await Promise.race([promise, deadline]);
  } finally {
    clearTimeout(timer);
  }
}

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'dash-runtime-'));
  tracesDir = join(base, 'traces');
  seedTraces(tracesDir, TRACE_FILE_COUNT);
  modelsDir = join(base, 'models');
  mkdirSync(modelsDir, { recursive: true });
  seedModels(modelsDir, ['rt-0', 'rt-1', 'rt-2', 'rt-3', 'rt-4']);

  order = [];
  runtime = createDashboardRuntime({
    chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
    agentHome: join(base, 'agent-home'),
    dbPath: ':memory:',
    tracesDir,
    modelsDir,
    onLifecycle: (event: RuntimeLifecycleEvent) => order.push(event.type),
  });
});

afterEach(async () => {
  await runtime.close();
  rmSync(base, { recursive: true, force: true });
});

describe('dashboard runtime — call', () => {
  /**
   * `call` documents that it never rejects, and route matching decodes each
   * `:param` with `decodeURIComponent` — which throws on a malformed escape.
   * The ownership check that triggers that decode used to run BEFORE the try,
   * so a caller got a bare `URIError` instead of the envelope everything else
   * produces.
   *
   * Both threads are asserted deliberately: fixing only the main-thread branch
   * leaves the worker-owned leg rejecting, and this suite has a habit of going
   * green for the wrong reason. So is the `%25` control — a well-formed escape
   * must stay an ordinary miss, or a blanket "reject anything with a %" would
   * pass the first two assertions.
   */
  it('returns a failure envelope, never a rejection, for a malformed percent-escape', async () => {
    // Worker-owned route.
    await expect(runtime.call({ method: 'DELETE', path: '/api/models/%' })).resolves.toMatchObject({
      ok: false,
      code: 'E_BAD_REQUEST',
      status: 400,
    });
    // Main-owned route, same shape.
    await expect(runtime.call({ method: 'DELETE', path: '/api/downloads/%' })).resolves.toMatchObject({
      ok: false,
      code: 'E_BAD_REQUEST',
      status: 400,
    });
    // Control: `%25` decodes cleanly to `%`, so this is a plain miss.
    await expect(runtime.call({ method: 'DELETE', path: '/api/models/%25' })).resolves.toMatchObject({
      ok: false,
      code: 'E_NOT_FOUND',
      status: 404,
    });
  });

  it('answers an API call with the route body, no socket involved', async () => {
    const res = await runtime.call({ method: 'GET', path: '/api/health' });
    expect(res.status).toBe(200);
    expect(res.ok ? res.body : null).toMatchObject({ status: 'ok', tracesDir, modelsDir, homeDir: homedir() });
  });

  it('parses the query string off the path', async () => {
    await runtime.ingestNow();
    const res = await runtime.call({ method: 'GET', path: '/api/metrics/summary?from=0&to=10' });
    expect(res.ok).toBe(true);
    const body = res.ok ? (res.body as { range: { from: number | null; to: number | null } }) : null;
    expect(body?.range).toEqual({ from: 0, to: 10 });
  });

  it('returns a failure envelope (never rejects) for an unknown path', async () => {
    const res = await runtime.call({ method: 'GET', path: '/not-an-api-path' });
    expect(res.ok).toBe(false);
    expect(res.status).toBe(404);
    expect(res.ok ? '' : res.code).toBe('E_NOT_FOUND');
  });

  it('refuses the SSE route over a transport that cannot stream', async () => {
    const res = await runtime.call({ method: 'GET', path: '/api/downloads/job-1/events' });
    expect(res.status).toBe(503);
    expect(res.ok ? '' : res.code).toBe('E_UNAVAILABLE');
  });
});

// The whole point of the split: a synchronous query on the worker must not stall
// the thread that owns the transport, the download manager and its progress
// events. Asserting SETTLE ORDER rather than a duration keeps it deterministic —
// a transport-thread route is answered in microtasks, so it cannot lose to a
// cross-thread round trip, let alone one queued behind a 120-file ingest.
describe('dashboard runtime — coding agents sandbox', () => {
  it('looks up instruction files under the home it was given, never the real one', async () => {
    const home = join(base, 'home');
    const sandboxed = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      codingAgents: { home, env: {} },
    });
    try {
      const response = await sandboxed.call({
        method: 'POST',
        path: '/api/coding-agents',
        body: { action: 'refresh' },
      });
      expect(response.ok).toBe(true);
      const agents = (response as { body: { agents: { id: string; path: string }[] } }).body.agents;
      expect(agents.map((agent) => agent.id)).toEqual(['claude', 'codex', 'grok']);
      for (const agent of agents) expect(agent.path.startsWith(`${home}/`)).toBe(true);
      expect(agents.find((agent) => agent.id === 'claude')?.path).toBe(join(home, '.claude', 'CLAUDE.md'));
    } finally {
      await sandboxed.close();
    }
  });
});

describe('dashboard runtime — Password book', () => {
  it('shares the 1Password account list with the book, and Remove of an account drops its logins', async () => {
    const accounts = new AccountStore(join(base, 'chat', 'onepassword.json'));
    await accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    const asked: string[] = [];
    const wired = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      onePassword: { detect: () => Promise.resolve({ state: 'ready', version: '8.12.48' }) },
      onePasswordControl: (request) => {
        asked.push(request.op);
        if (request.op === 'vaults') {
          return Promise.resolve({ kind: 'vaults', vaults: [{ id: 'v1', title: 'Personal', personal: true }] });
        }
        if (request.op === 'describe') {
          const item = {
            vaultId: 'v1',
            itemId: 'github',
            title: 'GitHub',
            category: 'login',
            websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
            username: 'octo',
            methods: { password: true, otp: false },
            fields: [],
          };
          return Promise.resolve({ kind: 'item', item });
        }
        return Promise.resolve({ kind: 'ok' });
      },
    });
    try {
      const book = async () => {
        const res = await wired.call({ method: 'GET', path: '/api/onepassword/book' });
        return res.ok ? (res.body as PasswordBookState) : null;
      };
      expect(await book()).toMatchObject({ available: true, connected: true, logins: [] });
      const added = await wired.call({
        method: 'POST',
        path: '/api/onepassword/book',
        body: { account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] },
      });
      expect(added).toMatchObject({ ok: true, body: { logins: [{ title: 'GitHub', vault: 'Personal' }] } });
      const removed = await wired.call({ method: 'DELETE', path: '/api/onepassword/accounts/Personal' });
      expect(removed).toMatchObject({ ok: true, body: { accounts: [] } });
      expect(await book()).toMatchObject({ connected: false, logins: [] });
      expect(asked).toEqual(['vaults', 'describe', 'forget']);
    } finally {
      await wired.close();
    }
  });

  it('tells MAIN to keep typed passwords only while Sign in from Peek is on and an account is saved', async () => {
    const accounts = new AccountStore(join(base, 'chat', 'onepassword.json'));
    await accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    const captures: Array<{ on: boolean; neverSave: string[] }> = [];
    const wired = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      onePassword: { detect: () => Promise.resolve({ state: 'ready', version: '8.12.48' }) },
      onePasswordControl: () => Promise.resolve({ kind: 'ok' }),
      peekControl: (request) => {
        if (request.op === 'capture') captures.push({ on: request.on, neverSave: request.neverSave });
        return Promise.resolve({ kind: 'ok' });
      },
    });
    const settled = (count: number): Promise<void> =>
      vi.waitFor(() => expect(captures.length).toBeGreaterThanOrEqual(count), { timeout: 5_000 });
    try {
      await settled(1);
      expect(captures).toEqual([{ on: true, neverSave: [] }]);
      await wired.call({ method: 'PUT', path: '/api/onepassword/book/settings', body: { peek: false } });
      await settled(2);
      expect(captures.at(-1)).toEqual({ on: false, neverSave: [] });
      await wired.call({ method: 'PUT', path: '/api/onepassword/book/settings', body: { agents: true } });
      await wired.call({ method: 'PUT', path: '/api/onepassword/book/settings', body: { peek: true } });
      await settled(3);
      expect(captures).toHaveLength(3);
      expect(captures.at(-1)).toEqual({ on: true, neverSave: [] });
      await wired.call({ method: 'DELETE', path: '/api/onepassword/accounts/Personal' });
      await settled(4);
      expect(captures.at(-1)).toEqual({ on: false, neverSave: [] });
    } finally {
      await wired.close();
    }
  });

  it("Peek's routes read the same book and reach MAIN through peekControl", async () => {
    const accounts = new AccountStore(join(base, 'chat', 'onepassword.json'));
    await accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    const peeked: PeekRequest[] = [];
    const wired = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      onePassword: { detect: () => Promise.resolve({ state: 'ready', version: '8.12.48' }) },
      onePasswordControl: (request) => {
        if (request.op === 'vaults') {
          return Promise.resolve({ kind: 'vaults', vaults: [{ id: 'v1', title: 'Personal', personal: true }] });
        }
        const item = {
          vaultId: 'v1',
          itemId: 'github',
          title: 'GitHub',
          category: 'login',
          websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
          username: 'octo',
          methods: { password: true, otp: false },
          fields: [],
        };
        return Promise.resolve(request.op === 'describe' ? { kind: 'item', item } : { kind: 'ok' });
      },
      peekControl: (request) => {
        peeked.push(request);
        return Promise.resolve({ kind: 'filled', filled: ['username', 'password'] });
      },
    });
    try {
      const added = await wired.call({
        method: 'POST',
        path: '/api/onepassword/book',
        body: { account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] },
      });
      const id = added.ok ? (added.body as PasswordBookState).logins[0]?.id : undefined;
      const match = await wired.call({
        method: 'POST',
        path: '/api/onepassword/peek/match',
        body: { origins: ['https://github.com'] },
      });
      expect(match).toMatchObject({ ok: true, body: { enabled: true, logins: [{ id, title: 'GitHub' }] } });
      const filled = await wired.call({
        method: 'POST',
        path: '/api/onepassword/peek/fill',
        body: { guest: 7, frame: 'f1', origin: 'https://github.com', pick: { book: id }, step: 'login' },
      });
      expect(filled).toMatchObject({ ok: true, body: { ok: true, filled: ['username', 'password'] } });
      expect(peeked.filter((request) => request.op !== 'capture')).toEqual([
        {
          op: 'fill',
          guest: 7,
          frame: 'f1',
          origin: 'https://github.com',
          account: 'Personal',
          vaultId: 'v1',
          itemId: 'github',
          title: 'GitHub',
          step: 'login',
          owner: 'person',
          until: expect.any(Number),
        },
      ]);
    } finally {
      await wired.close();
    }
  });

  it("puts MAIN's late saves in the book, then tells MAIN through peekKept", async () => {
    const accounts = new AccountStore(join(base, 'chat', 'onepassword.json'));
    await accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    const kept: unknown[] = [];
    const wired = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      onePassword: { detect: () => Promise.resolve({ state: 'ready', version: '8.12.48' }) },
      peekControl: () => Promise.resolve({ kind: 'ok' }),
      peekKept: (place) => kept.push(place),
    });
    try {
      const saved = {
        vaultId: 'v1',
        itemId: 'new1',
        vault: 'Personal',
        title: 'github.com',
        username: 'octo',
        url: 'https://github.com',
      };
      await wired.addPeekSaves([{ account: 'Personal', saved }]);
      const book = await wired.call({ method: 'GET', path: '/api/onepassword/book' });
      expect(book.ok ? (book.body as PasswordBookState).logins.map((login) => login.itemId) : null).toEqual(['new1']);
      expect(kept).toEqual([{ account: 'Personal', vaultId: 'v1', itemId: 'new1' }]);
    } finally {
      await wired.close();
    }
  });

  it("stops the person's Peek fill in MAIN when the page's connection is retired while MAIN still fills", async () => {
    // A switch to Remote Control closes the page's client on this Control Panel; the page's Cancel then goes to the
    // remote bridge, which refuses every 1Password route, so the retired connection is what has to stop the fill.
    const accounts = new AccountStore(join(base, 'chat', 'onepassword.json'));
    await accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    const peeked: PeekRequest[] = [];
    let answerFill: (reply: unknown) => void = () => {};
    const wired = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      onePassword: { detect: () => Promise.resolve({ state: 'ready', version: '8.12.48' }) },
      onePasswordControl: (request) => {
        if (request.op === 'vaults') {
          return Promise.resolve({ kind: 'vaults', vaults: [{ id: 'v1', title: 'Personal', personal: true }] });
        }
        const item = {
          vaultId: 'v1',
          itemId: 'github',
          title: 'GitHub',
          category: 'login',
          websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
          username: 'octo',
          methods: { password: true, otp: false },
          fields: [],
        };
        return Promise.resolve(request.op === 'describe' ? { kind: 'item', item } : { kind: 'ok' });
      },
      // MAIN's fill waits (1Password asks for Touch ID) until a cancel for it comes.
      peekControl: (request) => {
        peeked.push(request);
        if (request.op === 'fill') return new Promise((resolve) => (answerFill = resolve));
        if (request.op === 'cancel-fill' && request.owner === 'person')
          answerFill({ kind: 'refused', code: 'cancelled' });
        return Promise.resolve({ kind: 'ok' });
      },
    });
    const { port1, port2 } = new MessageChannel();
    const dispose = serveRuntimeOverPort(wired, bindEventTargetPort(port2));
    const client = createRpcClient(bindEventTargetPort(port1), { cancellationGraceMs: 5_000 });
    try {
      const added = await wired.call({
        method: 'POST',
        path: '/api/onepassword/book',
        body: { account: 'Personal', picks: [{ vaultId: 'v1', itemId: 'github' }] },
      });
      const id = added.ok ? (added.body as PasswordBookState).logins[0]?.id : undefined;
      const pending = client.call(
        {
          method: 'POST',
          path: '/api/onepassword/peek/fill',
          body: { guest: 7, frame: 'f1', origin: 'https://github.com', pick: { book: id }, step: 'login' },
        },
        { timeoutMs: 180_000 },
      );
      await vi.waitFor(() => expect(peeked.some((request) => request.op === 'fill')).toBe(true), { timeout: 5_000 });
      expect(peeked.filter((request) => request.op !== 'capture').map((request) => request.op)).toEqual(['fill']);
      client.close();
      expect(await withDeadline(pending, 4_000)).toEqual({
        ok: true,
        status: 200,
        body: { ok: false, code: 'cancelled' },
      });
      expect(peeked.filter((request) => request.op !== 'capture').slice(1)).toEqual([
        { op: 'cancel-fill', guest: 7, owner: 'person' },
      ]);
    } finally {
      client.close();
      dispose();
      port1.close();
      port2.close();
      await wired.close();
    }
  });

  it("stops Make's fill in MAIN when the page's connection is retired, and keeps the login 1Password saved", async () => {
    const accounts = new AccountStore(join(base, 'chat', 'onepassword.json'));
    await accounts.put({ id: 'Personal', label: 'Personal', url: null, addedAt: 1 });
    const peeked: PeekRequest[] = [];
    let answerMake: (reply: unknown) => void = () => {};
    const saved = {
      vaultId: 'v1',
      itemId: 'made-1',
      vault: 'Personal',
      title: 'github.com',
      username: 'octo',
      url: 'https://github.com',
    };
    const wired = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      onePassword: { detect: () => Promise.resolve({ state: 'ready', version: '8.12.48' }) },
      onePasswordControl: () => Promise.resolve({ kind: 'ok' }),
      // 1Password has the Make; the person's cancel keeps the password from the frame, and the login stays saved.
      peekControl: (request) => {
        peeked.push(request);
        if (request.op === 'make') return new Promise((resolve) => (answerMake = resolve));
        if (request.op === 'cancel-fill' && request.owner === 'person')
          answerMake({ kind: 'made', saved, code: 'cancelled' });
        return Promise.resolve({ kind: 'ok' });
      },
    });
    const { port1, port2 } = new MessageChannel();
    const dispose = serveRuntimeOverPort(wired, bindEventTargetPort(port2));
    const client = createRpcClient(bindEventTargetPort(port1), { cancellationGraceMs: 5_000 });
    try {
      const pending = client.call(
        {
          method: 'POST',
          path: '/api/onepassword/peek/make',
          body: { guest: 7, frame: 'f1', origin: 'https://github.com', account: 'Personal', vaultId: null },
        },
        { timeoutMs: 400_000 },
      );
      await vi.waitFor(() => expect(peeked.some((request) => request.op === 'make')).toBe(true), { timeout: 5_000 });
      expect(peeked.filter((request) => request.op !== 'capture').map((request) => request.op)).toEqual(['make']);
      client.close();
      expect(await withDeadline(pending, 4_000)).toEqual({
        ok: true,
        status: 200,
        body: { ok: true, vault: 'Personal', inBook: true, filled: false },
      });
      expect(peeked.filter((request) => request.op !== 'capture').slice(1)).toEqual([
        { op: 'cancel-fill', guest: 7, owner: 'person' },
      ]);
      const book = await wired.call({ method: 'GET', path: '/api/onepassword/book' });
      const logins = book.ok ? (book.body as PasswordBookState).logins : [];
      expect(logins.map((login) => [login.itemId, login.username])).toEqual([['made-1', 'octo']]);
    } finally {
      client.close();
      dispose();
      port1.close();
      port2.close();
      await wired.close();
    }
  });

  it("drops a server's token key once MAIN's saved servers no longer list it, and sends MAIN a link it lacks", async () => {
    const remoteKey = (n: number, hostId: string) => ({
      id: `pb_${(0x200 + n).toString(16).padStart(8, '0')}`,
      account: 'Personal',
      vaultId: 'v1',
      itemId: `token-${n}`,
      sectionId: null,
      fieldId: 'credential',
      item: `Token ${n}`,
      field: 'credential',
      vault: 'Personal',
      use: { kind: 'remote', hostId },
      addedAt: 1,
    });
    const remoteCalls: unknown[] = [];
    const bookPath = join(base, 'chat', 'password-book.json');
    mkdirSync(join(base, 'chat'), { recursive: true });
    // The keys' account is saved: a key of an account no longer saved is never linked again.
    await new AccountStore(join(base, 'chat', 'onepassword.json')).put({
      id: 'Personal',
      label: 'Personal',
      url: null,
      addedAt: 1,
    });
    writeFileSync(
      bookPath,
      JSON.stringify({
        v: 1,
        logins: [],
        keys: [remoteKey(1, 'lab'), remoteKey(2, 'gone')],
        settings: { peek: true, agents: false },
        neverSave: [],
      }),
    );
    const host = (hostId: string): SavedRemoteHost => ({
      hostId,
      name: hostId,
      kind: 'mlx-serve',
      host: '127.0.0.1',
      port: 8080,
      addresses: ['127.0.0.1'],
      baseUrl: 'http://127.0.0.1:8080',
      scope: 'inference',
      pqVerified: false,
      lastConnectedAt: null,
      addedAt: 1,
      tokenLink: null,
    });
    const wired = createDashboardRuntime({
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        homeDir: join(base, 'home'),
        secrets: new MemorySecretStore(),
      },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      onePassword: { detect: () => Promise.resolve({ state: 'ready', version: '8.12.48' }) },
      onePasswordControl: () => Promise.resolve({ kind: 'ok' }),
      remoteControl: (request) => {
        remoteCalls.push(request);
        return Promise.resolve({ ok: true, status: 200, body: null });
      },
    });
    const hosts = async (): Promise<string[]> => {
      const res = await withDeadline(wired.call({ method: 'GET', path: '/api/onepassword/book' }), 10_000);
      return res !== 'HUNG' && res.ok
        ? (res.body as PasswordBookState).keys.map((key) => (key.use.kind === 'remote' ? key.use.hostId : ''))
        : [];
    };
    try {
      // A state from before MAIN's remote store opened lists no server and drops nothing.
      expect(wired.setRemoteState(defaultUnavailableRemoteState())).toBe(true);
      expect(await hosts()).toEqual(['lab', 'gone']);
      expect(
        wired.setRemoteState({ ...defaultUnavailableRemoteState(), available: true, savedHosts: [host('lab')] }),
      ).toBe(true);
      await vi.waitFor(async () => expect(await hosts()).toEqual(['lab']), { timeout: 5_000 });
      const link = { account: 'Personal', vaultId: 'v1', itemId: 'token-1', sectionId: null, fieldId: 'credential' };
      const sent = { action: 'set-token-link', hostId: 'lab', link };
      expect(remoteCalls).toEqual([sent]);
      // MAIN now holds the book's link: nothing more to send for it. The clear of a link no key names ends that pass.
      wired.setRemoteState({
        ...defaultUnavailableRemoteState(),
        available: true,
        savedHosts: [
          { ...host('lab'), tokenLink: link },
          { ...host('studio'), tokenLink: { ...link, itemId: 'token-9' } },
        ],
      });
      const cleared = { action: 'set-token-link', hostId: 'studio', link: null };
      await vi.waitFor(() => expect(remoteCalls).toEqual([sent, cleared]), { timeout: 5_000 });
      expect(await hosts()).toEqual(['lab']);
    } finally {
      expect(await withDeadline(wired.close(), 10_000)).not.toBe('HUNG');
    }
  });
});

describe('dashboard runtime — an engine on another computer', () => {
  it('recommends the build for that computer, not for this one', async () => {
    const asked: unknown[] = [];
    const model = (name: string, variant: string, format: 'gguf' | 'mlx') => ({
      name,
      path: `/models/${name}`,
      base: 'Qwen4-35B-A3B',
      variant,
      format,
    });
    const wired = createDashboardRuntime({
      chat: {
        tempRoots: [],
        root: join(base, 'chat'),
        homeDir: join(base, 'home'),
        secrets: new MemorySecretStore(),
        readEndpoint: async () => ({
          version: 1,
          pid: 1,
          url: 'http://127.0.0.1:1',
          token: 'x',
          models: [
            model('Qwen4-35B-A3B-UD-Q6_K', 'UD-Q6_K', 'gguf'),
            model('qwen4-35b-a3b-nvfp4-mxfp8', 'NVFP4-MXFP8', 'mlx'),
          ],
        }),
      },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      remoteControl: (request) => {
        if (request.action === 'host-api') asked.push(request);
        if (asked.length === 1) return Promise.resolve({ ok: false, status: 503, code: 'E_UNAVAILABLE', message: '' });
        const gpu = { backend: 'cuda', totalMemoryBytes: 128 * 2 ** 30, isUnifiedMemory: true };
        const body = { totalMemBytes: 128 * 2 ** 30, diskFreeBytes: null, platform: 'linux', gpu, engineControl: true };
        return Promise.resolve({ ok: true, status: 200, body });
      },
    });
    const marked = async (): Promise<unknown> => {
      const res = await wired.call({ method: 'GET', path: '/api/chat/state' });
      if (!res.ok) return res;
      const { models, defaultModelId } = res.body as ChatHostState;
      return [defaultModelId, models.filter((m) => m.recommendedBuild === true).map((m) => m.id)];
    };
    try {
      const state = defaultUnavailableRemoteState();
      const active = { ...state.active, mode: 'remote-engine' as const, status: 'connected' as const, hostId: 'spark' };
      wired.setRemoteState({ ...state, available: true, active });
      await vi.waitFor(async () => expect([(await marked()) !== null, asked.length]).toEqual([true, 1]));
      // The computer did not answer. The app does not ask it again at once, but it asks later.
      await marked();
      expect(asked).toHaveLength(1);
      const now = performance.now.bind(performance);
      vi.spyOn(performance, 'now').mockImplementation(() => now() + 60_000);
      await vi.waitFor(
        async () => expect(await marked()).toEqual(['qwen4-35b-a3b-nvfp4-mxfp8', ['qwen4-35b-a3b-nvfp4-mxfp8']]),
        { timeout: 5_000 },
      );
      const question = { action: 'host-api', hostId: 'spark', method: 'GET', path: 'host' };
      expect(asked).toEqual([question, question]);
    } finally {
      vi.restoreAllMocks();
      expect(await withDeadline(wired.close(), 10_000)).not.toBe('HUNG');
    }
  });
});

describe('dashboard runtime — thread split', () => {
  it('answers a transport-thread route while the worker is busy ingesting', async () => {
    const settled: string[] = [];
    const heavy = runtime.call({ method: 'POST', path: '/api/ingest' }).then((res) => {
      settled.push('worker');
      return res;
    });
    const light = runtime.call({ method: 'GET', path: '/api/downloads' }).then((res) => {
      settled.push('main');
      return res;
    });

    const [heavyRes, lightRes] = await Promise.all([heavy, light]);
    expect(lightRes.status).toBe(200);
    expect(heavyRes.status).toBe(200);
    expect(settled).toEqual(['main', 'worker']);
  });

  it('answers a transport-thread route before the worker has even booted', async () => {
    // A cancel click during startup must not wait for the database to open.
    const fresh = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
    });
    try {
      const settled: string[] = [];
      const boot = fresh.call({ method: 'GET', path: '/api/health' }).then(() => settled.push('worker'));
      const cancel = fresh.call({ method: 'DELETE', path: '/api/downloads/ghost' }).then(() => settled.push('main'));
      await Promise.all([boot, cancel]);
      expect(settled).toEqual(['main', 'worker']);
    } finally {
      await fresh.close();
    }
  });
});

// Ownership is data on the route, so it can be asserted as data. A route added
// later lands on the thread its table entry names — this locks WHICH entries name
// the transport thread, since everything else is the worker by construction.
describe('dashboard runtime — route ownership', () => {
  it('keeps exactly the network-owning routes on the transport thread', () => {
    const main = ROUTES.filter((r) => r.thread === 'main').map((r) => `${r.method} /${r.segments.join('/')}`);
    // The transport thread owns local inference jobs and their cached status,
    // downloads and remote catalog updates, plus the async-fs read/write of the
    // shared engine settings file. Model inventory stays on the worker along
    // with the other synchronous filesystem/database operations.
    expect(main).toEqual([
      'GET /api/coding-agents',
      'POST /api/coding-agents',
      'GET /api/catalog/updates',
      'GET /api/host',
      'GET /api/downloads',
      'POST /api/downloads',
      'POST /api/downloads/adopt-plan',
      'POST /api/downloads/locate-plan',
      'DELETE /api/downloads/:id',
      'GET /api/downloads/:id/events',
      'GET /api/runtime/live',
      'POST /api/engine/start',
      'POST /api/engine/stop',
      'GET /api/engine/standby',
      'PUT /api/engine/standby',
      'GET /api/cache/disk-limit',
      'PUT /api/cache/disk-limit',
      'POST /api/sessions/:id/export/check',
      'GET /api/sessions/:id/export/check/:check',
      'DELETE /api/sessions/:id/export/check/:check',
      'GET /api/dictation/models',
      'POST /api/dictation/transcribe',
      'POST /api/dictation',
      'GET /api/chat/state',
      'GET /api/chat/ui',
      'POST /api/chat/conversations',
      'POST /api/chat/conversations/:id/prompt',
      'POST /api/chat/conversations/:id/ui/input',
      'POST /api/chat/conversations/:id/ui/pass',
      'POST /api/chat/conversations/:id/cancel',
      'PATCH /api/chat/conversations/:id/queue/:qid',
      'DELETE /api/chat/conversations/:id/queue/:qid',
      'DELETE /api/chat/conversations/:id/queue',
      'POST /api/chat/conversations/:id/queue/release',
      'POST /api/chat/conversations/:id/queue/:qid/send',
      'POST /api/chat/conversations/:id/compact',
      'GET /api/chat/conversations/:id/context',
      'POST /api/chat/conversations/:id/rewind/plan',
      'POST /api/chat/conversations/:id/rewind',
      'POST /api/chat/conversations/:id/fork',
      'POST /api/chat/conversations/:id/recap',
      'POST /api/chat/conversations/:id/goal',
      'POST /api/chat/conversations/:id/pdf-read',
      'POST /api/chat/conversations/:id/runs/:runId/stop',
      'POST /api/chat/conversations/:id/tasks/:taskId/stop',
      'POST /api/chat/conversations/:id/subagents/:childId/stop',
      'POST /api/chat/conversations/:id/subagents/:childId/message',
      'POST /api/chat/conversations/:id/subagents/:childId/watch',
      'DELETE /api/chat/conversations/:id/subagents/:childId/watch',
      'POST /api/chat/conversations/:id/schedules/:scheduleId/delete',
      'POST /api/chat/conversations/:id/interactions/:iid',
      'GET /api/chat/conversations/:id/never',
      'DELETE /api/chat/conversations/:id/never/:ruleId',
      'POST /api/chat/conversations/:id/permission-mode',
      'POST /api/chat/drafts/:draft/permission-mode',
      'DELETE /api/chat/drafts/:draft/permission-mode',
      'POST /api/chat/pdf-stage',
      'DELETE /api/chat/pdf-stage/:stage',
      'GET /api/chat/work/hooks',
      'GET /api/chat/work/git',
      'GET /api/chat/work/attach-folder',
      'GET /api/chat/work/attach-file',
      'PUT /api/chat/work/uploads/:upload',
      'DELETE /api/chat/work/uploads/:upload',
      'POST /api/chat/work/git/switch',
      'GET /api/chat/work/settings',
      'PUT /api/chat/work/settings',
      'PATCH /api/chat/conversations/:id',
      'DELETE /api/chat/conversations/:id',
      'POST /api/chat/agent',
      'POST /api/chat/engine/unload',
      'GET /api/skills',
      'DELETE /api/skills',
      'GET /api/skills/detail',
      'POST /api/skills/plan',
      'POST /api/skills/install',
      'POST /api/skills/check-updates',
      'POST /api/skills/update',
      'GET /api/skills/marketplaces',
      'POST /api/skills/marketplaces',
      'DELETE /api/skills/plan/:id',
      'DELETE /api/skills/marketplaces/:name',
      'POST /api/skills/marketplaces/:name/refresh',
      'GET /api/providers',
      'PUT /api/providers/selection',
      'PUT /api/providers/:id/key',
      'DELETE /api/providers/:id/key',
      'POST /api/providers/:id/validate',
      'GET /api/gmail',
      'POST /api/gmail/connect',
      'POST /api/gmail/connect/open',
      'POST /api/gmail/connect/cancel',
      'POST /api/gmail/allow-send',
      'PUT /api/gmail/switches',
      'POST /api/gmail/disconnect',
      'GET /api/gmail/conversations/:id/drafts',
      'POST /api/gmail/conversations/:id/drafts/:call/send',
      'POST /api/gmail/conversations/:id/drafts/:call/discard',
      'POST /api/gmail/conversations/:id/drafts/:call/not-sent',
      'GET /api/imessage',
      'POST /api/imessage/permissions/open',
      'POST /api/imessage/permissions/prompt',
      'POST /api/imessage/sync',
      'PUT /api/imessage/switches',
      'PUT /api/imessage/remote-control',
      'GET /api/imessage/chats',
      'GET /api/imessage/conversations/:id/drafts',
      'POST /api/imessage/conversations/:id/drafts/:call/send',
      'POST /api/imessage/conversations/:id/drafts/:call/discard',
      'POST /api/imessage/conversations/:id/drafts/:call/not-sent',
      'GET /api/github/auth',
      'POST /api/github/auth/recheck',
      'PUT /api/github/switches',
      'GET /api/github/refs',
      'GET /api/onepassword',
      'POST /api/onepassword/check',
      'GET /api/onepassword/cli-accounts',
      'GET /api/onepassword/switch',
      'POST /api/onepassword/connect',
      'POST /api/onepassword/connect/cancel',
      'DELETE /api/onepassword/accounts/:id',
      'GET /api/onepassword/book',
      'GET /api/onepassword/book/candidates',
      'POST /api/onepassword/book/usernames',
      'POST /api/onepassword/book',
      'DELETE /api/onepassword/book/:id',
      'PUT /api/onepassword/book/settings',
      'GET /api/onepassword/book/fields',
      'POST /api/onepassword/book/keys',
      'DELETE /api/onepassword/book/keys/:id',
      'POST /api/onepassword/peek/match',
      'POST /api/onepassword/peek/fill',
      'POST /api/onepassword/peek/cancel',
      'POST /api/onepassword/peek/clear',
      'GET /api/onepassword/peek/search',
      'POST /api/onepassword/peek/open-1password',
      'POST /api/onepassword/peek/offer',
      'POST /api/onepassword/peek/save',
      'POST /api/onepassword/peek/update',
      'POST /api/onepassword/peek/make',
      'POST /api/onepassword/peek/not-now',
      'POST /api/onepassword/peek/never',
      'POST /api/onepassword/peek/passkey-seen',
      'POST /api/onepassword/asks/:conversationId/:interactionId',
      'GET /api/systemone/state',
      'POST /api/systemone/run',
      'GET /api/systemone/jobs/:id',
      'POST /api/systemone/jobs/:id/cancel',
      'DELETE /api/systemone/history',
      'POST /api/systemone/unload',
      'GET /api/personal/state',
      'GET /api/personal/settings',
      'PUT /api/personal/settings',
      'POST /api/personal/start',
      'POST /api/personal/power',
      'POST /api/personal/pause',
      'POST /api/personal/resume',
      'POST /api/personal/reset',
      'POST /api/personal/typing',
      'GET /api/personal/today',
      'GET /api/personal/thread',
      'GET /api/personal/thread/:id',
      'DELETE /api/personal/thread/:id',
      'GET /api/personal/search',
      'POST /api/personal/prompt',
      'GET /api/personal/messages',
      'POST /api/personal/messages/read',
      'POST /api/personal/messages/done',
      'GET /api/personal/messages/:id',
      'POST /api/personal/messages/:id/answer',
      'GET /api/personal/jobs',
      'POST /api/personal/jobs',
      'GET /api/personal/jobs/ended',
      'POST /api/personal/jobs/preview',
      'GET /api/personal/jobs/:id',
      'PATCH /api/personal/jobs/:id',
      'DELETE /api/personal/jobs/:id',
      'POST /api/personal/jobs/:id/restore',
      'POST /api/personal/jobs/:id/state',
      'POST /api/personal/jobs/:id/proposal',
      'POST /api/personal/jobs/:id/run',
      'GET /api/personal/runs/:id',
      'POST /api/personal/runs/:id/stop',
      'GET /api/personal/notes',
      'POST /api/personal/notes',
      'PATCH /api/personal/notes/:id',
      'DELETE /api/personal/notes/:id',
      'GET /api/personal/changes',
      'POST /api/personal/changes/:id/undo',
      'POST /api/personal/batches/:id/undo',
      'GET /api/personal/export',
      'GET /api/personal/activity',
      'GET /api/images/state',
      'POST /api/images/run',
      'POST /api/images/jobs/:id/cancel',
      'POST /api/images/failures/:id/retry',
      'DELETE /api/images/failures/:id',
      'GET /api/images/:id/file',
      'DELETE /api/images/:id',
      'DELETE /api/images/families/:id',
      'POST /api/images/:id/reveal',
      'POST /api/images/reveal-folder',
      'POST /api/images/unload',
      'POST /api/images/delete-folders',
      'GET /api/app/whats-new',
      'POST /api/app/whats-new/seen',
      'GET /api/app/update',
      'POST /api/app/update',
      'POST /api/app/reveal',
      'GET /api/remote/state',
      'PUT /api/remote/host',
      'POST /api/remote/host/pair/start',
      'POST /api/remote/host/pair/cancel',
      'POST /api/remote/host/pair/requests/:id/approve',
      'POST /api/remote/host/pair/requests/:id/deny',
      'DELETE /api/remote/host/devices/:id',
      'POST /api/remote/discover',
      'POST /api/remote/pair',
      'POST /api/remote/pair/request',
      'POST /api/remote/pair/request/cancel',
      'POST /api/remote/pair/request/clear',
      'POST /api/remote/hosts/manual',
      'DELETE /api/remote/hosts/:id',
      'GET /api/remote/hosts/:hostId/host',
      'GET /api/remote/hosts/:hostId/models',
      'GET /api/remote/hosts/:hostId/catalog',
      'GET /api/remote/hosts/:hostId/catalog/updates',
      'GET /api/remote/hosts/:hostId/downloads',
      'POST /api/remote/hosts/:hostId/downloads',
      'DELETE /api/remote/hosts/:hostId/downloads/:id',
      'POST /api/remote/hosts/:hostId/engine/start',
      'POST /api/remote/hosts/:hostId/engine/stop',
      'POST /api/remote/connect',
      'GET /api/remote/fs',
      'POST /api/remote/host/cloudflare/set-up',
      'POST /api/remote/host/cloudflare/token',
      'POST /api/remote/host/cloudflare/sign-in',
      'POST /api/remote/host/cloudflare/retry',
      'POST /api/remote/host/cloudflare/pick-account',
      'POST /api/remote/host/cloudflare/cancel',
      'DELETE /api/remote/host/cloudflare',
      'GET /api/remote/host/cloudflare/address',
    ]);
  });

  it('reports the owning thread per request, and none for an unmatched one', () => {
    expect(routeThreadFor('GET', '/api/models')).toBe('worker');
    expect(routeThreadFor('GET', '/api/coding-agents/models')).toBe('worker');
    expect(routeThreadFor('DELETE', '/api/downloads/job-1')).toBe('main');
    // Wrong method on a known path, and an unknown path: no owner, answered
    // wherever the request landed (405/404 needs no context).
    expect(routeThreadFor('PUT', '/api/models')).toBe(null);
    expect(routeThreadFor('GET', '/api/nope')).toBe(null);
  });

  it('refuses to run a route the other thread owns', async () => {
    const mainCtx = { modelsDir, tracesDir, cacheRoot: undefined } as unknown as MainApiContext;
    const workerCtx = { modelsDir, tracesDir, cacheRoot: undefined } as unknown as WorkerApiContext;
    const query = new URLSearchParams();

    const dbOnMain = await dispatchMain(mainCtx, { method: 'GET', pathname: '/api/models', query });
    expect(dbOnMain.status).toBe(500);
    expect(dbOnMain.ok ? '' : dbOnMain.message).toContain('owned by the worker thread');

    const downloadOnWorker = await dispatchWorker(workerCtx, { method: 'GET', pathname: '/api/downloads', query });
    expect(downloadOnWorker.status).toBe(500);
    expect(downloadOnWorker.ok ? '' : downloadOnWorker.message).toContain('owned by the main thread');
  });
});

describe('dashboard runtime — live', () => {
  it('the periodic ingest emits a data event when it wrote records', async () => {
    const liveBase = join(base, 'live');
    const liveTraces = join(liveBase, 'traces');
    mkdirSync(liveTraces, { recursive: true });
    const periodic = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir: liveTraces,
      modelsDir,
      supervisorPath: join(liveBase, 'supervisor.json'),
      ingestIntervalMs: 50,
    });
    try {
      await periodic.ingestNow();
      const events: LiveEvent[] = [];
      const stop = periodic.watchLive((event) => events.push(event));
      writeFileSync(
        join(liveTraces, '2026-11-10-1.jsonl'),
        `${JSON.stringify({ v: 2, traceId: 'live-1', ts: 1, model: 'm', outcome: 'ok' })}\n`,
      );
      const deadline = Date.now() + 5000;
      while (!events.some((e) => e.type === 'data') && Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 20));
      }
      stop();
      const data = events.find((e) => e.type === 'data');
      expect(data).toMatchObject({ type: 'data', traces: true, runtime: false });
    } finally {
      await periodic.close();
    }
  });
});

describe('dashboard runtime — shutdown', () => {
  // `clearInterval` only stops FUTURE rescans. A tick already in flight kept
  // running against the database while `close()` shut it, and the failure was
  // invisible because the ingest catch swallowed "database is not open" into a
  // warning nobody read. `close()` must await the ingest chain instead.
  it('awaits an in-flight ingest before closing the database', async () => {
    // `ingestTraces` has a synchronous body, so ONE queued
    // rescan can finish inside the handful of turns `downloads.shutdown()` costs
    // — a single-ingest assertion would pass even with the await removed. Queue a
    // deep chain instead: it takes far more turns than the rest of the shutdown,
    // so only a `close()` that actually awaits the chain can observe it settled.
    const QUEUED = 40;
    let pending = runtime.ingestNow();
    for (let i = 1; i < QUEUED; i++) pending = runtime.ingestNow();

    let settled = false;
    const tail = pending.then((s) => {
      settled = true;
      return s;
    });
    // Guard the guard: if the chain had already drained, the assertion below
    // would pass for the wrong reason.
    expect(settled).toBe(false);

    await runtime.close();

    expect(settled).toBe(true);
    const summary = await tail;
    // It ran to completion against an OPEN database: no swallowed
    // "database is not open", no worker torn down under it. `files` counts
    // only files read by THIS pass — the first pass indexed them all, so the
    // tail summary legitimately reads 0; the row count itself is checked
    // against a live query below.
    expect(summary.traces.warnings).toEqual([]);
  });

  it('indexed trace rows survive an ingest that ran under a queued chain', async () => {
    for (let i = 0; i < 5; i++) void runtime.ingestNow();
    // Awaiting one more ingestNow drains every segment queued before it.
    await runtime.ingestNow();
    const res = await runtime.call({ method: 'GET', path: '/api/metrics/summary' });
    expect(res.ok).toBe(true);
    const body = res.ok ? (res.body as { totals: { turns: number } }) : null;
    expect(body?.totals.turns).toBe(TRACE_FILE_COUNT);
  });

  // Downloads must drain BEFORE anything else tears down: a shutdown that killed
  // the process mid-write would orphan a partial, potentially multi-GB `.staging`
  // tree, and a job publishing after the database closed would write into a dead
  // handle. The database is the LAST thing to go — and it now goes on another
  // thread, so the witness is the worker's own post-close notification.
  it('drains downloads before it closes the database', async () => {
    const realShutdown = runtime.context.downloads.shutdown.bind(runtime.context.downloads);
    runtime.context.downloads.shutdown = async () => {
      order.push('downloads.shutdown');
      await realShutdown();
    };

    await runtime.close();
    expect(order).toEqual(['downloads.shutdown', 'db-closed']);
  });

  it('is idempotent: a second close (and a drain after close) is a no-op', async () => {
    await runtime.drain();
    await runtime.close();
    await runtime.close();
    await runtime.drain();
    // One database close, not one per call.
    expect(order).toEqual(['db-closed']);
  });
});

// A dead worker must never leave a caller waiting: the control panel UI would show a
// spinner forever and the supervisor's per-RPC timeouts would be the only thing
// that noticed. Every unanswerable call comes back as a failure ENVELOPE.
describe('dashboard runtime — worker death', () => {
  it('settles an in-flight call when the worker dies under it', async () => {
    const crashed = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      workerUrl: new URL('./helpers/crashing-db-worker.ts', import.meta.url),
      onLifecycle: (event) => order.push(event.type),
    });
    try {
      const inFlight = await withDeadline(crashed.call({ method: 'GET', path: '/api/models' }), 10_000);
      expect(inFlight).not.toBe('HUNG');
      const res = inFlight as Exclude<typeof inFlight, 'HUNG'>;
      expect(res.ok).toBe(false);
      expect(res.ok ? '' : res.code).toBe('E_UNAVAILABLE');

      // A call issued after the death goes to the replacement worker (this
      // fixture dies again) and settles typed rather than hanging.
      const after = await withDeadline(crashed.call({ method: 'GET', path: '/api/models' }), 10_000);
      expect(after).not.toBe('HUNG');
      expect((after as Exclude<typeof after, 'HUNG'>).status).toBe(503);

      expect(order).toContain('worker-restarted');
      // A transport-thread route is untouched by the worker's death.
      const downloads = await crashed.call({ method: 'GET', path: '/api/downloads' });
      expect(downloads.status).toBe(200);
    } finally {
      expect(await withDeadline(crashed.close(), 10_000)).not.toBe('HUNG');
    }
  });

  it('rejects an unconfirmed drain and still closes on a bounded timeout', async () => {
    const wedged = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      dbPath: ':memory:',
      tracesDir,
      modelsDir,
      workerUrl: new URL('./helpers/wedged-db-worker.ts', import.meta.url),
      shutdownTimeoutMs: 200,
    });
    // The public drain promise must reject rather than claim the still-live
    // worker reached its ingest fixpoint. This is the exact contract an
    // in-process caller relies on before proceeding with its own shutdown.
    const drained = await withDeadline(
      wedged.drain().then(
        () => 'RESOLVED' as const,
        (error: unknown) => error,
      ),
      1_000,
    );
    expect(drained).not.toBe('HUNG');
    expect(drained).not.toBe('RESOLVED');
    expect(drained).toBeInstanceOf(Error);
    expect((drained as Error).message).toContain('did not confirm drain');
    expect((drained as Error).message).toContain('timed out after 200ms');

    // `close()` reuses that rejected idempotent drain, but must still execute the
    // worker's bounded close/terminate path. Generous cap, far below the point
    // where "it hung" is indistinguishable from "it was slow".
    const close = await withDeadline(
      wedged.close().then(
        () => 'RESOLVED' as const,
        (error: unknown) => error,
      ),
      10_000,
    );
    expect(close).not.toBe('HUNG');
    expect(close).not.toBe('RESOLVED');
    // No cleanup failure: close preserves the original barrier error exactly.
    expect(close).toBe(drained);

    // `DashboardRuntime.close()` must still run the worker's bounded close path
    // after the truthful drain failure. A later worker-owned call therefore
    // fails fast rather than reaching the silent thread or waiting 60 seconds.
    const after = await withDeadline(wedged.call({ method: 'GET', path: '/api/models' }), 1_000);
    expect(after).not.toBe('HUNG');
    expect((after as Exclude<typeof after, 'HUNG'>).status).toBe(503);
  });

  // The other half of "wedged": the thread stays ALIVE and simply never answers,
  // so nothing emits `error` or `exit` and `goDown` never runs. Bounding only the
  // shutdown steps left every ORDINARY request pending forever — the caller's
  // promise never settled, its `pending` entry was never removed, and each one
  // held `worker.ref()`, so a 30s periodic ingest accumulated one leak per tick
  // and kept the process alive on a worker that would never reply.
  //
  // Driven against `startDbWorker` rather than the runtime because the deadline
  // being asserted is the client's, and the runtime does not surface it.
  it('terminates a silent worker before settling an unacknowledged call deadline', async () => {
    const lifecycle: RuntimeLifecycleEvent[] = [];
    const client = startDbWorker({
      workerUrl: new URL('./helpers/wedged-db-worker.ts', import.meta.url),
      shutdownTimeoutMs: 200,
      requestTimeoutMs: 150,
      onLifecycle: (event) => lifecycle.push(event),
      dbPath: ':memory:',
      modelsDir,
      tracesDir,
      runtimeDir: join(base, 'runtime'),
      cacheRoot: undefined,
      prefixCacheRoot: undefined,
      agentHome: join(base, 'agent'),
      chatAgentHome: join(base, 'chat', 'chat-agent'),
      personalAgentHome: join(base, 'chat', 'personal-agent'),
      chatIndexPath: join(base, 'chat', 'conversations.json'),
      scratchFolders: join(base, 'chat', 'scratch-folders.json'),
    });

    try {
      const call = await withDeadline(client.call({ method: 'GET', path: '/api/models' }), 5_000);
      expect(call).not.toBe('HUNG');
      const res = call as Exclude<typeof call, 'HUNG'>;
      expect(res.status).toBe(503);
      expect(res.ok ? '' : res.code).toBe('E_UNAVAILABLE');

      // The periodic rescan is the leak's engine, so it needs the same bound.
      const ingest = await withDeadline(client.ingest(), 5_000);
      expect(ingest).not.toBe('HUNG');
      expect((ingest as Exclude<typeof ingest, 'HUNG'>).traces.warnings).toHaveLength(1);

      // No cancellation acknowledgement and no real response means the worker
      // cannot remain alive after the caller is failed: it could otherwise
      // execute the queued mutation later. It is replaced, not left down.
      expect(lifecycle.find((event) => event.type === 'worker-restarted')).toMatchObject({
        type: 'worker-restarted',
        reason: 'no-ack',
      });
      expect(await withDeadline(client.call({ method: 'GET', path: '/api/models' }), 5_000)).not.toBe('HUNG');
    } finally {
      expect(await withDeadline(client.close(), 10_000)).not.toBe('HUNG');
    }
  });
});

/**
 * A deadline starts cancellation, but the request was posted the moment `send`
 * ran and may be sitting in the worker's message queue. Without an acknowledged
 * retraction, a timed-out `DELETE` answered the UI `503 E_UNAVAILABLE` and then
 * performed the deletion anyway — the user is told nothing happened, retries or
 * gives up, and the model / cache entry is gone regardless.
 *
 * Asserted on the on-disk checkpoint rather than a database row: it is the part
 * of the mutation that outlives the worker, and it is visible from this thread
 * without asking the worker anything.
 */
describe('dashboard database worker — withdrawing an abandoned request', () => {
  const checkpointOf = (id: string): string => join(modelsDir, id);

  function client(requestTimeoutMs: number): ReturnType<typeof startDbWorker> {
    return startDbWorker({
      // The SOURCE entry, not `defaultWorkerUrl()`: the check under test lives
      // in `db-worker.ts`, and a stale `dist` beside it would test nothing.
      workerUrl: new URL('../src/worker/ts-bootstrap.ts', import.meta.url),
      shutdownTimeoutMs: 10_000,
      requestTimeoutMs,
      onLifecycle: (): void => {},
      dbPath: ':memory:',
      modelsDir,
      tracesDir,
      runtimeDir: join(base, 'runtime'),
      cacheRoot: undefined,
      prefixCacheRoot: undefined,
      agentHome: join(base, 'agent'),
      chatAgentHome: join(base, 'chat', 'chat-agent'),
      personalAgentHome: join(base, 'chat', 'personal-agent'),
      chatIndexPath: join(base, 'chat', 'conversations.json'),
      scratchFolders: join(base, 'chat', 'scratch-folders.json'),
    });
  }

  it('does not delete a model whose caller was already told the call failed', async () => {
    const doomed = checkpointOf('rt-0');
    expect(existsSync(doomed)).toBe(true);

    // 20 ms cannot survive worker startup, so the deadline is guaranteed to
    // expire while the request is still queued — the exact window the
    // withdrawal covers.
    const timing = client(20);
    const res = await withDeadline(timing.call({ method: 'DELETE', path: '/api/models/rt-0' }), 10_000);
    expect(res).not.toBe('HUNG');
    const failed = res as Exclude<typeof res, 'HUNG'>;
    expect(failed.status).toBe(503);
    expect(failed.ok ? '' : failed.code).toBe('E_UNAVAILABLE');

    // `close` is posted AFTER the DELETE and the worker answers in order, so
    // once it resolves the DELETE has provably been reached. No sleep, and no
    // way for the assertion below to pass merely by running early.
    await withDeadline(timing.close(), 10_000);
    expect(existsSync(doomed)).toBe(true);
  });

  it('still deletes when the caller waits for the answer', async () => {
    // The control. Without it the test above would pass just as well against a
    // DELETE route that had stopped working altogether.
    const doomed = checkpointOf('rt-1');
    expect(existsSync(doomed)).toBe(true);

    const patient = client(30_000);
    const res = await withDeadline(patient.call({ method: 'DELETE', path: '/api/models/rt-1' }), 10_000);
    expect(res).not.toBe('HUNG');
    expect((res as Exclude<typeof res, 'HUNG'>).status).toBe(200);

    await withDeadline(patient.close(), 10_000);
    expect(existsSync(doomed)).toBe(false);
  });

  it('does not post a pre-aborted call or poison the next worker request id', async () => {
    const spared = checkpointOf('rt-3');
    const control = checkpointOf('rt-4');
    expect(existsSync(spared)).toBe(true);
    expect(existsSync(control)).toBe(true);

    const worker = client(30_000);
    const controller = new AbortController();
    controller.abort();
    const cancelled = await withDeadline(
      worker.call({ method: 'DELETE', path: '/api/models/rt-3' }, controller.signal),
      10_000,
    );
    expect(cancelled).not.toBe('HUNG');
    const failed = cancelled as Exclude<typeof cancelled, 'HUNG'>;
    expect(failed.status).toBe(503);
    expect(failed.ok ? '' : failed.code).toBe('E_UNAVAILABLE');

    // A normal call immediately after the pre-aborted one proves both that the
    // first was never posted and that cancellation did not occupy/corrupt a
    // request id in the worker's ordered protocol.
    const deleted = await withDeadline(worker.call({ method: 'DELETE', path: '/api/models/rt-4' }), 10_000);
    expect(deleted).not.toBe('HUNG');
    expect((deleted as Exclude<typeof deleted, 'HUNG'>).status).toBe(200);

    await withDeadline(worker.close(), 10_000);
    expect(existsSync(spared)).toBe(true);
    expect(existsSync(control)).toBe(false);
  });

  it('returns the real result when the worker sampled just before withdrawal arrived', async () => {
    const target = join(modelsDir, 'late-withdraw-target');
    writeFileSync(target, 'alive');
    const gate = new Int32Array(new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT * 2));
    const controller = new AbortController();

    const worker = startDbWorker({
      workerUrl: new URL('./helpers/late-withdraw-db-worker.ts', import.meta.url),
      // This is only a hang backstop. The explicit abort below is the signal the
      // renderer's 500 ms deadline drives through the RPC host, without making
      // this worker-level race test depend on timer scheduling.
      requestTimeoutMs: 30_000,
      shutdownTimeoutMs: 2_000,
      onLifecycle: (): void => {},
      dbPath: ':memory:',
      modelsDir,
      tracesDir,
      runtimeDir: join(base, 'runtime'),
      cacheRoot: undefined,
      prefixCacheRoot: undefined,
      agentHome: join(base, 'agent'),
      chatAgentHome: join(base, 'chat', 'chat-agent'),
      personalAgentHome: join(base, 'chat', 'personal-agent'),
      chatIndexPath: join(base, 'chat', 'conversations.json'),
      scratchFolders: join(base, 'chat', 'scratch-folders.json'),
    });

    try {
      const result = worker.call({ method: 'DELETE', path: '/race', body: gate.buffer }, controller.signal);
      const waitForGateChange = async (expected: number): Promise<number> => {
        const waiting = Atomics.waitAsync(gate, 0, expected);
        if (waiting.async) await waiting.value;
        return Atomics.load(gate, 0);
      };

      // Causal ordering, not elapsed-time luck:
      //   worker sampled empty → renderer cancellation crosses withdrawal port
      //   → parent releases worker → mutation returns its real result.
      expect(await withDeadline(waitForGateChange(0), 5_000)).toBe(1);
      // Abort dispatch is synchronous in the worker client: by the time this
      // returns, the withdrawal has been posted on the independent port.
      controller.abort();
      expect(await withDeadline(waitForGateChange(1), 5_000)).toBe(2);
      Atomics.store(gate, 1, 1);
      Atomics.notify(gate, 1);

      const settled = await withDeadline(result, 5_000);
      expect(settled).not.toBe('HUNG');
      expect(settled).toEqual({
        ok: true,
        status: 200,
        body: { mutated: true, withdrawalArrivedAfterSample: true },
      });
      expect(existsSync(target)).toBe(false);
    } finally {
      // Always unblock the worker if an assertion above failed while it was at
      // either gate before closing it. Abort first so its evidence loop can reach
      // state 2 even when the assertion failed before the normal abort.
      controller.abort();
      Atomics.store(gate, 1, 1);
      Atomics.notify(gate, 1);
      expect(await withDeadline(worker.close(), 10_000)).not.toBe('HUNG');
    }
  });

  it('does not execute a deletion after the renderer RPC deadline reports failure', async () => {
    const doomed = checkpointOf('rt-2');
    expect(existsSync(doomed)).toBe(true);

    const { port1, port2 } = new MessageChannel();
    port1.unref();
    port2.unref();
    const dispose = serveRuntimeOverPort(runtime, bindEventTargetPort(port2));
    // The call is posted before this zero-delay timer can run, but the timer
    // expires before the fresh worker can finish its boot ingest and reach the
    // queued DELETE. This is the renderer's shorter deadline racing the worker's
    // independent 60 s deadline — the production defect, end to end.
    const renderer = createRpcClient(bindEventTargetPort(port1), { timeoutMs: 0 });

    try {
      const res = await withDeadline(renderer.call({ method: 'DELETE', path: '/api/models/rt-2' }), 10_000);
      expect(res).not.toBe('HUNG');
      const failed = res as Exclude<typeof res, 'HUNG'>;
      expect(failed.status).toBe(503);
      expect(failed.ok ? '' : failed.code).toBe('E_UNAVAILABLE');

      // The failure itself is now the worker's acknowledgement that its exact
      // pre-handler gate skipped the mutation; no event-loop delay or
      // cross-channel ordering assumption is part of the proof.
      expect(existsSync(doomed)).toBe(true);
      await runtime.close();
    } finally {
      renderer.close();
      dispose();
    }
  });

  it('clears in-process worker queue telemetry when a queued call is aborted before dispatch', async () => {
    const worker = startInProcessDbWorker({
      onLifecycle: (): void => {},
      dbPath: ':memory:',
      modelsDir,
      tracesDir,
      runtimeDir: join(base, 'runtime'),
      cacheRoot: undefined,
      prefixCacheRoot: undefined,
      agentHome: join(base, 'agent'),
      chatAgentHome: join(base, 'chat', 'chat-agent'),
      personalAgentHome: join(base, 'chat', 'personal-agent'),
      chatIndexPath: join(base, 'chat', 'conversations.json'),
      scratchFolders: join(base, 'chat', 'scratch-folders.json'),
    });
    try {
      const controller = new AbortController();
      // Queued behind boot ingest; abort immediately before the chain reaches this call.
      const pending = worker.call({ method: 'GET', path: '/api/health', route: 'GET /api/health' }, controller.signal);
      expect(worker.queue()).toMatchObject({ wq: 1, wroute: 'GET /api/health' });
      controller.abort();

      const res = await pending;
      expect(res.ok).toBe(false);
      expect(res.ok ? '' : res.code).toBe('E_UNAVAILABLE');
      expect(worker.queue()).toBeNull();
    } finally {
      await worker.close();
    }
  });
});
