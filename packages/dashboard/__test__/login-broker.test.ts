/**
 * The host endpoint `mlx_logins` asks (`onepassword/login-broker.ts`) over a real Unix socket in a temp folder, and
 * what `AgentLogins` answers through it: a live key is answered, an unknown or revoked key (also one revoked while its
 * call ran) gets `unavailable`, a request past its cap is cut off, a call past its budget is `timed_out`, past the
 * in-flight cap `busy`; the endpoint's path and modes; `list_logins` matching only https sites and loopback, with the
 * switch read at each call. The book is the real `PasswordBookService` on a temp file, filled through a fake helper
 * that answers the P01 reply shapes.
 */

import { existsSync, lstatSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { askLogins } from '../src/chat/logins/broker-client.js';
import {
  askLine,
  FILL_BUDGET_MS,
  LIST_BUDGET_MS,
  LOGINS_REQUEST_MAX,
  replyLine,
  type LoginsAnswer,
  type LoginsRequest,
} from '../src/chat/logins/broker-wire.js';
import type { ChatMode } from '../src/chat/types.js';
import { AgentLogins, LIST_LOGINS_MAX, siteOrigin } from '../src/onepassword/agent-logins.js';
import { PasswordBookService } from '../src/onepassword/book-service.js';
import {
  CALLS_IN_FLIGHT_MAX,
  LoginBroker,
  loginsEndpoint,
  SOCKET_PATH_MAX,
  type LoginBrokerSession,
} from '../src/onepassword/login-broker.js';
import type {
  OnePasswordHelperItem,
  OnePasswordHelperItemInfo,
  OnePasswordHelperRequest,
} from '../src/onepassword/types.js';

const dirs: string[] = [];
const closers: Array<() => Promise<void>> = [];
afterEach(async () => {
  vi.useRealTimers();
  for (const close of closers.splice(0)) await close();
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlxlb-'));
  dirs.push(dir);
  return dir;
}

interface Call {
  session: LoginBrokerSession;
  request: LoginsRequest;
  signal: AbortSignal;
}

async function broker(
  answer: (call: Call) => Promise<LoginsAnswer> = () => Promise.resolve([]),
): Promise<{ broker: LoginBroker; endpoint: string; calls: Call[]; dir: string }> {
  const dir = join(tempDir(), 'logins');
  const calls: Call[] = [];
  const b = new LoginBroker({
    dir,
    answer: (session, request, signal) => {
      const call = { session, request, signal };
      calls.push(call);
      return answer(call);
    },
  });
  closers.push(() => b.close());
  const endpoint = await b.listen();
  if (endpoint === null) throw new Error('no endpoint');
  return { broker: b, endpoint, calls, dir };
}

/** Lets socket I/O run until `check` holds; `vi.waitFor` would move fake clocks. */
async function until(check: () => boolean): Promise<void> {
  for (let i = 0; i < 2_000; i += 1) {
    if (check()) return;
    await new Promise((resolve) => setImmediate(resolve));
  }
  throw new Error('condition never held');
}

/** Writes raw bytes to the endpoint and resolves to what came back before the connection closed. */
function raw(endpoint: string, data: string): Promise<string> {
  return new Promise((resolve) => {
    let out = '';
    const socket = connect(endpoint, () => socket.write(data));
    socket.setEncoding('utf8').on('data', (d: string) => (out += d));
    socket.on('error', () => {});
    socket.on('close', () => resolve(out));
  });
}

const LIST: LoginsRequest = { tool: 'list_logins', site: 'console.example.com' };
const FILL: LoginsRequest = { tool: 'fill_login', id: 'pb_7f3a0000', reason: null };
const ONE = [{ id: 'pb_7f3a0000', title: 'Example Cloud', username: 'alex@example.com' }];

describe('the login broker', () => {
  it('issues a key per session only while listening, and revokes it', async () => {
    const b = new LoginBroker({ dir: join(tempDir(), 'logins'), answer: () => Promise.resolve([]) });
    closers.push(() => b.close());
    expect(b.issue('chat')).toBeNull();
    await b.listen();
    const chat = b.issue('chat')!;
    const work = b.issue('work')!;
    expect(chat).toHaveLength(64);
    expect(chat).not.toBe(work);
    expect(b.liveKeys().sort()).toEqual([chat, work].sort());
    b.revoke(chat);
    expect(b.liveKeys()).toEqual([work]);
    b.revoke(null);
    const again = b.issue('chat')!;
    b.revokeWhere((mode: ChatMode) => mode === 'work');
    expect(b.liveKeys()).toEqual([again]);
    await b.close();
    expect(b.liveKeys()).toEqual([]);
    expect(b.issue('chat')).toBeNull();
  });

  it('answers a live key with its session, and an unknown, revoked or unreadable ask with unavailable', async () => {
    const { broker: b, endpoint, calls } = await broker(() => Promise.resolve(ONE));
    const key = b.issue('work')!;
    expect(await askLogins({ endpoint, key }, LIST)).toEqual(ONE);
    expect(calls.map((c) => [c.session.mode, c.request])).toEqual([['work', LIST]]);
    expect(await askLogins({ endpoint, key: 'b'.repeat(64) }, LIST)).toEqual({ ok: false, reason: 'unavailable' });
    b.revoke(key);
    expect(await askLogins({ endpoint, key }, LIST)).toEqual({ ok: false, reason: 'unavailable' });
    const live = b.issue('chat')!;
    expect(await raw(endpoint, `${JSON.stringify({ v: 1, key: live, request: { ...LIST, extra: 1 } })}\n`)).toBe(
      replyLine({ ok: false, reason: 'unavailable' }),
    );
    expect(calls).toHaveLength(1);
  });

  it('checks the key again after the answer: a key revoked while its call ran gets nothing it asked for', async () => {
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => (release = resolve));
    const {
      broker: b,
      endpoint,
      calls,
    } = await broker(async () => {
      await held;
      return ONE;
    });
    const key = b.issue('chat')!;
    const asked = askLogins({ endpoint, key }, LIST);
    await vi.waitFor(() => expect(calls).toHaveLength(1));
    b.revoke(key);
    release();
    expect(await asked).toEqual({ ok: false, reason: 'unavailable' });
  });

  it('answers a failing answer with unavailable and never its text', async () => {
    const { broker: b, endpoint } = await broker(() => Promise.reject(new Error('S3CRET from the helper')));
    const key = b.issue('chat')!;
    const out = await raw(endpoint, askLine(key, FILL));
    expect(out).toBe(replyLine({ ok: false, reason: 'unavailable' }));
    expect(out).not.toContain('S3CRET');
  });

  it('writes only the keys of the answer shape, so nothing else an answer carries reaches the server', async () => {
    const leaky = [{ ...ONE[0]!, password: 'S3CRET' }] as unknown as LoginsAnswer;
    const { broker: b, endpoint } = await broker(() => Promise.resolve(leaky));
    const out = await raw(endpoint, askLine(b.issue('chat')!, LIST));
    expect(out).not.toContain('S3CRET');
    expect(JSON.parse(out)).toEqual({ answer: ONE });
  });

  it('cuts off a request past its cap without an answer', async () => {
    const { broker: b, endpoint, calls } = await broker();
    const key = b.issue('chat')!;
    const big = askLine(key, { tool: 'list_logins', site: 'x'.repeat(LOGINS_REQUEST_MAX) });
    expect(await raw(endpoint, big)).toBe('');
    expect(calls).toHaveLength(0);
  });

  it('answers timed_out at the call budget and aborts the call; a fill has the longer budget', async () => {
    const { broker: b, endpoint, calls } = await broker(() => new Promise<LoginsAnswer>(() => {}));
    const key = b.issue('chat')!;
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const list = askLogins({ endpoint, key }, LIST);
    const fill = askLogins({ endpoint, key }, FILL);
    await until(() => calls.length === 2);
    await vi.advanceTimersByTimeAsync(LIST_BUDGET_MS - 1);
    expect(calls.map((c) => c.signal.aborted)).toEqual([false, false]);
    await vi.advanceTimersByTimeAsync(1);
    expect(await list).toEqual({ ok: false, reason: 'timed_out' });
    expect(calls.find((c) => c.request.tool === 'list_logins')!.signal.aborted).toBe(true);
    expect(calls.find((c) => c.request.tool === 'fill_login')!.signal.aborted).toBe(false);
    await vi.advanceTimersByTimeAsync(FILL_BUDGET_MS - LIST_BUDGET_MS);
    expect(await fill).toEqual({ ok: false, reason: 'timed_out' });
    expect(calls.every((c) => c.signal.aborted)).toBe(true);
  });

  it('answers busy past the calls in flight', async () => {
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => (release = resolve));
    const {
      broker: b,
      endpoint,
      calls,
    } = await broker(async () => {
      await held;
      return [];
    });
    const key = b.issue('chat')!;
    const pending = Array.from({ length: CALLS_IN_FLIGHT_MAX }, () => askLogins({ endpoint, key }, LIST));
    await vi.waitFor(() => expect(calls).toHaveLength(CALLS_IN_FLIGHT_MAX));
    expect(await askLogins({ endpoint, key }, LIST)).toEqual({ ok: false, reason: 'busy' });
    release();
    expect(await Promise.all(pending)).toEqual(Array(CALLS_IN_FLIGHT_MAX).fill([]));
  });

  it("aborts a revoked key's running calls, and no other key's; the client of each aborted call gets nothing", async () => {
    const {
      broker: b,
      endpoint,
      calls,
    } = await broker(
      (call) => new Promise<LoginsAnswer>((resolve) => call.signal.addEventListener('abort', () => resolve(ONE))),
    );
    const chat = b.issue('chat')!;
    const work = b.issue('work')!;
    const first = askLogins({ endpoint, key: chat }, FILL);
    const second = askLogins({ endpoint, key: chat }, FILL);
    void askLogins({ endpoint, key: work }, FILL);
    await vi.waitFor(() => expect(calls).toHaveLength(3));
    b.revoke(chat);
    expect(calls.map((call) => call.signal.aborted)).toEqual([true, true, false]);
    expect(await first).toEqual({ ok: false, reason: 'unavailable' });
    expect(await second).toEqual({ ok: false, reason: 'unavailable' });
    b.revokeWhere((mode: ChatMode) => mode === 'work');
    expect(calls[2]!.signal.aborted).toBe(true);
  });

  it('a client gone mid-call aborts it, and close ends every call', async () => {
    const { broker: b, endpoint, calls } = await broker(() => new Promise<LoginsAnswer>(() => {}));
    const key = b.issue('chat')!;
    const asked = askLogins({ endpoint, key }, FILL);
    await vi.waitFor(() => expect(calls).toHaveLength(1));
    await b.close();
    expect(calls[0]!.signal.aborted).toBe(true);
    expect(await asked).toEqual({ ok: false, reason: 'unavailable' });
    expect(existsSync(endpoint)).toBe(false);
  });

  it('keeps its socket 0600 in a 0700 folder, a named pipe on Windows, and a temp folder past sun_path', async () => {
    const { endpoint, dir } = await broker();
    expect(lstatSync(dir).mode & 0o777).toBe(0o700);
    expect(lstatSync(endpoint).mode & 0o777).toBe(0o600);
    expect(loginsEndpoint('/any', 'abcd', 'win32')).toBe('\\\\.\\pipe\\mlx-logins-abcd');
    expect(loginsEndpoint('/r', 'abcd', 'darwin')).toBe('/r/l-abcd.sock');
    expect(loginsEndpoint(`/${'d'.repeat(SOCKET_PATH_MAX)}`, 'abcd', 'darwin')).toBeNull();
    const deep = join(tempDir(), 'd'.repeat(90));
    mkdirSync(deep);
    const far = new LoginBroker({ dir: deep, answer: () => Promise.resolve([]) });
    closers.push(() => far.close());
    const path = (await far.listen())!;
    expect(path.startsWith(deep)).toBe(false);
    expect(Buffer.byteLength(path)).toBeLessThanOrEqual(SOCKET_PATH_MAX);
    expect(await askLogins({ endpoint: path, key: far.issue('chat')! }, LIST)).toEqual([]);
  });
});

type Site = OnePasswordHelperItem['websites'][number];

function item(itemId: string, title: string, websites: Site[]): OnePasswordHelperItemInfo {
  return {
    vaultId: 'v1',
    itemId,
    title,
    category: 'login',
    websites,
    username: `${itemId}@example.com`,
    methods: { password: true, otp: false },
    fields: [],
  };
}

const ITEMS: OnePasswordHelperItemInfo[] = [
  item('cloud', 'Example Cloud', [{ url: 'https://console.example.com', autofill: 'exact' }]),
  item('dev', 'Dev server', [{ url: 'http://localhost:3000', autofill: 'exact' }]),
  item('legacy', 'Legacy', [{ url: 'http://old.example.org', autofill: 'anywhere' }]),
  item('wiki', 'Wiki', [{ url: 'example.net', autofill: 'anywhere' }]),
];

/** The real book on a temp file, with logins added through a fake helper that answers the P01 reply shapes. */
async function book(itemIds: readonly string[] = ITEMS.map((i) => i.itemId)): Promise<PasswordBookService> {
  const control = (request: OnePasswordHelperRequest): Promise<unknown> => {
    if (request.op === 'vaults')
      return Promise.resolve({ kind: 'vaults', vaults: [{ id: 'v1', title: 'Personal', personal: true }] });
    if (request.op === 'describe') {
      const found = ITEMS.find((i) => i.itemId === request.itemId);
      return Promise.resolve(found === undefined ? { kind: 'code', code: 'not-found' } : { kind: 'item', item: found });
    }
    return Promise.resolve({ kind: 'code', code: 'failed' });
  };
  const service = new PasswordBookService({
    storePath: join(tempDir(), 'chat', 'password-book.json'),
    control,
    accounts: () => Promise.resolve([{ id: 'Personal', label: 'Personal' }]),
  });
  await service.add({ account: 'Personal', picks: itemIds.map((itemId) => ({ vaultId: 'v1', itemId })) });
  return service;
}

async function agentLogins(service: PasswordBookService): Promise<{ logins: AgentLogins; endpoint: string }> {
  const logins = new AgentLogins({ book: service, brokerDir: join(tempDir(), 'logins') });
  closers.push(() => logins.close());
  await logins.fresh();
  return { logins, endpoint: logins.endpoint };
}

const titlesOf = (answer: LoginsAnswer): string[] =>
  Array.isArray(answer) ? answer.map((l) => l.title) : [`!${answer.ok ? 'ok' : answer.reason}`];

describe('AgentLogins', () => {
  it('serves only while "Agents can ask to sign in" was on at the last fresh, and reads the switch at each call', async () => {
    const service = await book();
    const { logins, endpoint } = await agentLogins(service);
    expect(endpoint).not.toBe('');
    expect(logins.serves()).toBe(false);
    expect(logins.issueKey('chat')).toBeNull();
    await service.settings({ agents: true });
    await logins.fresh();
    expect(logins.serves()).toBe(true);
    const key = logins.issueKey('chat')!;
    expect(logins.secretNeedles()).toEqual([key]);
    expect(titlesOf(await askLogins({ endpoint, key }, LIST))).toEqual(['Example Cloud']);
    await service.settings({ agents: false });
    expect(await askLogins({ endpoint, key }, LIST)).toEqual({ ok: false, reason: 'agents_off' });
    expect(await askLogins({ endpoint, key }, FILL)).toEqual({ ok: false, reason: 'agents_off' });
    await service.settings({ agents: true });
    expect(await askLogins({ endpoint, key }, FILL)).toEqual({ ok: false, reason: 'not_in_book' });
    // A book login gets past the switch and the book; with no Peek and no card to ask, the fill is unavailable.
    const id = (await service.state()).logins[0]!.id;
    expect(await askLogins({ endpoint, key }, { ...FILL, id })).toEqual({ ok: false, reason: 'unavailable' });
    logins.revokeKey(key);
    expect(logins.secretNeedles()).toEqual([]);
  });

  it('tells the Chat service each time "Agents can ask to sign in" flips, and at no other settings change', async () => {
    const service = await book();
    const { logins } = await agentLogins(service);
    let served = 0;
    logins.attach({ servedChanged: () => (served += 1) });
    await service.settings({ agents: true });
    expect(served).toBe(1);
    await service.settings({ agents: true });
    await service.settings({ peek: true });
    expect(served).toBe(1);
    await service.settings({ peek: false, agents: false });
    expect(served).toBe(2);
  });

  it('lists matching book logins for https sites and loopback only, with ids, titles and usernames', async () => {
    const service = await book();
    await service.settings({ agents: true });
    const { logins, endpoint } = await agentLogins(service);
    const key = logins.issueKey('work')!;
    const list = async (site: string): Promise<string[]> =>
      titlesOf(await askLogins({ endpoint, key }, { tool: 'list_logins', site }));
    expect(await list('console.example.com')).toEqual(['Example Cloud']);
    expect(await list('https://console.example.com')).toEqual(['Example Cloud']);
    expect(await list('https://console.example.com/login?next=/home')).toEqual(['Example Cloud']);
    expect(await list('http://console.example.com')).toEqual([]);
    expect(await list('eu.example.com')).toEqual([]);
    expect(await list('http://localhost:3000')).toEqual(['Dev server']);
    expect(await list('localhost:3000')).toEqual([]);
    expect(await list('http://localhost:3001')).toEqual([]);
    expect(await list('old.example.org')).toEqual([]);
    expect(await list('http://old.example.org')).toEqual([]);
    expect(await list('docs.example.net')).toEqual(['Wiki']);
    expect(await list('ftp://example.net')).toEqual([]);
    expect(await list('not a host')).toEqual([]);
    const answer = await askLogins({ endpoint, key }, LIST);
    const cloud = (await service.state()).logins.find((l) => l.title === 'Example Cloud')!;
    expect(answer).toEqual([{ id: cloud.id, title: 'Example Cloud', username: 'cloud@example.com' }]);
    expect(JSON.stringify(answer)).not.toContain('v1');
  });

  it('names at most LIST_LOGINS_MAX logins', async () => {
    const many = Array.from({ length: LIST_LOGINS_MAX + 5 }, (_, i) =>
      item(`i${i}`, `Login ${i}`, [{ url: 'https://console.example.com', autofill: 'exact' }]),
    );
    ITEMS.push(...many);
    try {
      const service = await book(many.map((m) => m.itemId));
      await service.settings({ agents: true });
      const { logins, endpoint } = await agentLogins(service);
      const answer = await askLogins({ endpoint, key: logins.issueKey('chat')! }, LIST);
      expect(Array.isArray(answer) && answer.length).toBe(LIST_LOGINS_MAX);
    } finally {
      ITEMS.splice(ITEMS.length - many.length);
    }
  });

  it('reads the site the model gave as an origin', () => {
    expect(siteOrigin('console.example.com')).toBe('https://console.example.com');
    expect(siteOrigin('https://console.example.com/login')).toBe('https://console.example.com');
    expect(siteOrigin('localhost:3000')).toBe('https://localhost:3000');
    expect(siteOrigin('http://127.0.0.1:8080/x')).toBe('http://127.0.0.1:8080');
    expect(siteOrigin('ftp://x.com')).toBeNull();
    expect(siteOrigin('a b')).toBeNull();
  });

  it('serves nothing once closed, and its socket is gone', async () => {
    const service = await book([]);
    await service.settings({ agents: true });
    const { logins, endpoint } = await agentLogins(service);
    expect(logins.serves()).toBe(true);
    await logins.close();
    expect(logins.serves()).toBe(false);
    expect(logins.issueKey('chat')).toBeNull();
    expect(existsSync(endpoint)).toBe(false);
  });
});
