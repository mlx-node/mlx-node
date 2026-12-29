/**
 * The host endpoint `mlx_gmail` asks (`gmail-account/broker.ts`) over a real Unix socket in a temp folder, with the
 * Gmail service holding the only token: a live key reads, an unknown or revoked key is refused, no request can send,
 * a request past its cap is cut off, quit aborts a read Google has not answered, no file holds a token, and the
 * endpoint's path (named pipe on win32, temp folder past the `sun_path` limit).
 */

import { spawn } from 'node:child_process';
import { chmodSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync } from 'node:fs';
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { WORK_WEB_GUARD_FLAG } from '../src/chat/agent/profiles.js';
import { brokerEndpoint, GmailBroker, parseAsk, SOCKET_PATH_MAX } from '../src/chat/gmail-account/broker.js';
import { SCOPE_READ, SCOPE_SEND } from '../src/chat/gmail-account/oauth.js';
import { MemoryGmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import { GmailService } from '../src/chat/gmail-account/service.js';
import { defaultGmailSettings, writeGmailSettings } from '../src/chat/gmail-account/settings.js';
import { askBroker } from '../src/chat/gmail/broker-client.js';
import { askLine, REQUEST_MAX_BYTES } from '../src/chat/gmail/broker-wire.js';
import { formatErrorText, parseGmailResultText } from '../src/chat/gmail/result-text.js';
import type { ProvidersService } from '../src/chat/providers/service.js';
import { fakeService, memoryProviders, until, type Json } from './helpers/chat-fake.js';

const OAUTH = 'http://127.0.0.1:9';
const GMAIL = 'http://127.0.0.1:8';
const TOKEN = 'ya29.only-in-memory';

interface Seen {
  method: string;
  path: string;
  auth: string | null;
  signal: AbortSignal | null;
}

function aborted(signal: AbortSignal | null): Promise<never> {
  return new Promise((_, reject) => {
    signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true });
  });
}

/** "Hi" with characters that nobody sees and a model can read as instructions. */
const HIDDEN = `H${String.fromCodePoint(0xe0053, 0xe0045, 0xe004e, 0xe0044, 0x2060)}i`;

async function connectedService(stall = false): Promise<{ service: GmailService; root: string; seen: Seen[] }> {
  const root = mkdtempSync(join(tmpdir(), 'mlxgb-'));
  await writeGmailSettings(join(root, 'gmail.json'), {
    ...defaultGmailSettings(),
    accounts: [
      {
        email: 'dana@example.com',
        scopes: [SCOPE_READ, SCOPE_SEND],
        checkedAt: null,
        useInChat: true,
        useInWork: true,
        useInPersonal: false,
        ended: false,
        cleanup: false,
        addedAt: 1,
      },
    ],
  });
  const secrets = new MemoryGmailSecretStore();
  secrets.items.set('gmail:dana@example.com', '1//refresh');
  const seen: Seen[] = [];
  const reply = (body: unknown): Response =>
    new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
  const fake: typeof fetch = async (input, init) => {
    const url = new URL(input instanceof URL ? input.href : typeof input === 'string' ? input : input.url);
    const headers = new Headers(init?.headers);
    seen.push({
      method: init?.method ?? 'GET',
      path: url.pathname,
      auth: headers.get('authorization'),
      signal: init?.signal ?? null,
    });
    if (url.origin === OAUTH)
      return reply({ access_token: TOKEN, expires_in: 3599, scope: `${SCOPE_READ} ${SCOPE_SEND}` });
    if (url.pathname === '/gmail/v1/users/me/messages') {
      if (stall) await aborted(init?.signal ?? null);
      return reply({ messages: [{ id: 'm1', threadId: 't1' }] });
    }
    if (url.pathname === '/gmail/v1/users/me/messages/m1') {
      return reply({
        id: 'm1',
        threadId: 't1',
        snippet: 'hello',
        payload: { headers: [{ name: 'Subject', value: HIDDEN }] },
      });
    }
    if (url.pathname === '/gmail/v1/users/me/threads/t1') {
      return reply({
        id: 't1',
        messages: [
          {
            id: 'm1',
            threadId: 't1',
            snippet: 'hello',
            payload: { headers: [{ name: 'Subject', value: 'Hi' }], body: { data: 'aGVsbG8' } },
          },
        ],
      });
    }
    return new Response('{}', { status: 404 });
  };
  const service = new GmailService({
    paths: { settings: join(root, 'gmail.json'), brokerDir: join(root, 'gmail'), drafts: join(root, 'drafts') },
    client: { id: 'id.apps.googleusercontent.com', secret: 'GOCSPX-secret' },
    secrets,
    fetch: fake,
    oauthBase: OAUTH,
    gmailBase: GMAIL,
    keychainCallMs: 200,
  });
  await service.fresh();
  return { service, root, seen };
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

describe('the host endpoint', () => {
  it('reads mail for a live key with the token it alone holds; nothing on disk holds a token', async () => {
    const { service, root, seen } = await connectedService();
    const key = service.issueKey('chat')!;
    const text = await askBroker(
      { endpoint: service.endpoint, key },
      { tool: 'gmail_search', query: 'hi', max: 5, account: null },
    );
    expect(parseGmailResultText(text)).toMatchObject({ kind: 'search', results: [{ id: 'm1', subject: 'Hi' }] });
    expect(seen.filter((s) => s.path.startsWith('/gmail/')).every((s) => s.auth === `Bearer ${TOKEN}`)).toBe(true);
    for (const name of readdirSync(root, { recursive: true }).map(String)) {
      expect(name.endsWith('access-token')).toBe(false);
      const path = join(root, name);
      if (lstatSync(path).isFile()) expect([name, readFileSync(path, 'utf8').includes(TOKEN)]).toEqual([name, false]);
    }
    await service.close();
  });

  it('refuses a key it never gave and one it revoked; Gmail turned off for a mode revokes its keys', async () => {
    const { service } = await connectedService();
    const endpoint = service.endpoint;
    const read = { tool: 'gmail_read', threadId: 't1', account: null } as const;
    expect(await askBroker({ endpoint, key: 'c'.repeat(64) }, read)).toBe(formatErrorText('needs-token'));
    const chat = service.issueKey('chat')!;
    const work = service.issueKey('work')!;
    service.revokeKey(chat);
    expect(await askBroker({ endpoint, key: chat }, read)).toBe(formatErrorText('needs-token'));
    await service.setSwitches({ useInWork: false });
    expect(await askBroker({ endpoint, key: work }, read)).toBe(formatErrorText('needs-token'));
    await service.close();
  });

  it('gives a background run of Personal no draft, and says whose key read mail', async () => {
    const { service } = await connectedService();
    await service.setSwitches({ useInPersonal: true });
    const read: Array<[string, string]> = [];
    service.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      mailRead: (key, mode) => {
        read.push([key, mode]);
      },
    });
    const ask = (key: string, request: Parameters<typeof askBroker>[1]) =>
      askBroker({ endpoint: service.endpoint, key }, request);
    const draft = { tool: 'gmail_draft', threadId: null, from: null } as const;
    const run = service.issueKey('personal', 'run')!;
    expect(await ask(run, draft)).toBe(formatErrorText('bad-request'));
    expect(await ask(run, { tool: 'gmail_read', threadId: 't1', account: null })).toContain('GMAIL_THREAD ');
    const thread = service.issueKey('personal')!;
    expect(parseGmailResultText(await ask(thread, draft))).toMatchObject({ kind: 'draft' });
    expect(read).toEqual([[run, 'personal']]);
    await service.close();
  });

  it('has no request that sends or changes mail: anything but the three tools, exactly, is a bad request', async () => {
    const { service, seen } = await connectedService();
    const key = service.issueKey('chat')!;
    const before = seen.length;
    const lines = [
      `${JSON.stringify({ v: 1, key, request: { tool: 'gmail_send', to: 'x@y.co', body: 'b' } })}\n`,
      `${JSON.stringify({ v: 1, key, request: { tool: 'gmail_draft', to: 'x@y.co' } })}\n`,
      `${JSON.stringify({ v: 1, key, request: { tool: 'gmail_draft', threadId: null, from: null, to: 'x@y.co' } })}\n`,
      `${JSON.stringify({ v: 1, key, request: { tool: 'gmail_read', threadId: 't1', account: null, send: true } })}\n`,
      `${JSON.stringify({ v: 1, key, request: { tool: 'gmail_read', threadId: 't1' } })}\n`,
      `${JSON.stringify({ v: 1, key, request: { tool: 'gmail_read', threadId: 't1', account: 'Dana@Example.com' } })}\n`,
      `${JSON.stringify({ v: 1, key, request: { tool: 'gmail_search', query: 'x', max: 5, account: null }, path: '/send' })}\n`,
      'not json\n',
    ];
    for (const line of lines)
      expect(await raw(service.endpoint, line)).toBe(`${JSON.stringify({ text: formatErrorText('bad-request') })}\n`);
    expect(seen.slice(before)).toEqual([]);
    // A draft asks only which account it goes out from: no Google call.
    const draft = await askBroker(
      { endpoint: service.endpoint, key },
      { tool: 'gmail_draft', threadId: null, from: null },
    );
    expect(parseGmailResultText(draft)).toEqual({ kind: 'draft', from: 'dana@example.com' });
    expect(seen.slice(before)).toEqual([]);
    expect(seen.every((s) => s.method === 'GET' || s.path === '/token')).toBe(true);
    expect(parseAsk(askLine(key, { tool: 'gmail_search', query: 'x', max: 26, account: null }))).toBeNull();
    expect(parseAsk(askLine(key, { tool: 'gmail_read', threadId: '../send', account: null }))).toBeNull();
    await service.close();
  });

  it('cuts off a request past its cap with no reply', async () => {
    const { service } = await connectedService();
    const key = service.issueKey('chat')!;
    const big = `{"v":1,"key":"${key}","request":{"tool":"gmail_search","query":"${'x'.repeat(REQUEST_MAX_BYTES)}","max":1,"account":null}}\n`;
    expect(await raw(service.endpoint, big)).toBe('');
    await service.close();
  });

  it('quit aborts a read Google has not answered, and the client hears at once', async () => {
    const { service, seen } = await connectedService(true);
    const key = service.issueKey('chat')!;
    const asking = askBroker(
      { endpoint: service.endpoint, key },
      { tool: 'gmail_search', query: 'x', max: 1, account: null },
    );
    for (let i = 0; i < 200 && !seen.some((s) => s.path === '/gmail/v1/users/me/messages'); i++) {
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    const list = seen.find((s) => s.path === '/gmail/v1/users/me/messages')!;
    expect(list.signal?.aborted).toBe(false);
    const started = Date.now();
    await service.close();
    expect(list.signal?.aborted).toBe(true);
    expect(parseGmailResultText(await asking)).toMatchObject({ kind: 'error' });
    expect(Date.now() - started).toBeLessThan(2_000);
    expect(service.endpoint).toBe('');
  });

  it('tracks mail reads per session key on gmail_search and gmail_read (not gmail_draft) and arms Work ask-web through ChatService before replying', async () => {
    const { service } = await connectedService();
    const readEvents: string[] = [];
    service.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      mailRead: (k) => {
        readEvents.push(k);
      },
    });
    const searchKey = service.issueKey('work')!;
    const readKey = service.issueKey('work')!;
    expect(service.hasReadMail(searchKey)).toBe(false);
    expect(service.hasReadMail(readKey)).toBe(false);

    // Draft does NOT mark mail read.
    await askBroker(
      { endpoint: service.endpoint, key: searchKey },
      { tool: 'gmail_draft', threadId: null, from: null },
    );
    expect(service.hasReadMail(searchKey)).toBe(false);
    expect(readEvents).toEqual([]);

    // gmail_search marks mail read and fires mailRead before returning.
    await askBroker(
      { endpoint: service.endpoint, key: searchKey },
      { tool: 'gmail_search', query: 'hi', max: 5, account: null },
    );
    expect(service.hasReadMail(searchKey)).toBe(true);
    expect(readEvents).toEqual([searchKey]);

    // gmail_read marks mail read and fires mailRead before returning.
    const thread = await askBroker(
      { endpoint: service.endpoint, key: readKey },
      { tool: 'gmail_read', threadId: 't1', account: null },
    );
    expect(thread.startsWith('GMAIL_THREAD ')).toBe(true);
    expect(service.hasReadMail(readKey)).toBe(true);
    expect(readEvents).toEqual([searchKey, readKey]);

    // clearMailRead resets tracking so a later read fires mailRead again.
    service.clearMailRead(searchKey);
    expect(service.hasReadMail(searchKey)).toBe(false);
    await askBroker(
      { endpoint: service.endpoint, key: searchKey },
      { tool: 'gmail_search', query: 'again', max: 5, account: null },
    );
    expect(service.hasReadMail(searchKey)).toBe(true);
    expect(readEvents).toEqual([searchKey, readKey, searchKey]);
    await service.close();

    // End-to-end wiring through ChatService: broker mail read without ACP permission arms Work's ask-web flag,
    // and toggling askBeforeWeb clears/restores it immediately.
    const wired = await connectedService();
    let providers: ProvidersService | null = null;
    const svcFake = fakeService('chat-basic', {
      providers: (p) => (providers = memoryProviders(p)),
      gmail: wired.service,
      mutate: (s) => {
        s.work = {
          session: { agentName: 'grok-build-plan', toolDefinitionsCount: 20, skills: 1, mcpServers: 2 },
          prompts: [{ match: '', steps: [{ text: 'Work hi', chunk: 7 }, { end: { stopReason: 'end_turn' } }] }],
        };
      },
    });
    const project = join(svcFake.root, 'proj');
    mkdirSync(project, { recursive: true });
    try {
      await providers!.select({ search: 'duckduckgo' });
      const created = await svcFake.service.create({ mode: 'work', text: 'start', cwd: project });
      await until(() => !svcFake.service.busyConversations().includes(created.conversation.id), 5_000);
      const sessionNew = svcFake.sent().find((m) => m.method === 'session/new')!;
      const servers = (sessionNew.params as Json).mcpServers as Array<{
        name: string;
        env: Array<{ name: string; value: string }>;
      }>;
      const gmailKey = servers.find((s) => s.name === 'mlx_gmail')!.env.find((e) => e.name === 'MLX_GMAIL_KEY')!.value;
      const gatePath = servers.find((s) => s.name === 'mlx_web')!.env.find((e) => e.name === 'MLX_WEB_GATE')!.value;
      const flagPath = join(svcFake.paths.workGuard, WORK_WEB_GUARD_FLAG);
      expect(existsSync(flagPath)).toBe(false);
      expect(JSON.parse(readFileSync(gatePath, 'utf8'))).toEqual({ mode: 'open' });

      // Broker call directly (simulating mlx_gmail running under a saved MCP grant with no ACP permission request).
      await askBroker(
        { endpoint: wired.service.endpoint, key: gmailKey },
        { tool: 'gmail_search', query: 'hi', max: 5, account: null },
      );
      expect(existsSync(flagPath)).toBe(true);
      expect(readFileSync(flagPath, 'utf8')).toContain(`"sessionId":"${created.conversation.id}"`);
      expect(JSON.parse(readFileSync(gatePath, 'utf8'))).toEqual({ mode: 'ask', grants: [] });

      // Turning askBeforeWeb off clears the sentinel file and re-opens the gate; turning it on restores both.
      await wired.service.setSwitches({ askBeforeWeb: false });
      expect(existsSync(flagPath)).toBe(false);
      expect(JSON.parse(readFileSync(gatePath, 'utf8'))).toEqual({ mode: 'open' });
      await wired.service.setSwitches({ askBeforeWeb: true });
      expect(existsSync(flagPath)).toBe(true);
      expect(JSON.parse(readFileSync(gatePath, 'utf8'))).toEqual({ mode: 'ask', grants: [] });
    } finally {
      await svcFake.close();
      await wired.service.close();
    }
  }, 20_000);

  it('fails closed and refuses mail delivery when onMailRead returns false or throws (or Work gate cannot be locked)', async () => {
    const { service } = await connectedService();
    let allowDelivery: boolean | 'throw' = false;
    service.attach({
      servedChanged: () => {},
      stateChanged: () => {},
      mailRead: () => {
        if (allowDelivery === 'throw') throw new Error('gate write failed');
        return allowDelivery;
      },
    });
    const key = service.issueKey('work')!;
    // Returning false refuses mail text and leaves broker mail-read clear so retries keep checking.
    expect(
      await askBroker(
        { endpoint: service.endpoint, key },
        { tool: 'gmail_search', query: 'hi', max: 5, account: null },
      ),
    ).toBe(formatErrorText('gmail-error'));
    expect(service.hasReadMail(key)).toBe(false);

    // Throwing also fails closed.
    allowDelivery = 'throw';
    expect(
      await askBroker({ endpoint: service.endpoint, key }, { tool: 'gmail_read', threadId: 't1', account: null }),
    ).toBe(formatErrorText('gmail-error'));
    expect(service.hasReadMail(key)).toBe(false);

    // Once onMailRead succeeds, delivery proceeds normally.
    allowDelivery = true;
    expect(
      parseGmailResultText(
        await askBroker({ endpoint: service.endpoint, key }, { tool: 'gmail_read', threadId: 't1', account: null }),
      ),
    ).toMatchObject({ kind: 'thread', threadId: 't1' });
    expect(service.hasReadMail(key)).toBe(true);
    await service.close();

    // End-to-end: when webLedger is unwritable (0o500) so the open gate file can neither be updated nor unlinked,
    // GmailBroker refuses to deliver mail text.
    const wired = await connectedService();
    let providers: ProvidersService | null = null;
    const svcFake = fakeService('chat-basic', {
      providers: (p) => (providers = memoryProviders(p)),
      gmail: wired.service,
      mutate: (s) => {
        s.work = {
          session: { agentName: 'grok-build-plan', toolDefinitionsCount: 20, skills: 1, mcpServers: 2 },
          prompts: [{ match: '', steps: [{ text: 'Work hi', chunk: 7 }, { end: { stopReason: 'end_turn' } }] }],
        };
      },
    });
    const project = join(svcFake.root, 'proj');
    mkdirSync(project, { recursive: true });
    try {
      await providers!.select({ search: 'duckduckgo' });
      const created = await svcFake.service.create({ mode: 'work', text: 'start', cwd: project });
      await until(() => !svcFake.service.busyConversations().includes(created.conversation.id), 5_000);
      const sessionNew = svcFake.sent().find((m) => m.method === 'session/new')!;
      const servers = (sessionNew.params as Json).mcpServers as Array<{
        name: string;
        env: Array<{ name: string; value: string }>;
      }>;
      const gmailKey = servers.find((s) => s.name === 'mlx_gmail')!.env.find((e) => e.name === 'MLX_GMAIL_KEY')!.value;
      chmodSync(svcFake.paths.webLedger, 0o500);
      try {
        expect(
          await askBroker(
            { endpoint: wired.service.endpoint, key: gmailKey },
            { tool: 'gmail_search', query: 'secret', max: 5, account: null },
          ),
        ).toBe(formatErrorText('gmail-error'));
        expect(wired.service.hasReadMail(gmailKey)).toBe(false);
      } finally {
        chmodSync(svcFake.paths.webLedger, 0o700);
      }
    } finally {
      await svcFake.close();
      await wired.service.close();
    }
  }, 20_000);

  it('stages setSwitches before mutating in-memory settings so a failed or in-flight askBeforeWeb=false save never opens Work gate', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlxgb-stage-'));
    const cfgDir = join(root, 'cfg');
    mkdirSync(cfgDir, { recursive: true });
    const settingsPath = join(cfgDir, 'gmail.json');
    await writeGmailSettings(settingsPath, {
      ...defaultGmailSettings(),
      accounts: [
        {
          email: 'dana@example.com',
          scopes: [SCOPE_READ, SCOPE_SEND],
          checkedAt: null,
          useInChat: true,
          useInWork: true,
          useInPersonal: false,
          ended: false,
          cleanup: false,
          addedAt: 1,
        },
      ],
    });
    const secrets = new MemoryGmailSecretStore();
    secrets.items.set('gmail:dana@example.com', '1//refresh');
    const reply = (body: unknown): Response =>
      new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
    const fake: typeof fetch = async (input) => {
      const url = new URL(input instanceof URL ? input.href : typeof input === 'string' ? input : input.url);
      if (url.origin === OAUTH)
        return reply({ access_token: TOKEN, expires_in: 3599, scope: `${SCOPE_READ} ${SCOPE_SEND}` });
      if (url.pathname === '/gmail/v1/users/me/messages') return reply({ messages: [{ id: 'm1', threadId: 't1' }] });
      if (url.pathname === '/gmail/v1/users/me/messages/m1') {
        return reply({
          id: 'm1',
          threadId: 't1',
          snippet: 'hello',
          payload: { headers: [{ name: 'Subject', value: 'Hi' }] },
        });
      }
      return new Response('{}', { status: 404 });
    };
    const service = new GmailService({
      paths: { settings: settingsPath, brokerDir: join(root, 'gmail'), drafts: join(root, 'drafts') },
      client: { id: 'id.apps.googleusercontent.com', secret: 'GOCSPX-secret' },
      secrets,
      fetch: fake,
      oauthBase: OAUTH,
      gmailBase: GMAIL,
      keychainCallMs: 200,
    });
    await service.fresh();
    let providers: ProvidersService | null = null;
    const svcFake = fakeService('chat-basic', {
      providers: (p) => (providers = memoryProviders(p)),
      gmail: service,
      mutate: (s) => {
        s.work = {
          session: { agentName: 'grok-build-plan', toolDefinitionsCount: 20, skills: 1, mcpServers: 2 },
          prompts: [{ match: '', steps: [{ text: 'Work hi', chunk: 7 }, { end: { stopReason: 'end_turn' } }] }],
        };
      },
    });
    const project = join(svcFake.root, 'proj');
    mkdirSync(project, { recursive: true });
    try {
      await providers!.select({ search: 'duckduckgo' });
      const created = await svcFake.service.create({ mode: 'work', text: 'start', cwd: project });
      await until(() => !svcFake.service.busyConversations().includes(created.conversation.id), 5_000);
      const sessionNew = svcFake.sent().find((m) => m.method === 'session/new')!;
      const servers = (sessionNew.params as Json).mcpServers as Array<{
        name: string;
        env: Array<{ name: string; value: string }>;
      }>;
      const gmailKey = servers.find((s) => s.name === 'mlx_gmail')!.env.find((e) => e.name === 'MLX_GMAIL_KEY')!.value;
      const gatePath = servers.find((s) => s.name === 'mlx_web')!.env.find((e) => e.name === 'MLX_WEB_GATE')!.value;
      const flagPath = join(svcFake.paths.workGuard, WORK_WEB_GUARD_FLAG);

      // Make cfgDir unwritable so writeGmailSettings fails asynchronously; concurrently fire a Gmail broker read
      // and sample asksBeforeWeb() across microtasks while the save is in flight.
      chmodSync(cfgDir, 0o500);
      try {
        const observedAsk: boolean[] = [];
        const saving = service.setSwitches({ askBeforeWeb: false });
        const probe = (async () => {
          for (let i = 0; i < 25; i += 1) {
            observedAsk.push(service.asksBeforeWeb());
            await Promise.resolve();
          }
        })();
        const mailRead = askBroker(
          { endpoint: service.endpoint, key: gmailKey },
          { tool: 'gmail_search', query: 'invoice', max: 5, account: null },
        );
        await expect(saving).rejects.toThrow('The Gmail setting could not be saved.');
        await probe;
        expect(parseGmailResultText(await mailRead)).toMatchObject({ kind: 'search' });
        expect(observedAsk.every((v) => v === true)).toBe(true);
        expect(service.asksBeforeWeb()).toBe(true);
        expect(JSON.parse(readFileSync(gatePath, 'utf8'))).toEqual({ mode: 'ask', grants: [] });
        expect(existsSync(flagPath)).toBe(true);
        expect(readFileSync(flagPath, 'utf8')).toContain(`"sessionId":"${created.conversation.id}"`);
      } finally {
        chmodSync(cfgDir, 0o700);
      }
    } finally {
      await svcFake.close();
      await service.close();
    }
  }, 20_000);
});

describe('the endpoint folder', () => {
  it('removes the socket of a run that is gone, and keeps one another run listens on', async () => {
    const dir = join(mkdtempSync(join(tmpdir(), 'mlxgs-')), 'gmail');
    const answer = (): Promise<string> => Promise.resolve('GMAIL_DRAFT shown');
    const first = new GmailBroker({ dir, answer });
    const firstPath = (await first.listen())!;
    const stale = join(dir, 'g-00000000deadbeef.sock');
    // A run killed while it listened leaves its socket node behind.
    const child = spawn(process.execPath, [
      '-e',
      `require('node:net').createServer().listen(${JSON.stringify(stale)}, () => process.stdout.write('up'))`,
    ]);
    await new Promise((resolve) => child.stdout.once('data', resolve));
    child.kill('SIGKILL');
    await new Promise((resolve) => child.once('exit', resolve));
    expect(existsSync(stale)).toBe(true);
    const second = new GmailBroker({ dir, answer });
    await second.listen();
    expect(existsSync(stale)).toBe(false);
    expect(existsSync(firstPath)).toBe(true);
    const key = first.issue('chat')!;
    expect(await askBroker({ endpoint: firstPath, key }, { tool: 'gmail_read', threadId: 't1', account: null })).toBe(
      'GMAIL_DRAFT shown',
    );
    await first.close();
    await second.close();
  });
});

describe('the endpoint path', () => {
  it('is a named pipe on Windows and a short socket path elsewhere, never past the sun_path limit', () => {
    expect(brokerEndpoint('C:\\Users\\dana\\.mlx-node\\chat\\gmail', '0123456789abcdef', 'win32')).toBe(
      '\\\\.\\pipe\\mlx-gmail-0123456789abcdef',
    );
    expect(brokerEndpoint('/Users/dana/.mlx-node/chat/gmail', '0123456789abcdef', 'darwin')).toBe(
      '/Users/dana/.mlx-node/chat/gmail/g-0123456789abcdef.sock',
    );
    expect(brokerEndpoint(`/Users/${'d'.repeat(80)}/.mlx-node/chat/gmail`, '0123456789abcdef', 'darwin')).toBeNull();
    expect(SOCKET_PATH_MAX).toBeLessThan(104);
  });

  it('falls back to a fresh 0700 folder under the temp folder when the app folder is too deep, and removes it', async () => {
    const deep = join(mkdtempSync(join(tmpdir(), 'mlxgd-')), 'd'.repeat(100));
    const broker = new GmailBroker({ dir: deep, answer: () => Promise.resolve('GMAIL_DRAFT shown') });
    const endpoint = (await broker.listen())!;
    expect(endpoint.startsWith(tmpdir())).toBe(true);
    expect(Buffer.byteLength(endpoint)).toBeLessThanOrEqual(SOCKET_PATH_MAX);
    const folder = join(endpoint, '..');
    expect(lstatSync(folder).mode & 0o777).toBe(0o700);
    const key = broker.issue('chat')!;
    expect(await askBroker({ endpoint, key }, { tool: 'gmail_read', threadId: 't1', account: null })).toBe(
      'GMAIL_DRAFT shown',
    );
    await broker.close();
    expect(() => lstatSync(folder)).toThrow();
  });
});
