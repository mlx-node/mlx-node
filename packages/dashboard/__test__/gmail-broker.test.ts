/**
 * The host endpoint `mlx_gmail` asks (`gmail-account/broker.ts`) over a real Unix socket in a temp folder, with the
 * Gmail service holding the only token: a live key reads, an unknown or revoked key is refused, no request can send,
 * a request past its cap is cut off, quit aborts a read Google has not answered, no file holds a token, and the
 * endpoint's path (named pipe on win32, temp folder past the `sun_path` limit).
 */

import { spawn } from 'node:child_process';
import { existsSync, lstatSync, mkdtempSync, readdirSync, readFileSync } from 'node:fs';
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { brokerEndpoint, GmailBroker, parseAsk, SOCKET_PATH_MAX } from '../src/chat/gmail-account/broker.js';
import { SCOPE_READ, SCOPE_SEND } from '../src/chat/gmail-account/oauth.js';
import { MemoryGmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import { GmailService } from '../src/chat/gmail-account/service.js';
import { defaultGmailSettings, writeGmailSettings } from '../src/chat/gmail-account/settings.js';
import { askBroker } from '../src/chat/gmail/broker-client.js';
import { askLine, REQUEST_MAX_BYTES } from '../src/chat/gmail/broker-wire.js';
import { formatErrorText, parseGmailResultText } from '../src/chat/gmail/result-text.js';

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
        payload: { headers: [{ name: 'Subject', value: 'Hi' }] },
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
