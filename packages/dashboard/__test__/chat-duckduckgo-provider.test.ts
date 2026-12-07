/** The keyless provider: no Keychain or Work access, a real validation search, and direct reads when Firecrawl is off. */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { chatPaths } from '../src/chat/paths.js';
import type { SecretStore } from '../src/chat/providers/secrets.js';
import { ProvidersService } from '../src/chat/providers/service.js';
import { validateDuckDuckGoProvider } from '../src/chat/providers/validate.js';
import { providerSelectionInput } from '../src/chat/route-input.js';
import { readWebConfig } from '../src/chat/web/tools.js';
import { DUCKDUCKGO_HTML, type FakeProvider, startFakeProvider } from './helpers/fake-providers.js';

const roots: string[] = [];
const servers: FakeProvider[] = [];

afterEach(async () => {
  await Promise.all(servers.splice(0).map((server) => server.close()));
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

async function provider(body: string, status = 200): Promise<FakeProvider> {
  const server = await startFakeProvider({ status, body, headers: { 'Content-Type': 'text/html' } });
  servers.push(server);
  return server;
}

function service(
  root: string,
  baseUrl: string,
  calls: string[],
  fetchImpl: typeof fetch = (input, init) => fetch(input, init),
): ProvidersService {
  const secrets: SecretStore = {
    get: (id) => {
      calls.push(`get ${id}`);
      return Promise.resolve(null);
    },
    set: (id) => {
      calls.push(`set ${id}`);
      return Promise.resolve();
    },
    delete: (id) => {
      calls.push(`delete ${id}`);
      return Promise.resolve();
    },
  };
  return new ProvidersService({
    paths: chatPaths(join(root, 'chat')),
    secrets,
    baseUrls: { duckduckgo: baseUrl },
    fetch: fetchImpl,
    workPath: () => '',
  });
}

describe('DuckDuckGo provider service', () => {
  it('selects without a key or Keychain access and gives Work the keyless tools without a key', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-duckduckgo-'));
    roots.push(root);
    const server = await provider(DUCKDUCKGO_HTML);
    const calls: string[] = [];
    const svc = service(root, server.baseUrl, calls, (input, init) => {
      if (
        new URL(input as string | URL).hostname === '127.0.0.1' &&
        new URL(input as string | URL).pathname === '/html/'
      ) {
        return fetch(input, init);
      }
      return Promise.resolve(Response.json({ remainingCredits: 1 }));
    });
    const reply = await svc.select({ search: 'duckduckgo' });
    const state = reply.providers.find((p) => p.id === 'duckduckgo')!;
    expect(reply).toMatchObject({ search: 'duckduckgo', fetch: 'direct', firecrawl: false });
    expect(state).toMatchObject({
      role: 'search',
      configured: true,
      selected: true,
      keyEnv: [],
      skill: { installed: false, names: [] },
      work: { ready: false, missing: null },
    });
    expect(svc.chatWeb()).toEqual({
      searchProvider: 'duckduckgo',
      searchKey: '',
      fetchProvider: 'direct',
      fetchKey: '',
    });
    expect(svc.workKeys()).toEqual({});
    expect(svc.workPluginDirs()).toEqual([join(root, 'chat/plugins/portato')]);
    expect(svc.summary()).toMatchObject({ search: 'duckduckgo', fetch: 'direct' });
    expect(calls.filter((call) => call.includes('duckduckgo'))).toEqual([]);

    const checked = await svc.validate('duckduckgo');
    expect(checked).toMatchObject({ check: 'ok', providers: { search: 'duckduckgo' } });
    expect(checked.providers.providers.find((p) => p.id === 'duckduckgo')).toMatchObject({ check: 'ok' });
    expect(server.requests[0]).toMatchObject({ method: 'POST', path: '/html/' });
    expect(new URLSearchParams(server.requests[0]!.body).get('q')).toBe('test');
    expect(calls.filter((call) => call.includes('duckduckgo'))).toEqual([]);

    await expect(svc.putKey('duckduckgo', 'unused-key-123')).rejects.toMatchObject({ code: 'E_BAD_REQUEST' });
    await expect(svc.deleteKey('duckduckgo')).rejects.toMatchObject({ code: 'E_BAD_REQUEST' });
    await svc.putKey('firecrawl', 'firecrawl-key-123');
    const crawls = await svc.list();
    expect(crawls).toMatchObject({ search: 'duckduckgo', fetch: 'firecrawl', firecrawl: true });
    expect(svc.chatWeb()).toMatchObject({ searchProvider: 'duckduckgo', searchKey: '', fetchProvider: 'firecrawl' });
    expect(svc.workKeys()).toEqual({});
    expect(providerSelectionInput({ search: 'duckduckgo' })).toEqual({ search: 'duckduckgo' });
    expect(
      readWebConfig({ MLX_WEB_SEARCH_PROVIDER: 'duckduckgo', MLX_WEB_FETCH_PROVIDER: 'duckduckgo' }),
    ).toMatchObject({
      searchProvider: 'duckduckgo',
      fetchProvider: 'none',
    });
  });

  it('still selects and validates when every keyed provider Keychain read fails', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-duckduckgo-down-'));
    roots.push(root);
    const server = await provider(DUCKDUCKGO_HTML);
    const svc = new ProvidersService({
      paths: chatPaths(join(root, 'chat')),
      secrets: {
        get: () => Promise.reject(new Error('denied')),
        set: () => Promise.resolve(),
        delete: () => Promise.resolve(),
      },
      baseUrls: { duckduckgo: server.baseUrl },
      fetch: (input, init) => fetch(input, init),
      workPath: () => '',
    });
    const selected = await svc.select({ search: 'duckduckgo' });
    expect(selected).toMatchObject({ search: 'duckduckgo', keychain: 'unavailable' });
    expect((await svc.validate('duckduckgo')).check).toBe('ok');
    expect(svc.keysKnown()).toBe(false);
  });

  it('uses the health-check timeout for its real search', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    try {
      const sent: { url: string; method: string | undefined; signal: AbortSignal }[] = [];
      const pending = validateDuckDuckGoProvider({
        baseUrl: 'http://127.0.0.1:9/',
        fetch: (input, init) => {
          const signal = init!.signal!;
          sent.push({ url: String(input), method: init?.method, signal });
          return new Promise<Response>((_, reject) => {
            signal.addEventListener('abort', () => reject(signal.reason), { once: true });
          });
        },
        timeoutMs: 5,
      });
      await vi.advanceTimersByTimeAsync(4);
      expect(sent).toHaveLength(1);
      expect(sent[0]!.method).toBe('POST');
      expect(new URL(sent[0]!.url).pathname).toBe('/html/');
      expect(sent[0]!.signal.aborted).toBe(false);
      await vi.advanceTimersByTimeAsync(1);
      expect(sent[0]!.signal.aborted).toBe(true);
      await expect(pending).resolves.toEqual({ check: 'unverified', facts: null });
    } finally {
      vi.useRealTimers();
    }
  });

  it('maps validation network errors, challenges and 403 to unverified, and valid HTML to ok', async () => {
    for (const [body, status] of [
      ['<form id="challenge-form"></form>', 200],
      ['blocked', 403],
      ['not html', 200],
    ] as const) {
      const server = await provider(body, status);
      await expect(
        validateDuckDuckGoProvider({ baseUrl: server.baseUrl, fetch: (input, init) => fetch(input, init) }),
      ).resolves.toEqual({ check: 'unverified', facts: null });
    }
    const valid = await provider('<form action="/html/"></form>');
    await expect(
      validateDuckDuckGoProvider({ baseUrl: valid.baseUrl, fetch: (input, init) => fetch(input, init) }),
    ).resolves.toEqual({ check: 'ok', facts: null });
    const offline = await validateDuckDuckGoProvider({
      baseUrl: 'http://127.0.0.1:9',
      fetch: () => Promise.reject(new Error('offline')),
    });
    expect(offline).toEqual({ check: 'unverified', facts: null });
  });
});
