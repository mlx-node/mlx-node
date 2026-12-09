/**
 * Remote over Cloudflare, the outbound half: the OAuth sign-in (PKCE, the consent address, the callback, the token,
 * refresh and revoke calls, the one-time loopback listener) and the REST calls that deploy the relay Worker. Every
 * Cloudflare call goes to a fake `fetch`; only the loopback listener opens a socket, on 127.0.0.1.
 */

import { createHash } from 'node:crypto';
import { connect } from 'node:net';

import { describe, expect, it, vi } from 'vite-plus/test';

import {
  CLOUDFLARE_API_BASE,
  CloudflareApiError,
  createWorkersSubdomain,
  deleteRelayScript,
  enableScriptSubdomain,
  findCloudflareAccount,
  getWorkersSubdomain,
  isValidWorkersSubdomain,
  listCloudflareAccounts,
  relayScriptExists,
  uploadRelayScript,
  type CloudflareApi,
  type RelayUpload,
} from '../src/remote/cloudflare/api.js';
import {
  CLOUDFLARE_AUTH_ENDPOINT,
  CLOUDFLARE_OAUTH_PORT,
  CLOUDFLARE_REDIRECT_URI,
  CLOUDFLARE_REVOKE_ENDPOINT,
  CLOUDFLARE_SCOPES,
  CLOUDFLARE_TOKEN_ENDPOINT,
  CLOUDFLARE_USER_AGENT,
  cloudflareAuthUrl,
  cloudflareTokenTemplateUrl,
  CloudflareOAuthError,
  exchangeCloudflareCode,
  newCloudflarePkce,
  parseCloudflareCallback,
  refreshCloudflareToken,
  revokeCloudflareToken,
  startCloudflareLoopback,
  type CloudflareCallback,
} from '../src/remote/cloudflare/oauth.js';

interface Call {
  url: string;
  init: RequestInit;
}

/** A `fetch` that records each call and answers with the next queued answer (an Error is thrown instead). */
function fakeFetch(...answers: Array<Response | Error>): { fetch: typeof fetch; calls: Call[] } {
  const calls: Call[] = [];
  const impl = async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    calls.push({
      url: typeof input === 'string' ? input : input instanceof URL ? input.href : input.url,
      init: init ?? {},
    });
    const next = answers.shift();
    if (next === undefined) throw new Error('no answer queued');
    if (next instanceof Error) throw next;
    return next;
  };
  return { fetch: impl as typeof fetch, calls };
}

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function ok(result: unknown): Response {
  return json(200, { success: true, errors: [], messages: [], result });
}

function fail(status: number, ...codes: number[]): Response {
  return json(status, {
    success: false,
    errors: codes.map((code) => ({ code, message: `raw cloudflare text ${code}` })),
    messages: [],
    result: null,
  });
}

function header(call: Call, name: string): string | null {
  return new Headers(call.init.headers).get(name);
}

function formOf(call: Call): Array<[string, string]> {
  expect(typeof call.init.body).toBe('string');
  return [...new URLSearchParams(call.init.body as string).entries()];
}

describe('PKCE and the consent address', () => {
  it('makes a fresh 43-character verifier, its S256 challenge, and a 22-character state', () => {
    const a = newCloudflarePkce();
    const b = newCloudflarePkce();
    expect(a.verifier).toHaveLength(43);
    expect(a.state).toHaveLength(22);
    expect(a.challenge).toBe(createHash('sha256').update(a.verifier, 'ascii').digest('base64url'));
    expect(a.verifier).not.toBe(b.verifier);
    expect(a.state).not.toBe(b.state);
  });

  it('asks for exactly the relay scopes, S256, on the fixed loopback redirect', () => {
    const pkce = { verifier: 'v'.repeat(43), challenge: 'ch_al-lenge', state: 'st8' };
    const url = new URL(cloudflareAuthUrl({ clientId: 'client-1', pkce }));
    expect(`${url.origin}${url.pathname}`).toBe(CLOUDFLARE_AUTH_ENDPOINT);
    expect(CLOUDFLARE_AUTH_ENDPOINT).toBe('https://dash.cloudflare.com/oauth2/auth');
    expect([...url.searchParams.keys()].sort()).toEqual(
      [
        'client_id',
        'code_challenge',
        'code_challenge_method',
        'redirect_uri',
        'response_type',
        'scope',
        'state',
      ].sort(),
    );
    expect(Object.fromEntries(url.searchParams)).toEqual({
      response_type: 'code',
      client_id: 'client-1',
      redirect_uri: 'http://127.0.0.1:47615/cloudflare/callback',
      scope: 'workers-scripts.admin account-settings.read offline_access',
      state: 'st8',
      code_challenge: 'ch_al-lenge',
      code_challenge_method: 'S256',
    });
    expect(CLOUDFLARE_REDIRECT_URI).toBe(`http://127.0.0.1:${CLOUDFLARE_OAUTH_PORT}/cloudflare/callback`);
    expect(CLOUDFLARE_SCOPES.every((scope) => !scope.includes(':'))).toBe(true);
  });

  it('fills the account API token form with the two relay permissions', () => {
    const url = new URL(cloudflareTokenTemplateUrl());
    expect(url.origin).toBe('https://dash.cloudflare.com');
    expect(url.searchParams.get('to')).toBe('/:account/api-tokens');
    expect(JSON.parse(url.searchParams.get('permissionGroupKeys')!)).toEqual([
      { key: 'workers_scripts', type: 'edit' },
      { key: 'account_settings', type: 'read' },
    ]);
    expect(url.searchParams.get('name')).toBe('Portato relay');
  });
});

describe('the callback', () => {
  const at = (query: string): CloudflareCallback => parseCloudflareCallback(`/cloudflare/callback?${query}`, 'st8');

  it('takes the code of this sign-in', () => {
    expect(at('code=abc.DEF-1&state=st8')).toEqual({ kind: 'code', code: 'abc.DEF-1' });
  });

  it('ignores another path and a missing, wrong or repeated state', () => {
    expect(parseCloudflareCallback('/callback?code=c&state=st8', 'st8')).toEqual({ kind: 'other' });
    expect(parseCloudflareCallback('/cloudflare/callback/x?code=c&state=st8', 'st8')).toEqual({ kind: 'other' });
    expect(at('code=c')).toEqual({ kind: 'other' });
    expect(at('code=c&state=nope')).toEqual({ kind: 'other' });
    expect(at('code=c&state=st8&state=st8')).toEqual({ kind: 'other' });
    expect(at('error=access_denied&state=other')).toEqual({ kind: 'other' });
  });

  it("passes Cloudflare's error on only as a short code", () => {
    expect(at('error=access_denied&error_description=The+user+said+no&state=st8')).toEqual({
      kind: 'error',
      error: 'access_denied',
    });
    expect(at(`error=${'x'.repeat(200)}&state=st8`)).toEqual({ kind: 'error', error: 'x'.repeat(64) });
    expect(at('error=%3Cscript%3E&state=st8')).toEqual({ kind: 'error', error: 'unknown_error' });
    expect(at('error=&state=st8')).toEqual({ kind: 'error', error: 'unknown_error' });
  });

  it('fails a callback without one usable code', () => {
    expect(at('state=st8')).toEqual({ kind: 'error', error: 'missing_code' });
    expect(at('code=&state=st8')).toEqual({ kind: 'error', error: 'missing_code' });
    expect(at('code=a&code=b&state=st8')).toEqual({ kind: 'error', error: 'invalid_code' });
    expect(at('code=a+b&state=st8')).toEqual({ kind: 'error', error: 'invalid_code' });
    expect(at(`code=${'c'.repeat(2049)}&state=st8`)).toEqual({ kind: 'error', error: 'invalid_code' });
  });
});

describe('the token calls', () => {
  const tokenAnswer = { access_token: 'acc-1', refresh_token: 'ref-2', expires_in: 1800, token_type: 'bearer' };

  it('exchanges the code with PKCE and no client secret', async () => {
    const fake = fakeFetch(json(200, { ...tokenAnswer, scope: CLOUDFLARE_SCOPES.join(' ') }));
    const tokens = await exchangeCloudflareCode({
      clientId: 'client-1',
      code: 'the-code',
      verifier: 'the-verifier',
      fetch: fake.fetch,
      now: () => 1_000,
    });
    expect(tokens).toEqual({ accessToken: 'acc-1', refreshToken: 'ref-2', expiresAt: 1_000 + 1800 * 1000 });
    expect(fake.calls).toHaveLength(1);
    const call = fake.calls[0]!;
    expect(call.url).toBe(CLOUDFLARE_TOKEN_ENDPOINT);
    expect(CLOUDFLARE_TOKEN_ENDPOINT).toBe('https://dash.cloudflare.com/oauth2/token');
    expect(call.init.method).toBe('POST');
    expect(header(call, 'content-type')).toBe('application/x-www-form-urlencoded');
    expect(header(call, 'user-agent')).toBe(CLOUDFLARE_USER_AGENT);
    expect(formOf(call)).toEqual([
      ['grant_type', 'authorization_code'],
      ['code', 'the-code'],
      ['redirect_uri', CLOUDFLARE_REDIRECT_URI],
      ['client_id', 'client-1'],
      ['code_verifier', 'the-verifier'],
    ]);
    expect(call.init.body as string).not.toContain('client_secret');
  });

  it('keeps the rotated refresh token of a refresh, and null when the answer has none', async () => {
    const fake = fakeFetch(json(200, { ...tokenAnswer, refresh_token: 'ref-3' }), json(200, { access_token: 'acc-4' }));
    const first = await refreshCloudflareToken({
      clientId: 'client-1',
      refreshToken: 'ref-2',
      fetch: fake.fetch,
      now: () => 0,
    });
    expect(first.refreshToken).toBe('ref-3');
    expect(formOf(fake.calls[0]!)).toEqual([
      ['grant_type', 'refresh_token'],
      ['refresh_token', 'ref-2'],
      ['client_id', 'client-1'],
    ]);
    expect(header(fake.calls[0]!, 'content-type')).toBe('application/x-www-form-urlencoded');
    const second = await refreshCloudflareToken({
      clientId: 'client-1',
      refreshToken: 'ref-3',
      fetch: fake.fetch,
      now: () => 5,
    });
    expect(second).toEqual({ accessToken: 'acc-4', refreshToken: null, expiresAt: 5 + 3600 * 1000 });
  });

  it('turns every failure into a fixed kind, never Cloudflare text', async () => {
    const run = async (answer: Response | Error): Promise<CloudflareOAuthError> => {
      const fake = fakeFetch(answer);
      const error = await refreshCloudflareToken({ clientId: 'c', refreshToken: 'r', fetch: fake.fetch }).catch(
        (e: unknown) => e,
      );
      expect(error).toBeInstanceOf(CloudflareOAuthError);
      return error as CloudflareOAuthError;
    };
    const denied = await run(json(400, { error: 'invalid_grant', error_description: 'secret detail' }));
    expect(denied.kind).toBe('invalid-grant');
    expect(denied.message).not.toContain('secret detail');
    expect((await run(new TypeError('fetch failed'))).kind).toBe('network');
    const server = await run(json(401, { error: 'invalid_client', error_description: 'secret detail' }));
    expect(server.kind).toBe('other');
    expect(server.message).toBe('Cloudflare refused the sign-in (HTTP 401).');
    expect((await run(new Response('<html>', { status: 200 }))).kind).toBe('other');
    expect((await run(json(200, { access_token: 'has space' }))).kind).toBe('other');
    expect((await run(json(200, { access_token: 'a', refresh_token: 7 }))).kind).toBe('other');
    expect((await run(json(200, { access_token: 'a', token_type: 'mac' }))).kind).toBe('other');
  });

  it('revokes the refresh token, never throws, and tells a dropped or busy answer from a refusal', async () => {
    const fake = fakeFetch(
      json(200, {}),
      new TypeError('offline'),
      json(500, { error: 'server_error' }),
      json(429, {}),
      json(400, { error: 'invalid_request' }),
    );
    const grant = { accessToken: 'acc-9', refreshToken: 'ref-9', expiresAt: 0 };
    const outcomes: string[] = [];
    for (let i = 0; i < 5; i++) {
      outcomes.push(await revokeCloudflareToken({ clientId: 'client-1', grant, fetch: fake.fetch }));
    }
    expect(outcomes).toEqual(['revoked', 'try-again', 'try-again', 'try-again', 'refused']);
    const call = fake.calls[0]!;
    expect(call.url).toBe(CLOUDFLARE_REVOKE_ENDPOINT);
    expect(call.init.method).toBe('POST');
    expect(header(call, 'content-type')).toBe('application/x-www-form-urlencoded');
    expect(header(call, 'user-agent')).toBe(CLOUDFLARE_USER_AGENT);
    expect(formOf(call)).toEqual([
      ['client_id', 'client-1'],
      ['token_type_hint', 'refresh_token'],
      ['token', 'ref-9'],
    ]);
  });

  it('revokes the access token of a grant that came without a refresh token', async () => {
    const fake = fakeFetch(json(200, {}));
    const grant = { accessToken: 'acc-9', refreshToken: null, expiresAt: 0 };
    expect(await revokeCloudflareToken({ clientId: 'client-1', grant, fetch: fake.fetch })).toBe('revoked');
    expect(formOf(fake.calls[0]!)).toEqual([
      ['client_id', 'client-1'],
      ['token_type_hint', 'access_token'],
      ['token', 'acc-9'],
    ]);
  });
});

describe('the loopback listener', () => {
  it('answers this sign-in once, 404 before, and is closed after', async () => {
    const seen: CloudflareCallback[] = [];
    const loop = await startCloudflareLoopback(
      'st8',
      async (cb) => {
        seen.push(cb);
        return 'connected';
      },
      { port: 0 },
    );
    const base = `http://127.0.0.1:${loop.port}`;
    expect((await fetch(`${base}/favicon.ico`)).status).toBe(404);
    expect((await fetch(`${base}/cloudflare/callback?code=x&state=wrong`)).status).toBe(404);
    expect((await fetch(`${base}/cloudflare/callback?code=x&state=st8`, { method: 'POST' })).status).toBe(404);
    expect(seen).toEqual([]);
    const page = await fetch(`${base}/cloudflare/callback?code=c0de&state=st8`);
    expect(page.status).toBe(200);
    expect(page.headers.get('content-security-policy')).toContain("default-src 'none'");
    const html = await page.text();
    expect(html).toContain('Cloudflare is connected to Portato');
    expect(html).not.toContain('<script');
    expect(seen).toEqual([{ kind: 'code', code: 'c0de' }]);
    await expect(fetch(`${base}/cloudflare/callback?code=again&state=st8`)).rejects.toThrow();
  });

  it('answers a second callback 404 while the first is still being finished', async () => {
    let finish: (answer: 'connected' | 'failed') => void = () => {};
    let called: () => void = () => {};
    const reached = new Promise<void>((resolve) => (called = resolve));
    const loop = await startCloudflareLoopback(
      's',
      () => {
        called();
        return new Promise((resolve) => (finish = resolve));
      },
      { port: 0 },
    );
    const base = `http://127.0.0.1:${loop.port}`;
    const first = fetch(`${base}/cloudflare/callback?code=a&state=s`);
    await reached;
    expect((await fetch(`${base}/cloudflare/callback?code=b&state=s`)).status).toBe(404);
    finish('failed');
    const html = await (await first).text();
    expect(html).toContain('Cloudflare was not connected');
    loop.close();
  });

  it('closes and frees its port when the browser drops the callback before the answer is sent', async () => {
    let finish: (answer: 'connected' | 'failed') => void = () => {};
    let called: () => void = () => {};
    const reached = new Promise<void>((resolve) => (called = resolve));
    const loop = await startCloudflareLoopback(
      's',
      () => {
        called();
        return new Promise((resolve) => (finish = resolve));
      },
      { port: 0 },
    );
    const tab = connect(loop.port, '127.0.0.1');
    tab.write('GET /cloudflare/callback?code=a&state=s HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n');
    await reached;
    tab.destroy();
    const next = await vi.waitFor(() => startCloudflareLoopback('t', async () => 'connected', { port: loop.port }));
    finish('connected');
    next.close();
  });

  it('shows the error page for an error callback and when the answer throws', async () => {
    const seen: CloudflareCallback[] = [];
    const loop = await startCloudflareLoopback(
      's',
      async (cb) => {
        seen.push(cb);
        throw new Error('boom');
      },
      { port: 0 },
    );
    const res = await fetch(`http://127.0.0.1:${loop.port}/cloudflare/callback?error=access_denied&state=s`);
    expect(await res.text()).toContain('Cloudflare was not connected');
    expect(seen).toEqual([{ kind: 'error', error: 'access_denied' }]);
    loop.close();
  });

  it('says which port is taken', async () => {
    const holder = await startCloudflareLoopback('a', async () => 'connected', { port: 0 });
    await expect(startCloudflareLoopback('b', async () => 'connected', { port: holder.port })).rejects.toThrow(
      `Port ${holder.port} is in use`,
    );
    holder.close();
  });
});

describe('the Cloudflare API', () => {
  const api = (fake: { fetch: typeof fetch }): CloudflareApi => ({ token: 'tok-1', fetch: fake.fetch });

  function expectHeaders(call: Call): void {
    expect(header(call, 'authorization')).toBe('Bearer tok-1');
    expect(header(call, 'user-agent')).toBe(CLOUDFLARE_USER_AGENT);
  }

  it('lists the accounts', async () => {
    const fake = fakeFetch(
      ok([
        { id: 'acc1', name: 'Me', type: 'standard' },
        { id: 'acc2', name: '' },
      ]),
    );
    expect(await listCloudflareAccounts(api(fake))).toEqual([
      { id: 'acc1', name: 'Me' },
      { id: 'acc2', name: '' },
    ]);
    expect(fake.calls[0]!.url).toBe(`${CLOUDFLARE_API_BASE}/accounts?page=1&per_page=50`);
    expect(fake.calls[0]!.init.method).toBe('GET');
    expectHeaders(fake.calls[0]!);
    for (const bad of [ok({ id: 'x' }), ok([{ id: 'x' }]), ok([{ id: '', name: 'n' }])]) {
      const error = await listCloudflareAccounts(api(fakeFetch(bad))).catch((e: unknown) => e);
      expect(error).toBeInstanceOf(CloudflareApiError);
      expect((error as CloudflareApiError).kind).toBe('other');
    }
  });

  it('lists the accounts of every page, each once: up to total_pages, else up to a short page, and at most 20 pages', async () => {
    const page = (ids: string[], totalPages?: number): Response =>
      json(200, {
        success: true,
        errors: [],
        messages: [],
        result: ids.map((id) => ({ id, name: `Name ${id}` })),
        ...(totalPages !== undefined ? { result_info: { total_pages: totalPages } } : {}),
      });
    const full = (n: number): string[] => Array.from({ length: 50 }, (_, i) => `p${n}-${i}`);
    const ids = async (fake: ReturnType<typeof fakeFetch>): Promise<string[]> =>
      (await listCloudflareAccounts(api(fake))).map((account) => account.id);

    const counted = fakeFetch(page(full(1), 3), page(full(2), 3), page(['last', 'p1-0'], 3));
    expect(await ids(counted)).toEqual([...full(1), ...full(2), 'last']);
    expect(counted.calls.map((call) => call.url)).toEqual([
      `${CLOUDFLARE_API_BASE}/accounts?page=1&per_page=50`,
      `${CLOUDFLARE_API_BASE}/accounts?page=2&per_page=50`,
      `${CLOUDFLARE_API_BASE}/accounts?page=3&per_page=50`,
    ]);
    expectHeaders(counted.calls[2]!);
    const short = fakeFetch(page(full(1)), page(['p2-0']));
    expect(await ids(short)).toEqual([...full(1), 'p2-0']);
    expect(short.calls).toHaveLength(2);
    const endless = fakeFetch(...Array.from({ length: 25 }, (_, n) => page(full(n), 99)));
    expect(await ids(endless)).toHaveLength(20 * 50);
    expect(endless.calls).toHaveLength(20);
  });

  it('finds an account page by page: up to total_pages, else up to a short page, and at most 20 pages', async () => {
    const page = (ids: string[], totalPages?: number): Response =>
      json(200, {
        success: true,
        errors: [],
        messages: [],
        result: ids.map((id) => ({ id, name: `Name ${id}` })),
        ...(totalPages !== undefined ? { result_info: { total_pages: totalPages } } : {}),
      });
    const full = (n: number): string[] => Array.from({ length: 50 }, (_, i) => `p${n}-${i}`);

    const second = fakeFetch(page(full(1), 2), page(['acc9'], 2));
    expect(await findCloudflareAccount(api(second), 'acc9')).toEqual({ id: 'acc9', name: 'Name acc9' });
    expect(second.calls.map((call) => call.url)).toEqual([
      `${CLOUDFLARE_API_BASE}/accounts?page=1&per_page=50`,
      `${CLOUDFLARE_API_BASE}/accounts?page=2&per_page=50`,
    ]);
    expectHeaders(second.calls[1]!);
    const counted = fakeFetch(page(full(1), 1));
    expect(await findCloudflareAccount(api(counted), 'acc9')).toBeNull();
    expect(counted.calls).toHaveLength(1);
    const short = fakeFetch(page(full(1)), page(['p2-0']));
    expect(await findCloudflareAccount(api(short), 'acc9')).toBeNull();
    expect(short.calls).toHaveLength(2);
    const endless = fakeFetch(...Array.from({ length: 25 }, (_, n) => page(full(n), 99)));
    expect(await findCloudflareAccount(api(endless), 'acc9')).toBeNull();
    expect(endless.calls).toHaveLength(20);
  });

  it('reads the workers.dev subdomain, null when the account has none', async () => {
    const fake = fakeFetch(ok({ subdomain: 'my-team' }), fail(404, 10007), fail(400, 10007), ok({ subdomain: null }));
    expect(await getWorkersSubdomain(api(fake), 'acc/1')).toBe('my-team');
    expect(fake.calls[0]!.url).toBe(`${CLOUDFLARE_API_BASE}/accounts/acc%2F1/workers/subdomain`);
    expect(fake.calls[0]!.init.method).toBe('GET');
    expectHeaders(fake.calls[0]!);
    expect(await getWorkersSubdomain(api(fake), 'acc1')).toBeNull();
    expect(await getWorkersSubdomain(api(fake), 'acc1')).toBeNull();
    expect(await getWorkersSubdomain(api(fake), 'acc1')).toBeNull();
    await expect(getWorkersSubdomain(api(fakeFetch(fail(401, 10000))), 'acc1')).rejects.toMatchObject({
      kind: 'auth',
    });
  });

  it('creates the subdomain, and a taken name is a conflict', async () => {
    const fake = fakeFetch(ok({ subdomain: 'my-team' }), fail(409, 10031));
    expect(await createWorkersSubdomain(api(fake), 'acc1', 'my-team')).toBe('my-team');
    const call = fake.calls[0]!;
    expect(call.url).toBe(`${CLOUDFLARE_API_BASE}/accounts/acc1/workers/subdomain`);
    expect(call.init.method).toBe('PUT');
    expect(header(call, 'content-type')).toBe('application/json');
    expect(JSON.parse(call.init.body as string)).toEqual({ subdomain: 'my-team' });
    expectHeaders(call);
    const taken = await createWorkersSubdomain(api(fake), 'acc1', 'my-team').catch((e: unknown) => e);
    expect(taken).toMatchObject({ kind: 'conflict', status: 409, codes: [10031] });
    expect((taken as Error).message).toBe('That workers.dev name is already taken (code 10031).');
    const none = fakeFetch();
    await expect(createWorkersSubdomain(api(none), 'acc1', 'Bad_Name')).rejects.toBeInstanceOf(CloudflareApiError);
    expect(none.calls).toHaveLength(0);
  });

  it('checks a workers.dev name the way Wrangler does', () => {
    for (const name of ['a', '0', 'my-team', 'a1-b2', 'x'.repeat(63)]) expect(isValidWorkersSubdomain(name)).toBe(true);
    for (const name of ['', '-a', 'a-', 'A', 'my_team', 'my.team', 'x'.repeat(64), 'tëam', 'a b']) {
      expect(isValidWorkersSubdomain(name)).toBe(false);
    }
  });

  const upload: RelayUpload = {
    accountId: 'acc1',
    scriptName: 'portato-relay',
    source: 'export class RelayDurableObject {}\nexport default { fetch() { return new Response("é"); } };\n',
    compatibilityDate: '2026-12-01',
    hostKeySha256: 'h'.repeat(64),
    accessKeySha256: 'a'.repeat(64),
    withMigration: true,
  };

  it('uploads the relay module with all three bindings and the first migration', async () => {
    const fake = fakeFetch(ok({ id: 'portato-relay' }));
    await uploadRelayScript(api(fake), upload);
    const call = fake.calls[0]!;
    expect(call.url).toBe(`${CLOUDFLARE_API_BASE}/accounts/acc1/workers/scripts/portato-relay`);
    expect(call.init.method).toBe('PUT');
    expectHeaders(call);
    expect(header(call, 'content-type')).toBeNull();
    expect(call.init.body).toBeInstanceOf(FormData);
    const form = call.init.body as FormData;
    expect([...form.keys()].sort()).toEqual(['metadata', 'relay.mjs']);
    const metadata = JSON.parse(form.get('metadata') as string) as Record<string, unknown>;
    expect(metadata).toEqual({
      main_module: 'relay.mjs',
      compatibility_date: '2026-12-01',
      bindings: [
        { type: 'durable_object_namespace', name: 'RELAY', class_name: 'RelayDurableObject' },
        { type: 'secret_text', name: 'HOST_KEY_SHA256', text: 'h'.repeat(64) },
        { type: 'secret_text', name: 'ACCESS_KEY_SHA256', text: 'a'.repeat(64) },
      ],
      migrations: { new_tag: 'v1', new_sqlite_classes: ['RelayDurableObject'] },
    });
    const module = form.get('relay.mjs') as File;
    expect(module.name).toBe('relay.mjs');
    expect(module.type).toBe('application/javascript+module');
    expect(await module.text()).toBe(upload.source);
    // The bytes on the wire: the module part's name and filename both match `main_module`.
    const wire = await new Response(form).text();
    expect(wire).toContain('Content-Disposition: form-data; name="relay.mjs"; filename="relay.mjs"');
    expect(wire).toContain('Content-Type: application/javascript+module');
  });

  it('leaves the migration out of a later upload, and escapes the path', async () => {
    const fake = fakeFetch(ok(null));
    await uploadRelayScript(api(fake), { ...upload, accountId: 'a/b', scriptName: 'x?y', withMigration: false });
    expect(fake.calls[0]!.url).toBe(`${CLOUDFLARE_API_BASE}/accounts/a%2Fb/workers/scripts/x%3Fy`);
    const metadata = JSON.parse((fake.calls[0]!.init.body as FormData).get('metadata') as string) as Record<
      string,
      unknown
    >;
    expect('migrations' in metadata).toBe(false);
    expect(metadata.bindings).toHaveLength(3);
  });

  it('turns on the workers.dev route without previews', async () => {
    const fake = fakeFetch(ok({ enabled: true, previews_enabled: false }));
    await enableScriptSubdomain(api(fake), 'acc1', 'portato-relay');
    const call = fake.calls[0]!;
    expect(call.url).toBe(`${CLOUDFLARE_API_BASE}/accounts/acc1/workers/scripts/portato-relay/subdomain`);
    expect(call.init.method).toBe('POST');
    expect(header(call, 'content-type')).toBe('application/json');
    expect(JSON.parse(call.init.body as string)).toEqual({ enabled: true, previews_enabled: false });
    expectHeaders(call);
  });

  it('tells whether the account has a script of this name: only a not-found answer means no', async () => {
    const fake = fakeFetch(ok({ bindings: [] }), fail(404, 10007), fail(400, 10007), fail(500, 10013));
    expect(await relayScriptExists(api(fake), 'acc1', 'portato-relay')).toBe(true);
    expect(fake.calls[0]!.url).toBe(`${CLOUDFLARE_API_BASE}/accounts/acc1/workers/scripts/portato-relay/settings`);
    expect(fake.calls[0]!.init.method).toBe('GET');
    expectHeaders(fake.calls[0]!);
    expect(await relayScriptExists(api(fake), 'acc1', 'portato-relay')).toBe(false);
    expect(await relayScriptExists(api(fake), 'acc1', 'portato-relay')).toBe(false);
    await expect(relayScriptExists(api(fake), 'acc1', 'portato-relay')).rejects.toMatchObject({ kind: 'other' });
  });

  it('deletes with force, and a script already gone is fine', async () => {
    const fake = fakeFetch(ok(null), fail(404, 10007), fail(400, 10007), fail(500, 10013));
    await deleteRelayScript(api(fake), 'acc1', 'portato-relay');
    expect(fake.calls[0]!.url).toBe(`${CLOUDFLARE_API_BASE}/accounts/acc1/workers/scripts/portato-relay?force=true`);
    expect(fake.calls[0]!.init.method).toBe('DELETE');
    expectHeaders(fake.calls[0]!);
    await deleteRelayScript(api(fake), 'acc1', 'portato-relay');
    await deleteRelayScript(api(fake), 'acc1', 'portato-relay');
    await expect(deleteRelayScript(api(fake), 'acc1', 'portato-relay')).rejects.toMatchObject({ kind: 'other' });
  });

  it('maps failures to kinds, with only the numeric codes of Cloudflare in the message', async () => {
    const errorOf = async (answer: Response | Error): Promise<CloudflareApiError> => {
      const error = await listCloudflareAccounts(api(fakeFetch(answer))).catch((e: unknown) => e);
      expect(error).toBeInstanceOf(CloudflareApiError);
      expect((error as Error).message).not.toContain('raw cloudflare text');
      return error as CloudflareApiError;
    };
    expect(await errorOf(fail(401))).toMatchObject({ kind: 'auth', status: 401, codes: [] });
    expect(await errorOf(fail(400, 9109))).toMatchObject({ kind: 'auth' });
    expect(await errorOf(fail(403, 10000, 10001))).toMatchObject({ kind: 'auth', codes: [10000, 10001] });
    expect((await errorOf(fail(403, 10000, 10001))).message).toBe(
      "Cloudflare did not accept Portato's access (codes 10000, 10001).",
    );
    expect(await errorOf(fail(429))).toMatchObject({ kind: 'limit', status: 429 });
    expect(await errorOf(fail(400, 1027))).toMatchObject({ kind: 'limit' });
    expect(await errorOf(new Response('<title>Error 1027</title>', { status: 500 }))).toMatchObject({ kind: 'limit' });
    expect(await errorOf(new Response('id ab1027cd', { status: 500 }))).toMatchObject({ kind: 'other' });
    expect(await errorOf(fail(404))).toMatchObject({ kind: 'not-found' });
    const migration = await errorOf(fail(412, 10079));
    expect(migration).toMatchObject({ kind: 'other', status: 412, codes: [10079] });
    expect(migration.message).toBe('Cloudflare refused the request (code 10079).');
    expect((await errorOf(new Response('', { status: 503 }))).message).toBe(
      'Cloudflare refused the request (HTTP 503).',
    );
    expect(await errorOf(new TypeError('fetch failed'))).toMatchObject({ kind: 'network', status: 0 });
    expect(await errorOf(new Response('not json', { status: 200 }))).toMatchObject({ kind: 'other', status: 200 });
    expect(await errorOf(json(200, { success: false, errors: [{ code: 10013 }] }))).toMatchObject({
      kind: 'other',
      codes: [10013],
    });
  });

  it('keeps the HTTP status of an answer whose body breaks: a refusal stays a refusal, a success stays unknown', async () => {
    const broken = (status: number): Response =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.error(new Error('connection reset'));
          },
        }),
        { status },
      );
    const errorOf = async (answer: Response): Promise<unknown> =>
      listCloudflareAccounts(api(fakeFetch(answer))).catch((e: unknown) => e);
    expect(await errorOf(broken(401))).toMatchObject({ kind: 'auth', status: 401 });
    expect(await errorOf(broken(429))).toMatchObject({ kind: 'limit', status: 429 });
    expect(await errorOf(broken(503))).toMatchObject({ kind: 'other', status: 503 });
    expect(await errorOf(broken(200))).toMatchObject({ kind: 'other', status: 200 });
    await expect(deleteRelayScript(api(fakeFetch(broken(404))), 'acct', 'portato-relay-x')).resolves.toBeUndefined();
    await expect(deleteRelayScript(api(fakeFetch(broken(401))), 'acct', 'portato-relay-x')).rejects.toMatchObject({
      kind: 'auth',
      status: 401,
    });
  });

  it('never sends a token that is not plain text', async () => {
    const fake = fakeFetch();
    await expect(listCloudflareAccounts({ token: 'a b\n', fetch: fake.fetch })).rejects.toMatchObject({ kind: 'auth' });
    expect(fake.calls).toHaveLength(0);
  });
});
