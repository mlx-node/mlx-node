/**
 * The GitHub routes through `createDashboardRuntime({ github })`, with a scripted `gh` and a scripted GitHub
 * API: request checks, the answer keyed by the strings sent, and the seam with the page's types
 * (`ui/src/lib/github-types.ts`).
 */

import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, expectTypeOf, it } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain } from '../src/api/dispatch.js';
import type * as Host from '../src/github/types.js';
import { GH_REFS_MAX as HOST_REFS_MAX, GH_REFS_PARAM as HOST_REFS_PARAM } from '../src/github/types.js';
import { createRemoteScopedRuntime, type PeerRuntime } from '../src/remote/scope.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import type * as Page from '../ui/src/lib/github-types.js';
import { GH_REFS_MAX, GH_REFS_PARAM } from '../ui/src/lib/github-types.js';
import {
  fakeGh,
  type FakeGh,
  type FakeGhScript,
  GH,
  json,
  NO_ADVISORY,
  NO_PULL,
  signedIn,
  signedOut,
  TOKEN,
} from './helpers/fake-gh.js';

let base: string;
let runtime: DashboardRuntime | undefined;

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'dash-github-'));
});

afterEach(async () => {
  await runtime?.close();
  runtime = undefined;
  rmSync(base, { recursive: true, force: true });
});

function start(script: FakeGhScript = {}): FakeGh {
  const gh = fakeGh(script);
  runtime = createDashboardRuntime({
    chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
    agentHome: join(base, 'agent-home'),
    dbPath: ':memory:',
    tracesDir: join(base, 'traces'),
    modelsDir: join(base, 'models'),
    inProcessWorker: true,
    github: gh.deps,
  });
  return gh;
}

function refsPath(keys: readonly string[]): string {
  const query = new URLSearchParams();
  for (const key of keys) query.append(GH_REFS_PARAM, key);
  return `/api/github/refs?${query.toString()}`;
}

async function body<T>(call: Promise<{ ok: boolean; status: number }>): Promise<T> {
  const response = await call;
  expect(response.status).toBe(200);
  return (response as unknown as { body: T }).body;
}

describe('GitHub routes: the page types', () => {
  it('are the host types', () => {
    expectTypeOf<Page.GhAuthState>().branded.toEqualTypeOf<Host.GhAuthState>();
    expectTypeOf<Page.GhAuthAnswer>().branded.toEqualTypeOf<Host.GhAuthAnswer>();
    expectTypeOf<Page.GhRefsResponse>().branded.toEqualTypeOf<Host.GhRefsResponse>();
    expectTypeOf<Page.GhRefInfo>().branded.toEqualTypeOf<Host.GhRefInfo>();
    expectTypeOf<Page.GhRefResult>().branded.toEqualTypeOf<Host.GhRefResult>();
    expectTypeOf<Page.GhLabel>().branded.toEqualTypeOf<Host.GhLabel>();
    expectTypeOf<Page.GhThreadDetail>().branded.toEqualTypeOf<Host.GhThreadDetail>();
    expectTypeOf<Page.GhRefKind>().branded.toEqualTypeOf<Host.GhRefKind>();
    expectTypeOf<Page.GhAuthKind>().branded.toEqualTypeOf<Host.GhAuthKind>();
    expectTypeOf<Page.GhAuthReason>().branded.toEqualTypeOf<Host.GhAuthReason>();
    expectTypeOf<typeof GH_REFS_MAX>().toEqualTypeOf<typeof HOST_REFS_MAX>();
    expectTypeOf<typeof GH_REFS_PARAM>().toEqualTypeOf<typeof HOST_REFS_PARAM>();
    expect([HOST_REFS_MAX, HOST_REFS_PARAM]).toEqual([GH_REFS_MAX, GH_REFS_PARAM]);
  });
});

describe('GET /api/github/auth', () => {
  it('answers the page its GhAuthAnswer, field by field', async () => {
    start();
    const state = await body<Page.GhAuthAnswer>(runtime!.call({ method: 'GET', path: '/api/github/auth' }));
    expect(Object.keys(state).sort()).toEqual([
      'checkedAt',
      'kind',
      'login',
      'path',
      'reason',
      'useInPersonal',
      'version',
    ]);
    expect(state.kind).toBe('signed-in');
    expect(state.reason).toBeNull();
    expect(state.login).toBe('octocat');
    expect(state.path).toBe(GH);
    expect(state.version).toBe('2.105.0');
    expect(state.useInPersonal).toBe(false);
    expect(typeof state.checkedAt).toBe('number');
  });

  it('answers 503 when the context has no GitHub service', async () => {
    const ctx = { modelsDir: base, tracesDir: base, runtimeDir: base } as unknown as MainApiContext;
    const query = new URLSearchParams();
    for (const [method, pathname] of [
      ['GET', '/api/github/auth'],
      ['POST', '/api/github/auth/recheck'],
      ['PUT', '/api/github/switches'],
      ['GET', '/api/github/refs'],
    ] as const) {
      const response = await dispatchMain(ctx, { method, pathname, query, body: null });
      expect(response.status).toBe(503);
      expect(response.ok ? '' : response.code).toBe('E_UNAVAILABLE');
    }
  });
});

describe('POST /api/github/auth/recheck', () => {
  it('checks again inside the window', async () => {
    let checks = 0;
    const gh = start({
      auth: () => {
        checks += 1;
        return checks === 1 ? signedOut() : signedIn('fresh');
      },
    });
    const first = await body<Page.GhAuthState>(runtime!.call({ method: 'GET', path: '/api/github/auth' }));
    expect(first).toMatchObject({ kind: 'signed-out', reason: 'no-account' });
    const again = await body<Page.GhAuthState>(runtime!.call({ method: 'GET', path: '/api/github/auth' }));
    expect(again).toEqual(first);
    const rechecked = await body<Page.GhAuthState>(runtime!.call({ method: 'POST', path: '/api/github/auth/recheck' }));
    expect(rechecked).toMatchObject({ kind: 'signed-in', login: 'fresh' });
    expect(gh.authRuns()).toBe(2);
  });

  it('takes no body', async () => {
    const gh = start();
    const response = await runtime!.call({ method: 'POST', path: '/api/github/auth/recheck', body: { force: true } });
    expect(response.status).toBe(400);
    expect(gh.calls).toHaveLength(0);
  });
});

describe('PUT /api/github/switches', () => {
  const put = (sent: unknown) => runtime!.call({ method: 'PUT', path: '/api/github/switches', body: sent });

  it('turns GitHub on for Personal, answers the sign-in state with it, and keeps it for the next start', async () => {
    start();
    expect(await body<Page.GhAuthAnswer>(put({ useInPersonal: true }))).toMatchObject({
      kind: 'signed-in',
      login: 'octocat',
      useInPersonal: true,
    });
    expect(JSON.parse(readFileSync(join(base, 'chat', 'github.json'), 'utf8'))).toEqual({
      version: 1,
      useInPersonal: true,
    });
    await runtime!.close();
    start();
    const auth = body<Page.GhAuthAnswer>(runtime!.call({ method: 'GET', path: '/api/github/auth' }));
    expect((await auth).useInPersonal).toBe(true);
    const again = body<Page.GhAuthAnswer>(runtime!.call({ method: 'POST', path: '/api/github/auth/recheck' }));
    expect((await again).useInPersonal).toBe(true);
    expect((await body<Page.GhAuthAnswer>(put({ useInPersonal: false }))).useInPersonal).toBe(false);
  });

  it('takes exactly its one field', async () => {
    const gh = start();
    for (const sent of [null, {}, [], { useInPersonal: 'yes' }, { useInPersonal: true, useInChat: true }]) {
      expect(await put(sent)).toMatchObject({ status: 400, code: 'E_BAD_REQUEST' });
    }
    expect(gh.calls).toHaveLength(0);
  });

  it('is refused to a paired device, which may still read the state and check again', async () => {
    const forwarded: string[] = [];
    const host: PeerRuntime = {
      call: async () => ({ ok: true, status: 200, body: {} }),
      callPeer: async (call) => {
        forwarded.push(call.path);
        return { ok: true, status: 200, body: {} };
      },
      subscribe: () => () => {},
      watchLive: () => () => {},
    };
    const scoped = createRemoteScopedRuntime(host);
    for (const path of ['/api/github/switches', '/api/github/auth/../switches']) {
      expect(await scoped.call({ method: 'PUT', path, body: { useInPersonal: true } })).toMatchObject({
        status: 403,
        code: 'E_FORBIDDEN',
      });
    }
    expect(forwarded).toEqual([]);
    await scoped.call({ method: 'GET', path: '/api/github/auth' });
    await scoped.call({ method: 'POST', path: '/api/github/auth/recheck' });
    expect(forwarded).toEqual(['/api/github/auth', '/api/github/auth/recheck']);
  });
});

describe('GET /api/github/refs', () => {
  it('answers the page its GhRefsResponse, keyed by the strings sent', async () => {
    const gh = start({
      rest: (url) =>
        url.pathname.endsWith('/security-advisories/GHSA-2mgv-3h6m-5c38')
          ? json({ severity: null, state: 'closed', summary: 'Advisory request' })
          : json({ message: 'Not Found' }, 404),
    });
    const sent = ['Cli/CLI/pull/1', 'cli/cli/issue/1', 'napi-rs/napi-rs/advisory/GHSA-2mgv-3h6m-5c38'];
    const answer = await body<Page.GhRefsResponse>(runtime!.call({ method: 'GET', path: refsPath(sent) }));
    expect(Object.keys(answer).sort()).toEqual(['auth', 'login', 'refs']);
    expect(answer.auth).toBe('signed-in');
    expect(Object.keys(answer.refs)).toEqual(sent);
    const pull: Page.GhRefResult | undefined = answer.refs['Cli/CLI/pull/1'];
    expect(pull).toEqual({
      status: 'rich',
      info: { kind: 'pull', status: 'open', title: 'Fix the scheduler deadlock', ...NO_PULL },
    });
    expect(answer.refs['cli/cli/issue/1']).toEqual(pull);
    const advisory: Page.GhRefResult | undefined = answer.refs['napi-rs/napi-rs/advisory/GHSA-2mgv-3h6m-5c38'];
    expect(advisory).toEqual({
      status: 'rich',
      info: { kind: 'advisory', status: 'closed', severity: null, title: 'Advisory request', ...NO_ADVISORY },
    });
    expect([gh.graphCalls.length, gh.restRuns()]).toEqual([1, 1]);
    expect(JSON.stringify(answer).includes(TOKEN)).toBe(false);
  });

  it('gives no entry to a value the scanner rejects, and keeps one entry per distinct string', async () => {
    const gh = start();
    const sent = ['o/r/pull/1', '__proto__', 'constructor', 'o/r/pull/01', '-o/r/pull/1', 'o/r/pull/1'];
    const answer = await body<Page.GhRefsResponse>(runtime!.call({ method: 'GET', path: refsPath(sent) }));
    expect(Object.keys(answer.refs)).toEqual(['o/r/pull/1']);
    for (const value of ['__proto__', 'constructor', 'o/r/pull/01', '-o/r/pull/1']) {
      expect(Object.hasOwn(answer.refs, value)).toBe(false);
    }
    expect(Object.getPrototypeOf(answer.refs)).toBe(Object.prototype);
    expect(gh.graphCalls).toHaveLength(1);
  });

  it('answers every key unasked, with no request, when signed out', async () => {
    const gh = start({ auth: () => signedOut() });
    const answer = await body<Page.GhRefsResponse>(
      runtime!.call({ method: 'GET', path: refsPath(['o/r/pull/1', 'o/r/commit/abcdef0']) }),
    );
    expect(answer).toEqual({
      auth: 'signed-out',
      login: null,
      refs: { 'o/r/pull/1': { status: 'unasked' }, 'o/r/commit/abcdef0': { status: 'unasked' } },
    });
    expect(gh.requests).toHaveLength(0);
  });

  it('answers a ref GitHub does not have as missing', async () => {
    start({ graphql: () => json({ data: { r0: null }, errors: [{ type: 'NOT_FOUND', path: ['r0'] }] }) });
    const answer = await body<Page.GhRefsResponse>(runtime!.call({ method: 'GET', path: refsPath(['o/r/issue/404']) }));
    expect(answer.refs).toEqual({ 'o/r/issue/404': { status: 'missing' } });
  });

  it(`takes 1 to ${String(GH_REFS_MAX)} values, and asks GitHub once for ${String(GH_REFS_MAX)}`, async () => {
    const gh = start();
    const none = await runtime!.call({ method: 'GET', path: '/api/github/refs' });
    expect(none.status).toBe(400);
    expect(none.ok ? '' : none.code).toBe('E_BAD_REQUEST');
    const keys = Array.from({ length: GH_REFS_MAX + 1 }, (_, n) => `o/r/pull/${String(n + 1)}`);
    const many = await runtime!.call({ method: 'GET', path: refsPath(keys) });
    expect(many.status).toBe(400);
    expect(gh.calls).toHaveLength(0);
    const answer = await body<Page.GhRefsResponse>(
      runtime!.call({ method: 'GET', path: refsPath(keys.slice(0, GH_REFS_MAX)) }),
    );
    expect(Object.keys(answer.refs)).toHaveLength(GH_REFS_MAX);
    expect(gh.graphCalls).toHaveLength(1);
    expect(gh.graphCalls[0]!.aliases).toHaveLength(GH_REFS_MAX);
  });
});
