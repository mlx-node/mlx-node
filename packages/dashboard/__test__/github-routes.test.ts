/**
 * The three GitHub routes through `createDashboardRuntime({ github })`, with a scripted `gh`: request checks, the
 * answer keyed by the strings sent, and the seam with the page's types (`ui/src/lib/github-types.ts`).
 */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, expectTypeOf, it } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain } from '../src/api/dispatch.js';
import type * as Host from '../src/github/types.js';
import { GH_REFS_MAX as HOST_REFS_MAX, GH_REFS_PARAM as HOST_REFS_PARAM } from '../src/github/types.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import type * as Page from '../ui/src/lib/github-types.js';
import { GH_REFS_MAX, GH_REFS_PARAM } from '../ui/src/lib/github-types.js';
import {
  apiError,
  fakeGh,
  type FakeGh,
  type FakeGhScript,
  GH,
  issueOut,
  signedIn,
  signedOut,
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
    expectTypeOf<Page.GhRefsResponse>().branded.toEqualTypeOf<Host.GhRefsResponse>();
    expectTypeOf<Page.GhRefInfo>().branded.toEqualTypeOf<Host.GhRefInfo>();
    expectTypeOf<Page.GhRefKind>().branded.toEqualTypeOf<Host.GhRefKind>();
    expectTypeOf<Page.GhAuthKind>().branded.toEqualTypeOf<Host.GhAuthKind>();
    expectTypeOf<Page.GhAuthReason>().branded.toEqualTypeOf<Host.GhAuthReason>();
    expectTypeOf<typeof GH_REFS_MAX>().toEqualTypeOf<typeof HOST_REFS_MAX>();
    expectTypeOf<typeof GH_REFS_PARAM>().toEqualTypeOf<typeof HOST_REFS_PARAM>();
    expect([HOST_REFS_MAX, HOST_REFS_PARAM]).toEqual([GH_REFS_MAX, GH_REFS_PARAM]);
  });
});

describe('GET /api/github/auth', () => {
  it('answers the page its GhAuthState, field by field', async () => {
    start();
    const state = await body<Page.GhAuthState>(runtime!.call({ method: 'GET', path: '/api/github/auth' }));
    expect(Object.keys(state).sort()).toEqual(['checkedAt', 'kind', 'login', 'path', 'reason', 'version']);
    expect(state.kind).toBe('signed-in');
    expect(state.reason).toBeNull();
    expect(state.login).toBe('octocat');
    expect(state.path).toBe(GH);
    expect(state.version).toBe('2.105.0');
    expect(typeof state.checkedAt).toBe('number');
  });

  it('answers 503 when the context has no GitHub service', async () => {
    const ctx = { modelsDir: base, tracesDir: base, runtimeDir: base } as unknown as MainApiContext;
    const query = new URLSearchParams();
    for (const [method, pathname] of [
      ['GET', '/api/github/auth'],
      ['POST', '/api/github/auth/recheck'],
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

describe('GET /api/github/refs', () => {
  it('answers the page its GhRefsResponse, keyed by the strings sent', async () => {
    const gh = start({
      api: (endpoint) =>
        endpoint.endsWith('/security-advisories/GHSA-2mgv-3h6m-5c38')
          ? {
              ended: 'exit',
              code: 0,
              stdout: '{"severity":null,"state":"closed","summary":"Advisory request"}',
              stderr: '',
            }
          : issueOut(),
    });
    const sent = ['Cli/CLI/pull/1', 'cli/cli/issue/1', 'napi-rs/napi-rs/advisory/GHSA-2mgv-3h6m-5c38'];
    const answer = await body<Page.GhRefsResponse>(runtime!.call({ method: 'GET', path: refsPath(sent) }));
    expect(Object.keys(answer).sort()).toEqual(['auth', 'refs']);
    expect(answer.auth).toBe('signed-in');
    expect(Object.keys(answer.refs)).toEqual(sent);
    const pull: Page.GhRefInfo | null | undefined = answer.refs['Cli/CLI/pull/1'];
    expect(pull).toEqual({ kind: 'pull', status: 'open', title: 'Fix the scheduler deadlock' });
    expect(answer.refs['cli/cli/issue/1']).toEqual(pull);
    const advisory: Page.GhRefInfo | null | undefined = answer.refs['napi-rs/napi-rs/advisory/GHSA-2mgv-3h6m-5c38'];
    expect(advisory).toEqual({ kind: 'advisory', status: 'closed', severity: null, title: 'Advisory request' });
    expect(gh.apiRuns()).toBe(2);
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
    expect(gh.apiRuns()).toBe(1);
  });

  it('answers every key null with no lookup when signed out', async () => {
    const gh = start({ auth: () => signedOut() });
    const answer = await body<Page.GhRefsResponse>(
      runtime!.call({ method: 'GET', path: refsPath(['o/r/pull/1', 'o/r/commit/abcdef0']) }),
    );
    expect(answer).toEqual({ auth: 'signed-out', refs: { 'o/r/pull/1': null, 'o/r/commit/abcdef0': null } });
    expect(gh.apiRuns()).toBe(0);
  });

  it('gives a 404 ref the plain chip', async () => {
    start({ api: () => apiError('404') });
    const answer = await body<Page.GhRefsResponse>(runtime!.call({ method: 'GET', path: refsPath(['o/r/issue/404']) }));
    expect(answer.refs).toEqual({ 'o/r/issue/404': null });
  });

  it(`takes 1 to ${String(GH_REFS_MAX)} values`, async () => {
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
  });
});
