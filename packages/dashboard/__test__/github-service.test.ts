/**
 * The GitHub service (`src/github/service.ts`, `api.ts`, `graphql.ts`, `env.ts`): the `gh` argument arrays and env,
 * the sign-in check with its token, `hosts.yml` and Recheck, the one GraphQL request per batch, the REST advisory
 * request, redirects, deadlines, refusals, the 401 retry, and the token staying where it belongs. A scripted `gh`, a
 * scripted `fetch` and a fake clock; no real `gh` runs and no request leaves the process.
 */

import { inspect } from 'node:util';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { BODY_MAX, GRAPHQL_URL } from '../src/github/api.js';
import { ghEnv, hostsFile } from '../src/github/env.js';
import { buildQuery } from '../src/github/graphql.js';
import { parseRefKey } from '../src/github/ref.js';
import { GithubService } from '../src/github/service.js';
import type { GhRefResult, GhRefsResponse } from '../src/github/types.js';
import {
  commitNode,
  deferred,
  exit,
  fakeGh,
  type FakeGhScript,
  GH,
  graphAnswer,
  type GraphCall,
  hang,
  issueNode,
  json,
  LOGIN_PATH,
  NO_ADVISORY,
  NO_COMMIT,
  NO_PULL,
  NO_RELEASE,
  NO_REPO,
  NO_THREAD,
  pullNode,
  releaseNode,
  signedIn,
  signedOut,
  TOKEN,
  TOKEN_2,
} from './helpers/fake-gh.js';

const MIN = 60_000;
const GHSA = 'GHSA-2mgv-3h6m-5c38';
const ADVISORY_KEY = `napi-rs/napi-rs/advisory/${GHSA}`;
const ADVISORY_URL = `https://api.github.com/repos/napi-rs/napi-rs/security-advisories/${GHSA}`;
const RICH_PULL: GhRefResult = {
  status: 'rich',
  info: { kind: 'pull', status: 'open', title: 'Fix the scheduler deadlock', ...NO_PULL },
};
const FAILED: GhRefResult = { status: 'failed' };
const MISSING: GhRefResult = { status: 'missing' };

const BAD_CREDENTIALS = () => json({ message: 'Bad credentials', status: '401' }, 401);
const refusedHost = () =>
  exit(
    '{"hosts":{"github.com":[{"state":"error","error":"HTTP 401: Bad credentials (https://api.github.com/)","active":true,"host":"github.com","login":"octocat"}]}}\n',
  );

function graph(nodeOf: (id: unknown) => unknown, errors?: unknown[], headers?: Record<string, string>) {
  return (call: GraphCall) => graphAnswer(call, (alias) => nodeOf(alias.id), errors, headers);
}

function service(script: FakeGhScript = {}, extra = {}) {
  const gh = fakeGh(script, extra);
  return { gh, github: new GithubService(gh.deps) };
}

describe('the sign-in check', () => {
  it('runs these three arrays with these deadlines, the token last', async () => {
    const { gh, github } = service();
    expect(await github.auth()).toMatchObject({ kind: 'signed-in', login: 'octocat', path: GH, version: '2.105.0' });
    expect(gh.calls.map((call) => [call.bin, call.args, call.timeoutMs])).toEqual([
      [GH, ['--version'], 3_000],
      [GH, ['auth', 'status', '--hostname', 'github.com', '--active', '--json', 'hosts'], 10_000],
      [GH, ['auth', 'token', '--hostname', 'github.com'], 5_000],
    ]);
  });

  it('reads no token when the check finds no sign-in', async () => {
    const { gh, github } = service({ auth: () => signedOut() });
    expect(await github.auth()).toMatchObject({ kind: 'signed-out', reason: 'no-account' });
    expect(gh.tokenRuns()).toBe(0);
  });

  it.each([
    ['gh has no token (a locked keychain)', () => exit('', 'no oauth token found for github.com\n', 1)],
    ['an empty line', () => exit('\n')],
    ['two lines', () => exit(`${TOKEN}\n${TOKEN_2}\n`)],
    ['a line with a space', () => exit('gho_a b\n')],
  ])('reads %s as a refused token and asks nothing, never anonymously', async (_what, token) => {
    const { gh, github } = service({ token });
    expect(await github.auth()).toMatchObject({ kind: 'signed-out', reason: 'bad-token', login: 'octocat' });
    expect(await github.refs(['o/r/pull/1'])).toEqual({
      auth: 'signed-out',
      login: null,
      refs: { 'o/r/pull/1': { status: 'unasked' } },
    });
    expect(gh.requests).toHaveLength(0);
  });

  it('reads a token run that times out or does not start as a failed check', async () => {
    const slow = service({ token: () => ({ ended: 'timeout', code: null, stdout: '', stderr: '' }) });
    expect(await slow.github.auth()).toMatchObject({ kind: 'error', reason: 'timeout', login: 'octocat' });
    const broken = service({ token: () => ({ ended: 'error', code: null, stdout: '', stderr: '' }) });
    expect(await broken.github.auth()).toMatchObject({ kind: 'error', reason: 'failed' });
    expect(await broken.github.refs(['o/r/pull/1'])).toEqual({
      auth: 'error',
      login: null,
      refs: { 'o/r/pull/1': { status: 'unasked' } },
    });
    expect(broken.gh.requests).toHaveLength(0);
  });

  it('keeps a definite answer 30 minutes, the token with it', async () => {
    const { gh, github } = service();
    await github.refs(['o/r/pull/1']);
    gh.advance(30 * MIN - 1);
    await github.refs(['o/r/pull/2']);
    expect([gh.authRuns(), gh.tokenRuns()]).toEqual([1, 1]);
    gh.advance(2);
    await github.refs(['o/r/pull/3']);
    expect([gh.authRuns(), gh.tokenRuns()]).toEqual([2, 2]);
  });

  it('keeps a refused token 30 minutes and a network failure 1 minute', async () => {
    const refused = service({ auth: refusedHost });
    expect(await refused.github.auth()).toMatchObject({ kind: 'signed-out', reason: 'bad-token' });
    refused.gh.advance(30 * MIN - 1);
    await refused.github.auth();
    expect(refused.gh.authRuns()).toBe(1);

    const offline = service({
      auth: () =>
        exit(
          '{"hosts":{"github.com":[{"state":"error","error":"Get \\"https://api.github.com/\\": proxyconnect tcp: dial tcp 127.0.0.1:9: connect: connection refused","active":true,"host":"github.com","login":"someone"}]}}\n',
        ),
    });
    expect(await offline.github.auth()).toMatchObject({ kind: 'error', reason: 'failed', login: 'someone' });
    offline.gh.advance(MIN - 1);
    await offline.github.auth();
    expect(offline.gh.authRuns()).toBe(1);
    offline.gh.advance(2);
    await offline.github.auth();
    expect(offline.gh.authRuns()).toBe(2);
  });

  it('keeps a timeout 1 minute', async () => {
    const { gh, github } = service({ auth: () => ({ ended: 'timeout', code: null, stdout: '', stderr: '' }) });
    expect(await github.auth()).toMatchObject({ kind: 'error', reason: 'timeout' });
    gh.advance(MIN + 1);
    await github.auth();
    expect(gh.authRuns()).toBe(2);
  });

  it('makes one check for two callers at once', async () => {
    const { gh, github } = service();
    const [a, b] = await Promise.all([github.auth(), github.auth()]);
    expect(a).toBe(b);
    expect(gh.calls).toHaveLength(3);
  });

  it('reads no gh on PATH as not installed, with no run and no request', async () => {
    const { gh, github } = service({}, { find: async () => null });
    expect(await github.auth()).toMatchObject({ kind: 'not-installed', reason: null, path: null, version: null });
    expect(await github.refs(['o/r/pull/1'])).toEqual({
      auth: 'not-installed',
      login: null,
      refs: { 'o/r/pull/1': { status: 'unasked' } },
    });
    expect(gh.calls).toHaveLength(0);
    expect(gh.requests).toHaveLength(0);
  });

  it('reads a gh --version that fails as a failed check', async () => {
    const { github } = service({ version: () => exit('', 'boom', 1) });
    expect(await github.auth()).toMatchObject({ kind: 'error', reason: 'failed', path: GH });
  });

  it('looks for gh on the env PATH it builds', async () => {
    const find = vi.fn(async () => GH);
    await service({}, { find }).github.auth();
    expect(find).toHaveBeenCalledWith('gh', `${LOGIN_PATH}:/usr/bin:/bin`, { platform: 'darwin' });
  });
});

describe("gh's hosts.yml", () => {
  it('is found as gh finds its config folder', () => {
    const home = { HOME: '/Users/u' };
    expect(hostsFile(home, 'darwin')).toBe('/Users/u/.config/gh/hosts.yml');
    expect(hostsFile({ ...home, XDG_CONFIG_HOME: '/x' }, 'darwin')).toBe('/x/gh/hosts.yml');
    expect(hostsFile({ ...home, XDG_CONFIG_HOME: '/x', GH_CONFIG_DIR: '/g' }, 'darwin')).toBe('/g/hosts.yml');
    expect(hostsFile({ ...home, APPDATA: '/a' }, 'darwin')).toBe('/Users/u/.config/gh/hosts.yml');
  });

  it("is the file the service watches, under gh's env", async () => {
    const hostsMtime = vi.fn(async () => 7);
    await service({}, { base: { HOME: '/Users/u', GH_CONFIG_DIR: '/Users/u/.gh' }, hostsMtime }).github.auth();
    expect(hostsMtime).toHaveBeenCalledWith('/Users/u/.gh/hosts.yml');
  });

  it('checks the sign-in again when it changes, and not otherwise', async () => {
    const { gh, github } = service();
    await github.auth();
    await github.auth();
    expect(gh.authRuns()).toBe(1);
    gh.touchHosts();
    await github.auth();
    expect([gh.authRuns(), gh.tokenRuns()]).toEqual([2, 2]);
    await github.refs(['o/r/pull/1']);
    expect(gh.authRuns()).toBe(2);
  });

  it('stops the lookups at once on a logout', async () => {
    let out = false;
    const { gh, github } = service({ auth: () => (out ? signedOut() : signedIn()) });
    expect((await github.refs(['o/r/pull/1'])).refs['o/r/pull/1']).toEqual(RICH_PULL);
    out = true;
    gh.touchHosts();
    expect(await github.refs(['o/r/pull/1'])).toEqual({
      auth: 'signed-out',
      login: null,
      refs: { 'o/r/pull/1': { status: 'unasked' } },
    });
    expect(gh.graphCalls).toHaveLength(1);
  });

  it('asks with the new account after a switch', async () => {
    let login = 'alice';
    const { gh, github } = service({
      auth: () => signedIn(login),
      token: () => exit(`${login === 'alice' ? TOKEN : TOKEN_2}\n`),
    });
    await github.refs(['o/r/pull/1']);
    login = 'bob';
    gh.touchHosts();
    expect(await github.auth()).toMatchObject({ login: 'bob' });
    await github.refs(['o/r/pull/1']);
    expect(gh.requests.map((request) => request.headers.authorization)).toEqual([
      `Bearer ${TOKEN}`,
      `Bearer ${TOKEN_2}`,
    ]);
  });

  it('is read before gh runs, so a change during the check is seen by the next call', async () => {
    let first = true;
    const holder: { touch?: () => void } = {};
    const { gh, github } = service({
      auth: () => {
        if (first) holder.touch?.();
        first = false;
        return signedIn();
      },
    });
    holder.touch = gh.touchHosts;
    await github.auth();
    await github.auth();
    await github.auth();
    expect(gh.authRuns()).toBe(2);
  });
});

describe('ghEnv', () => {
  const base = {
    HOME: '/Users/u',
    PATH: '/usr/bin:/bin:/opt/homebrew/bin',
    USER: 'u',
    LOGNAME: 'u',
    TMPDIR: '/var/folders/t/',
    GH_CONFIG_DIR: '/Users/u/.gh',
    XDG_CONFIG_HOME: '/Users/u/.config',
    HTTPS_PROXY: 'http://proxy:8080',
    no_proxy: 'localhost',
    SSL_CERT_FILE: '/etc/ca.pem',
    GH_TOKEN: 'ghp_a',
    GITHUB_TOKEN: 'ghp_b',
    GH_ENTERPRISE_TOKEN: 'ghp_c',
    GITHUB_ENTERPRISE_TOKEN: 'ghp_d',
    GH_HOST: 'example.com',
    GH_REPO: 'o/r',
    GH_DEBUG: 'api',
    EXA_API_KEY: 'exa',
    NODE_OPTIONS: '--inspect',
  };

  it('builds the env from nothing, login PATH first', () => {
    expect(ghEnv(base, '/fallback', '/opt/homebrew/bin:/Users/u/.local/bin', 'darwin')).toEqual({
      HOME: '/Users/u',
      PATH: '/opt/homebrew/bin:/Users/u/.local/bin:/usr/bin:/bin',
      USER: 'u',
      LOGNAME: 'u',
      TMPDIR: '/var/folders/t/',
      GH_CONFIG_DIR: '/Users/u/.gh',
      XDG_CONFIG_HOME: '/Users/u/.config',
      HTTPS_PROXY: 'http://proxy:8080',
      no_proxy: 'localhost',
      SSL_CERT_FILE: '/etc/ca.pem',
      LC_ALL: 'C',
      NO_COLOR: '1',
      GH_PROMPT_DISABLED: '1',
      GH_NO_UPDATE_NOTIFIER: '1',
      GH_NO_EXTENSION_UPDATE_NOTIFIER: '1',
      GH_TELEMETRY: 'false',
    });
  });

  it('falls back to the given home, and keeps the inherited PATH with no login PATH', () => {
    const env = ghEnv({ PATH: '/usr/bin' }, '/fallback', null, 'darwin');
    expect(env.HOME).toBe('/fallback');
    expect(env.PATH).toBe('/usr/bin');
  });

  it('passes the Windows folders only on win32, with the inherited Path', () => {
    const win = { Path: 'C:\\gh', APPDATA: 'C:\\a', USERPROFILE: 'C:\\u', GH_TOKEN: 'x' };
    expect(ghEnv(win, 'C:\\u', '/ignored', 'win32')).toMatchObject({
      PATH: 'C:\\gh',
      APPDATA: 'C:\\a',
      USERPROFILE: 'C:\\u',
    });
    expect(ghEnv(win, 'C:\\u', null, 'win32')).not.toHaveProperty('GH_TOKEN');
    expect(ghEnv(win, '/u', null, 'darwin')).not.toHaveProperty('APPDATA');
  });

  it('is the env every run gets, with no token in it', async () => {
    const { gh, github } = service();
    await github.refs(['o/r/pull/1']);
    expect(gh.calls).toHaveLength(3);
    for (const call of gh.calls) {
      expect(call.env).toEqual(ghEnv(gh.deps.base!, '/Users/u', LOGIN_PATH, 'darwin'));
      expect(call.env).not.toHaveProperty('GH_TOKEN');
      expect(call.env).not.toHaveProperty('EXA_API_KEY');
      expect(JSON.stringify(call.env).includes(TOKEN)).toBe(false);
      expect(call.env.PATH.startsWith(LOGIN_PATH)).toBe(true);
    }
  });
});

describe('Recheck', () => {
  it('checks again inside the window, reads the token again, and the next batch uses it', async () => {
    let tokens = 0;
    const { gh, github } = service({
      token: () => {
        tokens += 1;
        return exit(`${tokens === 1 ? TOKEN : TOKEN_2}\n`);
      },
    });
    await github.refs(['o/r/pull/1']);
    expect(gh.authRuns()).toBe(1);
    await github.recheck();
    expect([gh.authRuns(), gh.tokenRuns()]).toEqual([2, 2]);
    await github.refs(['o/r/pull/1']);
    expect(gh.authRuns()).toBe(2);
    expect(gh.requests.map((request) => request.headers.authorization)).toEqual([
      `Bearer ${TOKEN}`,
      `Bearer ${TOKEN_2}`,
    ]);
  });

  it('never answers from a check that started before it, and two rechecks share the new check', async () => {
    const first = deferred<ReturnType<typeof signedOut>>();
    let checks = 0;
    const { gh, github } = service({
      auth: () => {
        checks += 1;
        return checks === 1 ? first.promise : signedIn('fresh');
      },
    });
    const old = github.auth();
    await vi.waitFor(() => expect(gh.authRuns()).toBe(1));
    const a = github.recheck();
    const b = github.recheck();
    await Promise.resolve();
    expect(gh.authRuns()).toBe(1);
    first.resolve(signedOut());
    expect(await old).toMatchObject({ kind: 'signed-out' });
    expect(await a).toMatchObject({ kind: 'signed-in', login: 'fresh' });
    expect(await b).toMatchObject({ kind: 'signed-in', login: 'fresh' });
    expect(gh.authRuns()).toBe(2);
    expect(gh.calls.map((call) => call.args.slice(0, 2).join(' '))).toEqual([
      '--version',
      'auth status',
      '--version',
      'auth status',
      'auth token',
    ]);
    expect(await github.auth()).toMatchObject({ kind: 'signed-in', login: 'fresh' });
    expect(gh.authRuns()).toBe(2);
  });
});

describe('the GraphQL batch', () => {
  it('pins the query: an alias per lookup, every value a variable', () => {
    const keys = ['oxc-project/oxc/pull/91', 'cli/cli/commit/AEC3808', 'o/r/release/@s/p@1.0.0'];
    const lookups = keys.map((key) => {
      const parts = parseRefKey(key);
      if (parts === null || parts.kind === 'advisory') throw new Error(key);
      return parts;
    });
    expect(buildQuery(lookups)).toEqual({
      query:
        'query($o0: String!, $n0: String!, $k0: Int!, $o1: String!, $n1: String!, $s1: String!, $o2: String!, $n2: String!, $t2: String!) {\n' +
        '  r0: repository(owner: $o0, name: $n0) { issueOrPullRequest(number: $k0) { __typename ...P ...I } }\n' +
        '  r1: repository(owner: $o1, name: $n1) { object(expression: $s1) { __typename ...C } }\n' +
        '  r2: repository(owner: $o2, name: $n2) { release(tagName: $t2) { __typename ...R } }\n' +
        '}\n' +
        'fragment P on PullRequest { title state isDraft merged mergedAt closedAt createdAt author { __typename login } labels(first: 10) { nodes { name color } } body additions deletions }\n' +
        'fragment I on Issue { title state stateReason createdAt closedAt author { __typename login } labels(first: 10) { nodes { name color } } body }\n' +
        'fragment C on Commit { message committedDate additions deletions author { name user { login } } }\n' +
        'fragment R on Release { name tagName isDraft isPrerelease isLatest createdAt publishedAt author { __typename login } description }\n',
      variables: {
        o0: 'oxc-project',
        n0: 'oxc',
        k0: 91,
        o1: 'cli',
        n1: 'cli',
        s1: 'aec3808',
        o2: 'o',
        n2: 'r',
        t2: '@s/p@1.0.0',
      },
    });
  });

  it('sends one POST to api.github.com for pull requests, issues and commits, with the token', async () => {
    const { gh, github } = service();
    const keys = ['oxc-project/oxc/pull/91', 'cli/cli/issue/7', 'cli/cli/commit/AEC3808'];
    const answer = await github.refs(keys);
    expect(Object.keys(answer.refs)).toEqual(keys);
    expect(gh.requests).toHaveLength(1);
    const [call] = gh.graphCalls;
    expect(call!.request).toMatchObject({ url: GRAPHQL_URL, method: 'POST', redirect: 'manual' });
    expect(call!.request.signal).toBeInstanceOf(AbortSignal);
    expect(call!.request.headers).toEqual({
      authorization: `Bearer ${TOKEN}`,
      accept: 'application/vnd.github+json',
      'content-type': 'application/json',
      'user-agent': 'mlx-node',
      'x-github-api-version': '2022-11-28',
    });
    expect(call!.variables).toEqual({
      o0: 'oxc-project',
      n0: 'oxc',
      k0: 91,
      o1: 'cli',
      n1: 'cli',
      k1: 7,
      o2: 'cli',
      n2: 'cli',
      s2: 'aec3808',
    });
    for (const value of ['oxc-project', 'aec3808', TOKEN]) expect(call!.query.includes(value)).toBe(false);
  });

  it('sends only the fragments its aliases use', async () => {
    const { gh, github } = service();
    await github.refs(['o/r/pull/1']);
    await github.refs(['o/r/commit/abcdef0']);
    await github.refs(['o/r/release/v1']);
    const [threads, commits, releases] = gh.graphCalls.map((call) => call.query);
    expect([
      threads!.includes('fragment P '),
      threads!.includes('fragment I '),
      threads!.includes('fragment C '),
    ]).toEqual([true, true, false]);
    expect([
      commits!.includes('fragment P '),
      commits!.includes('fragment I '),
      commits!.includes('fragment C '),
    ]).toEqual([false, false, true]);
    expect(['P', 'I', 'C', 'R'].filter((name) => releases!.includes(`fragment ${name} `))).toEqual(['R']);
    expect([threads, commits].some((query) => query!.includes('fragment R '))).toBe(false);
  });

  it('asks once for pull and issue of one number and for two spellings of a repository', async () => {
    const { gh, github } = service();
    const sent = ['Cli/CLI/pull/1', 'cli/cli/issue/1', 'cli/cli/pull/1'];
    const answer = await github.refs(sent);
    expect(gh.graphCalls[0]!.aliases).toHaveLength(1);
    expect(answer.refs).toEqual(Object.fromEntries(sent.map((key) => [key, RICH_PULL])));
  });

  it('keeps no answer: a key asked again is asked again', async () => {
    const { gh, github } = service();
    await github.refs(['o/r/pull/1']);
    await github.refs(['o/r/pull/1']);
    expect(gh.graphCalls).toHaveLength(2);
  });

  const created = '2026-11-03T09:15:00Z';
  const cases: Array<[string, string, unknown, GhRefResult]> = [
    ['an open pull request', 'o/r/pull/1', pullNode(), RICH_PULL],
    [
      'a draft pull request with its line counts',
      'o/r/pull/1',
      pullNode({ isDraft: true, additions: 12, deletions: 3 }),
      {
        status: 'rich',
        info: {
          kind: 'pull',
          status: 'draft',
          title: 'Fix the scheduler deadlock',
          ...NO_PULL,
          additions: 12,
          deletions: 3,
        },
      },
    ],
    [
      'a MERGED pull request',
      'o/r/pull/1',
      pullNode({ state: 'MERGED', merged: true, mergedAt: created }),
      {
        status: 'rich',
        info: {
          kind: 'pull',
          status: 'merged',
          title: 'Fix the scheduler deadlock',
          ...NO_PULL,
          endedAt: Date.UTC(2026, 10, 3, 9, 15),
        },
      },
    ],
    [
      'a CLOSED pull request',
      'o/r/pull/1',
      pullNode({ state: 'CLOSED', closedAt: created }),
      {
        status: 'rich',
        info: {
          kind: 'pull',
          status: 'closed',
          title: 'Fix the scheduler deadlock',
          ...NO_PULL,
          endedAt: Date.UTC(2026, 10, 3, 9, 15),
        },
      },
    ],
    [
      'an open issue',
      'o/r/issue/1',
      issueNode(),
      { status: 'rich', info: { kind: 'issue', status: 'open', title: 'Fix the scheduler deadlock', ...NO_THREAD } },
    ],
    [
      'a completed issue',
      'o/r/issue/1',
      issueNode({ state: 'CLOSED', stateReason: 'COMPLETED' }),
      {
        status: 'rich',
        info: { kind: 'issue', status: 'completed', title: 'Fix the scheduler deadlock', ...NO_THREAD },
      },
    ],
    [
      'a not planned issue',
      'o/r/issue/1',
      issueNode({ state: 'CLOSED', stateReason: 'NOT_PLANNED' }),
      {
        status: 'rich',
        info: { kind: 'issue', status: 'not-planned', title: 'Fix the scheduler deadlock', ...NO_THREAD },
      },
    ],
    [
      'a duplicate issue',
      'o/r/issue/1',
      issueNode({ state: 'CLOSED', stateReason: 'DUPLICATE' }),
      {
        status: 'rich',
        info: { kind: 'issue', status: 'not-planned', title: 'Fix the scheduler deadlock', ...NO_THREAD },
      },
    ],
    [
      'a pull request a bot opened',
      'o/r/pull/1',
      pullNode({ author: { __typename: 'Bot', login: 'dependabot' } }),
      {
        status: 'rich',
        info: {
          kind: 'pull',
          status: 'open',
          title: 'Fix the scheduler deadlock',
          ...NO_PULL,
          author: 'dependabot[bot]',
        },
      },
    ],
    [
      'an issue a bot opened',
      'o/r/issue/1',
      issueNode({ author: { __typename: 'Bot', login: 'renovate' } }),
      {
        status: 'rich',
        info: {
          kind: 'issue',
          status: 'open',
          title: 'Fix the scheduler deadlock',
          ...NO_THREAD,
          author: 'renovate[bot]',
        },
      },
    ],
    [
      'a /pull/ address GitHub answers as an issue',
      'o/r/pull/9',
      issueNode(),
      { status: 'rich', info: { kind: 'issue', status: 'open', title: 'Fix the scheduler deadlock', ...NO_THREAD } },
    ],
    [
      'a commit a bot made',
      'o/r/commit/abcdef0',
      commitNode({
        message: 'chore(deps): bump x\n\nBumps x.',
        author: { name: 'renovate[bot]', user: { login: 'renovate[bot]' } },
        committedDate: created,
        additions: 3,
        deletions: 1,
      }),
      {
        status: 'rich',
        info: {
          kind: 'commit',
          title: 'chore(deps): bump x',
          author: 'renovate[bot]',
          committedAt: Date.UTC(2026, 10, 3, 9, 15),
          additions: 3,
          deletions: 1,
          excerpt: 'Bumps x.',
        },
      },
    ],
    [
      'a commit by a short id',
      'o/r/commit/ABCDEF0',
      commitNode(),
      { status: 'rich', info: { kind: 'commit', title: 'Add a thing', ...NO_COMMIT } },
    ],
    ['a commit id GitHub does not know (null, no error)', 'o/r/commit/0000000', null, MISSING],
    ['a commit id that names a tree', 'o/r/commit/abcdef0', { __typename: 'Tree' }, MISSING],
    [
      'the latest release, by a scoped tag',
      'o/r/release/@s/p@1.0.0',
      releaseNode({ name: null, tagName: '@s/p@1.0.0', isLatest: true, publishedAt: created }),
      {
        status: 'rich',
        info: {
          kind: 'release',
          status: 'latest',
          title: '@s/p@1.0.0',
          ...NO_RELEASE,
          publishedAt: Date.UTC(2026, 10, 3, 9, 15),
        },
      },
    ],
    ['a tag with no release (null, no error)', 'o/r/release/v0', null, MISSING],
    ['a node that does not read', 'o/r/pull/1', pullNode({ title: '' }), FAILED],
  ];

  it.each(cases)('reads %s', async (_what, key, node, result) => {
    const { gh, github } = service({ graphql: graph(() => node) });
    expect(await github.refs([key])).toEqual({ auth: 'signed-in', login: 'octocat', refs: { [key]: result } });
    expect(gh.restRuns()).toBe(0);
  });

  it('passes a short commit id to object(expression:) as written, lower-cased', async () => {
    const { gh, github } = service();
    await github.refs(['o/r/commit/ABCDEF0']);
    expect(gh.graphCalls[0]!.aliases[0]).toMatchObject({ kind: 'commit', id: 'abcdef0' });
  });

  it('maps each alias error by path[0], and a node that reads wins over an error under it', async () => {
    const keys = ['o/gone/pull/1', 'o/r/issue/404', 'sso/r/pull/1', 'o/r/pull/429', 'o/r/pull/500', 'o/r/pull/6'];
    const errors = [
      { type: 'NOT_FOUND', path: ['r0'], message: "Could not resolve to a Repository with the name 'o/gone'." },
      { type: 'NOT_FOUND', path: ['r1', 'issueOrPullRequest'], message: 'Could not resolve to an issue' },
      { type: 'FORBIDDEN', path: ['r2'], message: 'Resource protected by organization SAML enforcement.' },
      { type: 'RATE_LIMITED', path: ['r3', 'issueOrPullRequest'], message: 'API rate limit exceeded' },
      { type: 'SERVICE_UNAVAILABLE', path: ['r4'], message: 'Something went wrong' },
      { type: 'FORBIDDEN', path: ['r5', 'issueOrPullRequest', 'labels'], message: 'labels' },
    ];
    const nodes: Record<string, unknown> = { 404: null, 429: null, 500: null };
    const { github } = service({
      graphql: (call) =>
        graphAnswer(
          call,
          (alias) => (alias.repo === 'gone' || alias.owner === 'sso' ? NO_REPO : nodes[String(alias.id)]),
          errors,
          { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': '1764400600' },
        ),
    });
    expect((await github.refs(keys)).refs).toEqual({
      'o/gone/pull/1': MISSING,
      'o/r/issue/404': MISSING,
      'sso/r/pull/1': { status: 'refused', resetAt: null },
      'o/r/pull/429': { status: 'refused', resetAt: 1_764_400_600_000 },
      'o/r/pull/500': FAILED,
      'o/r/pull/6': RICH_PULL,
    });
  });

  const keys = ['o/r/pull/1', 'o/r/commit/abcdef0'];
  const allOf = (result: GhRefResult) => ({
    auth: 'signed-in',
    login: 'octocat',
    refs: { [keys[0]!]: result, [keys[1]!]: result },
  });

  it.each<[string, () => Response | Promise<Response>]>([
    ['a 500', () => json({ message: 'Server Error' }, 500)],
    ['a 502 page', () => new Response('<html>Bad Gateway</html>', { status: 502 })],
    ['a 200 that is not JSON', () => new Response('<html>', { status: 200 })],
    ['a query error (no data)', () => json({ errors: [{ message: 'Parse error on "}" (RCURLY)' }] })],
    ['data: null', () => json({ data: null, errors: [{ type: 'INTERNAL', message: 'x' }] })],
    ['a redirect (a POST follows none)', () => new Response(null, { status: 307, headers: { location: GRAPHQL_URL } })],
    ['a body past the cap', () => new Response(`"${'x'.repeat(BODY_MAX)}"`, { status: 200 })],
    ['a network failure', () => Promise.reject(new TypeError('fetch failed'))],
  ])('fails the whole batch on %s, one request', async (_what, reply) => {
    const { gh, github } = service({ graphql: reply });
    expect(await github.refs(keys)).toEqual(allOf(FAILED));
    expect(gh.requests).toHaveLength(1);
    expect(gh.authRuns()).toBe(1);
  });

  it('fails the whole batch when GitHub does not answer in time', async () => {
    const { github } = service({ graphql: (call) => hang(call.request) }, { fetchMs: 20 });
    expect(await github.refs(keys)).toEqual(allOf(FAILED));
  });

  it('fails the whole batch when the body stalls past the deadline', async () => {
    const { github } = service(
      {
        graphql: (call) =>
          new Response(
            new ReadableStream({
              start(controller) {
                controller.enqueue(new TextEncoder().encode('{"data":'));
                call.request.signal?.addEventListener('abort', () => controller.error(call.request.signal?.reason));
              },
            }),
          ),
      },
      { fetchMs: 20 },
    );
    expect(await github.refs(keys)).toEqual(allOf(FAILED));
  });

  it.each<[string, () => Response, number | null]>([
    [
      'a 403 with the limit spent',
      () =>
        json({ message: 'API rate limit exceeded' }, 403, {
          'x-ratelimit-remaining': '0',
          'x-ratelimit-reset': '1764400900',
        }),
      1_764_400_900_000,
    ],
    [
      'a 429 with retry-after',
      () => json({ message: 'secondary rate limit' }, 429, { 'retry-after': '30' }),
      1_764_400_030_000,
    ],
    [
      'a 403 for SAML SSO',
      () =>
        json({ message: 'Resource protected by organization SAML enforcement.' }, 403, {
          'x-github-sso': 'required; url=https://github.com/orgs/o/sso',
          'x-ratelimit-remaining': '4999',
        }),
      null,
    ],
    [
      'a RATE_LIMITED query error',
      () =>
        json({ errors: [{ type: 'RATE_LIMITED', message: 'API rate limit exceeded' }] }, 200, {
          'x-ratelimit-remaining': '0',
          'x-ratelimit-reset': '1764400900',
        }),
      1_764_400_900_000,
    ],
    [
      'a 403 with an unreadable reset',
      () => json({}, 403, { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': '9e9' }),
      null,
    ],
  ])('refuses the whole batch on %s, with the reset GitHub names', async (_what, reply, resetAt) => {
    const { github } = service({ graphql: reply });
    expect(await github.refs(keys)).toEqual(allOf({ status: 'refused', resetAt }));
  });
});

describe('advisories over REST', () => {
  it('reads the repository endpoint with one GET, beside the GraphQL request', async () => {
    const { gh, github } = service({
      rest: () =>
        json({
          ghsa_id: GHSA,
          summary: 'Advisory request',
          severity: 'high',
          state: 'published',
          author: { login: 'reporter' },
          published_at: '2026-11-02T00:00:00Z',
          cve_id: 'CVE-2026-12345',
        }),
    });
    const answer = await github.refs(['o/r/pull/1', ADVISORY_KEY]);
    expect(answer.refs[ADVISORY_KEY]).toEqual({
      status: 'rich',
      info: {
        kind: 'advisory',
        status: 'published',
        severity: 'high',
        title: 'Advisory request',
        ...NO_ADVISORY,
        author: 'reporter',
        publishedAt: Date.UTC(2026, 10, 2),
        cve: 'CVE-2026-12345',
      },
    });
    expect(answer.refs['o/r/pull/1']).toEqual(RICH_PULL);
    expect(gh.graphCalls).toHaveLength(1);
    const rest = gh.requests.find((request) => request.url !== GRAPHQL_URL)!;
    expect(rest).toMatchObject({ url: ADVISORY_URL, method: 'GET', body: null, redirect: 'manual' });
    expect(rest.headers.authorization).toBe(`Bearer ${TOKEN}`);
    expect(rest.headers).not.toHaveProperty('content-type');
  });

  it('sends no GraphQL request for a batch of advisories only', async () => {
    const { gh, github } = service();
    expect((await github.refs([ADVISORY_KEY])).refs[ADVISORY_KEY]).toEqual(MISSING);
    expect(gh.graphCalls).toHaveLength(0);
    expect(gh.restRuns()).toBe(1);
  });

  it.each<[string, () => Response, GhRefResult]>([
    ['404', () => json({ message: 'Not Found' }, 404), MISSING],
    ['410', () => json({ message: 'Gone' }, 410), MISSING],
    ['422', () => json({ message: 'Unprocessable' }, 422), MISSING],
    [
      '403',
      () => json({ message: 'Forbidden' }, 403, { 'x-ratelimit-remaining': '10' }),
      { status: 'refused', resetAt: null },
    ],
    [
      '429 with a reset',
      () =>
        json({ message: 'Too Many Requests' }, 429, {
          'x-ratelimit-remaining': '0',
          'x-ratelimit-reset': '1764401000',
        }),
      { status: 'refused', resetAt: 1_764_401_000_000 },
    ],
    ['500', () => json({ message: 'Server Error' }, 500), FAILED],
    ['a 200 that does not read', () => json({ summary: 's', state: 'open' }), FAILED],
  ])('reads %s', async (_what, reply, result) => {
    const { github } = service({ rest: reply });
    expect((await github.refs([ADVISORY_KEY])).refs[ADVISORY_KEY]).toEqual(result);
  });

  it('never sends a commit over REST: it goes in the GraphQL request, so no per_page cut is needed', async () => {
    const { gh, github } = service();
    await github.refs(['o/r/commit/abcdef0', 'o/r/commit/0123456789abcdef0123456789abcdef01234567']);
    expect(gh.restRuns()).toBe(0);
    expect(gh.graphCalls[0]!.aliases.map((alias) => alias.kind)).toEqual(['commit', 'commit']);
  });
});

describe('redirects', () => {
  const MOVED = `https://api.github.com/repositories/1/security-advisories/${GHSA}`;
  const advisory = () => json({ summary: 'Moved', state: 'published', severity: null });

  it('follows one on api.github.com, with the token', async () => {
    const { gh, github } = service({
      rest: (url) =>
        url.href === ADVISORY_URL ? new Response(null, { status: 301, headers: { location: MOVED } }) : advisory(),
    });
    expect((await github.refs([ADVISORY_KEY])).refs[ADVISORY_KEY]).toMatchObject({ status: 'rich' });
    expect(gh.requests.map((request) => [request.url, request.headers.authorization])).toEqual([
      [ADVISORY_URL, `Bearer ${TOKEN}`],
      [MOVED, `Bearer ${TOKEN}`],
    ]);
  });

  it('resolves a relative Location on api.github.com', async () => {
    const { gh, github } = service({
      rest: (url) =>
        url.href === ADVISORY_URL
          ? new Response(null, { status: 302, headers: { location: `/repositories/1/security-advisories/${GHSA}` } })
          : advisory(),
    });
    expect((await github.refs([ADVISORY_KEY])).refs[ADVISORY_KEY]).toMatchObject({ status: 'rich' });
    expect(gh.requests[1]!.url).toBe(MOVED);
  });

  it('follows at most two', async () => {
    let hop = 0;
    const { gh, github } = service({
      rest: () => {
        hop += 1;
        return new Response(null, { status: 308, headers: { location: `${MOVED}?hop=${String(hop)}` } });
      },
    });
    expect((await github.refs([ADVISORY_KEY])).refs[ADVISORY_KEY]).toEqual(FAILED);
    expect(gh.requests).toHaveLength(3);
  });

  it.each([
    ['another host', 'https://evil.example/repos/o/r'],
    ['plain http', 'http://api.github.com/repositories/1'],
    ['another port', 'https://api.github.com:8443/repositories/1'],
    ['a user in the address', 'https://user:pw@api.github.com/repositories/1'],
    ['a look-alike host', 'https://api.github.com.evil.example/repositories/1'],
  ])('does not follow one to %s, and sends nothing there', async (_what, location) => {
    const { gh, github } = service({ rest: () => new Response(null, { status: 301, headers: { location } }) });
    expect((await github.refs([ADVISORY_KEY])).refs[ADVISORY_KEY]).toEqual(FAILED);
    expect(gh.requests.map((request) => request.url)).toEqual([ADVISORY_URL]);
  });

  it('sends the token to api.github.com only', async () => {
    const { gh, github } = service({
      rest: () => new Response(null, { status: 301, headers: { location: 'https://evil.example/' } }),
    });
    await github.refs(['o/r/pull/1', 'o/r/commit/abcdef0', ADVISORY_KEY]);
    for (const request of gh.requests) expect(new URL(request.url).host).toBe('api.github.com');
  });
});

describe('a 401', () => {
  it('drops the token, checks the sign-in once and asks once more', async () => {
    let tokens = 0;
    const { gh, github } = service({
      token: () => {
        tokens += 1;
        return exit(`${tokens === 1 ? TOKEN : TOKEN_2}\n`);
      },
      graphql: (call) =>
        call.request.headers.authorization === `Bearer ${TOKEN}` ? BAD_CREDENTIALS() : graphAnswer(call),
    });
    expect(await github.refs(['o/r/pull/1'])).toEqual({
      auth: 'signed-in',
      login: 'octocat',
      refs: { 'o/r/pull/1': RICH_PULL },
    });
    expect([gh.authRuns(), gh.tokenRuns(), gh.graphCalls.length]).toEqual([2, 2, 2]);
    await github.refs(['o/r/pull/1']);
    expect(gh.authRuns()).toBe(2);
  });

  it('reads a second 401 as a refused token, kept until hosts.yml changes', async () => {
    let fixed = false;
    const { gh, github } = service({
      graphql: (call) => (fixed ? graphAnswer(call) : BAD_CREDENTIALS()),
    });
    expect(await github.refs(['o/r/pull/1', ADVISORY_KEY])).toEqual({
      auth: 'signed-out',
      login: null,
      refs: { 'o/r/pull/1': { status: 'unasked' }, [ADVISORY_KEY]: { status: 'unasked' } },
    });
    expect([gh.authRuns(), gh.graphCalls.length]).toEqual([2, 2]);
    expect(await github.auth()).toMatchObject({ kind: 'signed-out', reason: 'bad-token', login: 'octocat' });
    expect((await github.refs(['o/r/pull/1'])).refs['o/r/pull/1']).toEqual({ status: 'unasked' });
    expect([gh.authRuns(), gh.graphCalls.length]).toEqual([2, 2]);
    fixed = true;
    gh.touchHosts();
    expect((await github.refs(['o/r/pull/1'])).refs['o/r/pull/1']).toEqual(RICH_PULL);
    expect(gh.authRuns()).toBe(3);
  });

  it('stops when the check after it finds the token refused', async () => {
    let checks = 0;
    const { gh, github } = service({
      auth: () => {
        checks += 1;
        return checks === 1 ? signedIn() : refusedHost();
      },
      graphql: BAD_CREDENTIALS,
    });
    expect(await github.refs(['o/r/pull/1'])).toEqual({
      auth: 'signed-out',
      login: null,
      refs: { 'o/r/pull/1': { status: 'unasked' } },
    });
    expect([gh.graphCalls.length, gh.tokenRuns()]).toEqual([1, 1]);
  });

  it('counts on the advisory request too', async () => {
    let tokens = 0;
    const { gh, github } = service({
      token: () => {
        tokens += 1;
        return exit(`${tokens === 1 ? TOKEN : TOKEN_2}\n`);
      },
      rest: (_url, request) =>
        request.headers.authorization === `Bearer ${TOKEN}`
          ? BAD_CREDENTIALS()
          : json({ summary: 's', state: 'draft', severity: null }),
    });
    const answer = await github.refs(['o/r/pull/1', ADVISORY_KEY]);
    expect(answer.refs[ADVISORY_KEY]).toMatchObject({ status: 'rich' });
    expect(answer.refs['o/r/pull/1']).toEqual(RICH_PULL);
    expect([gh.authRuns(), gh.graphCalls.length, gh.restRuns()]).toEqual([2, 2, 2]);
  });

  it('makes one check for two batches that meet it at once', async () => {
    let tokens = 0;
    const { gh, github } = service({
      token: () => {
        tokens += 1;
        return exit(`${tokens === 1 ? TOKEN : TOKEN_2}\n`);
      },
      graphql: (call) =>
        call.request.headers.authorization === `Bearer ${TOKEN}` ? BAD_CREDENTIALS() : graphAnswer(call),
    });
    const [a, b] = await Promise.all([github.refs(['o/r/pull/1']), github.refs(['o/r/pull/2'])]);
    expect([a.refs['o/r/pull/1'], b.refs['o/r/pull/2']]).toEqual([RICH_PULL, RICH_PULL]);
    expect([gh.authRuns(), gh.tokenRuns(), gh.graphCalls.length]).toEqual([2, 2, 4]);
  });
});

describe('request', () => {
  const NOTIFICATIONS = { method: 'GET', url: 'https://api.github.com/notifications' } as const;

  it('answers with the status, the body and when a refusal ends, on the sign-in the lookups use', async () => {
    const headers = { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': '1764401000' };
    const { gh, github } = service({ rest: () => json({ message: 'slow' }, 403, headers) });
    await github.refs(['o/r/pull/1']);
    expect(await github.request(NOTIFICATIONS)).toEqual({
      kind: 'answer',
      status: 403,
      body: { message: 'slow' },
      resetAt: 1_764_401_000_000,
    });
    expect([gh.authRuns(), gh.tokenRuns()]).toEqual([1, 1]);
    expect(gh.requests.at(-1)!.headers.authorization).toBe(`Bearer ${TOKEN}`);
  });

  it('sends the token to api.github.com only', async () => {
    const { gh, github } = service();
    for (const url of ['https://github.com/o/r', 'http://api.github.com/x', 'https://api.github.com.evil.example/x']) {
      expect(await github.request({ method: 'GET', url })).toEqual({ kind: 'failed' });
    }
    expect(gh.requests).toHaveLength(0);
  });

  it('asks again once after a 401, and then reads the token as refused', async () => {
    let tokens = 0;
    const { gh, github } = service({
      token: () => exit(`${tokens++ === 0 ? TOKEN : TOKEN_2}\n`),
      rest: (_url, request) => (request.headers.authorization === `Bearer ${TOKEN}` ? BAD_CREDENTIALS() : json([])),
    });
    expect(await github.request(NOTIFICATIONS)).toMatchObject({ status: 200, body: [] });
    expect(gh.authRuns()).toBe(2);
    const states: string[] = [];
    const bad = service({ rest: BAD_CREDENTIALS });
    bad.github.watchAuth((state) => states.push(`${state.kind} ${String(state.reason)}`));
    expect(await bad.github.request(NOTIFICATIONS)).toEqual({ kind: 'unsigned', auth: 'signed-out' });
    expect(states).toEqual(['signed-in null', 'signed-in null', 'signed-out bad-token']);
    expect(await bad.github.request(NOTIFICATIONS)).toEqual({ kind: 'unsigned', auth: 'signed-out' });
    expect(bad.gh.requests).toHaveLength(2);
  });

  it("ends with the caller's signal, and sends nothing for one that ended before", async () => {
    const { gh, github } = service({ rest: (_url, request) => hang(request) });
    const stop = new AbortController();
    const reply = github.request(NOTIFICATIONS, stop.signal);
    await vi.waitFor(() => expect(gh.requests).toHaveLength(1));
    stop.abort();
    expect(await reply).toEqual({ kind: 'failed' });
    expect(await github.request(NOTIFICATIONS, stop.signal)).toEqual({ kind: 'failed' });
    expect(gh.requests).toHaveLength(1);
  });
});

describe('fallbacks', () => {
  it('asks nothing when signed out, and answers unasked for every key the scanner takes', async () => {
    const { gh, github } = service({ auth: () => signedOut() });
    const answer = await github.refs(['o/r/pull/1', 'o/r/commit/abcdef0', 'bad', '__proto__']);
    expect(answer).toEqual({
      auth: 'signed-out',
      login: null,
      refs: { 'o/r/pull/1': { status: 'unasked' }, 'o/r/commit/abcdef0': { status: 'unasked' } },
    });
    expect(gh.requests).toHaveLength(0);
  });

  it('cleans and cuts a title', async () => {
    const { github } = service({ graphql: graph(() => pullNode({ title: `\u0007 Fix\n\nit ${'x'.repeat(400)}` })) });
    const result = (await github.refs(['o/r/pull/1'])).refs['o/r/pull/1'];
    if (result?.status !== 'rich') throw new Error('not rich');
    expect(result.info.title.startsWith('Fix it xxx')).toBe(true);
    expect(result.info.title.length).toBe(256);
  });
});

describe('the token', () => {
  const writes: string[] = [];
  afterEach(() => {
    vi.restoreAllMocks();
    writes.length = 0;
  });

  function capture(): void {
    for (const method of ['log', 'info', 'warn', 'error', 'debug', 'trace'] as const) {
      vi.spyOn(console, method).mockImplementation((...args: unknown[]) => {
        writes.push(args.map((arg) => inspect(arg)).join(' '));
      });
    }
    for (const stream of [process.stdout, process.stderr]) {
      vi.spyOn(stream, 'write').mockImplementation(((chunk: string | Uint8Array) => {
        writes.push(typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString());
        return true;
      }) as typeof stream.write);
    }
  }

  /** Echoes the request's own Authorization header back in a thrown error, as a careless library could. */
  const echo = (call: GraphCall) =>
    Promise.reject(new TypeError(`fetch failed: ${call.request.headers.authorization ?? ''}`));
  const refusedAfterFirst = (): FakeGhScript['auth'] => {
    let checks = 0;
    return () => {
      checks += 1;
      return checks === 1 ? signedIn() : refusedHost();
    };
  };
  const offHost = (status: number) => () =>
    new Response(null, { status, headers: { location: 'https://evil.example/' } });
  const paths: Array<[string, () => FakeGhScript, Record<string, unknown>?]> = [
    ['a rich answer', () => ({})],
    ['a 401 twice', () => ({ graphql: BAD_CREDENTIALS, rest: BAD_CREDENTIALS })],
    ['a 401 then a check that refuses', () => ({ graphql: BAD_CREDENTIALS, auth: refusedAfterFirst() })],
    ['a 500', () => ({ graphql: () => json({ message: 'boom' }, 500), rest: () => json({}, 500) })],
    [
      'a 403 rate limit',
      () => ({ graphql: () => json({}, 403, { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': '1' }) }),
    ],
    [
      'a thrown error that names the header',
      () => ({ graphql: echo, rest: (_url, request) => Promise.reject(new Error(request.headers.authorization)) }),
    ],
    [
      'a timeout',
      () => ({ graphql: (call) => hang(call.request), rest: (_url, request) => hang(request) }),
      { fetchMs: 20 },
    ],
    ['a redirect off api.github.com', () => ({ graphql: offHost(307), rest: offHost(301) })],
    [
      'partial alias errors',
      () => ({
        graphql: (call) => graphAnswer(call, () => null, [{ type: 'FORBIDDEN', path: ['r0'], message: 'no' }]),
      }),
    ],
    [
      'an answer that does not read',
      () => ({ graphql: () => new Response('not json'), rest: () => new Response('{') }),
    ],
    ['a token gh will not hand over', () => ({ token: () => exit('', `error: ${TOKEN}\n`, 1) })],
  ];

  it.each(paths)('stays out of every answer, error, log and child env on %s', async (_what, script, extra = {}) => {
    capture();
    const seen: string[] = [];
    const { gh, github } = service(script(), extra);
    const keep = async (work: () => Promise<unknown>) => {
      try {
        seen.push(JSON.stringify(await work()));
      } catch (error) {
        const e = error as Error;
        seen.push(`${e.message} ${e.stack ?? ''} ${inspect(e.cause)}`);
      }
    };
    await keep(() => github.auth());
    await keep(() => github.refs(['o/r/pull/1', 'o/r/commit/abcdef0', ADVISORY_KEY]));
    await keep(() => github.recheck());
    await keep(() => github.refs(['o/r/issue/2']));
    await keep(() => github.request({ method: 'GET', url: ADVISORY_URL }));
    await keep(() => github.request({ method: 'POST', url: GRAPHQL_URL, body: '{"query":"x","variables":{}}' }));
    seen.push(inspect(github, { depth: 8, showHidden: true }));
    seen.push(JSON.stringify(github));
    for (const call of gh.calls) seen.push(JSON.stringify(call.env), call.args.join(' '));
    for (const request of gh.requests) {
      seen.push(request.url, request.body ?? '');
      for (const [name, value] of Object.entries(request.headers)) if (name !== 'authorization') seen.push(value);
    }
    for (const text of [...seen, ...writes]) expect(text.includes('LeakCanary')).toBe(false);
  });

  it('stays out of the route answer: the routes serialize what refs answers', async () => {
    const { github } = service({ graphql: BAD_CREDENTIALS });
    const answer: GhRefsResponse = await github.refs(['o/r/pull/1']);
    expect(JSON.stringify(answer).includes('LeakCanary')).toBe(false);
  });
});

describe('repository text holding the token', () => {
  it('never reaches an answer, also where a field is cut to length', async () => {
    const pad = `${'w '.repeat(120)}${'x'.repeat(40)}:`;
    const comment = `<!--${'x'.repeat(3960)}-->see `;
    const { github } = service({
      graphql: (call) =>
        graphAnswer(call, (alias) => {
          if (alias.id === 1)
            return issueNode({
              title: `t ${TOKEN}`,
              body: `see ${TOKEN} here`,
              labels: { nodes: [{ name: TOKEN, color: 'ffffff' }] },
            });
          if (alias.id === 2) return issueNode({ body: `${pad}${TOKEN}tail` });
          if (alias.id === 3) return issueNode({ body: `${comment}${TOKEN}` });
          return commitNode({ message: `subject\n\nbody ${TOKEN}`, author: { name: TOKEN, user: null } });
        }),
      rest: () => json({ summary: `adv ${TOKEN}`, state: 'published', description: `d ${TOKEN}` }),
    });
    const answer = await github.refs(['o/r/issue/1', 'o/r/issue/2', 'o/r/issue/3', 'o/r/commit/abcdef1', ADVISORY_KEY]);
    expect(Object.values(answer.refs).every((ref) => ref?.status === 'rich')).toBe(true);
    expect(JSON.stringify(answer)).not.toContain('LeakCanary');
  });
});
