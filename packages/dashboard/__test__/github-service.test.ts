/**
 * The GitHub service (`src/github/service.ts`, `env.ts`): the exact argument arrays, the env, the sign-in cache and
 * Recheck, the ref cache with its TTLs, dedupe, the process cap and the fallbacks. A scripted `run` and a fake clock;
 * the real `gh` never runs.
 */

import { describe, expect, it, vi } from 'vite-plus/test';

import type { GitRun } from '../src/chat/work-git.js';
import { ghEnv } from '../src/github/env.js';
import { parseRefKey } from '../src/github/ref.js';
import { GithubService, lookupArgs } from '../src/github/service.js';
import type { GhRefInfo } from '../src/github/types.js';
import {
  type Answer,
  apiError,
  deferred,
  exit,
  fakeGh,
  GH,
  issueOut,
  LOGIN_PATH,
  signedIn,
  signedOut,
} from './helpers/fake-gh.js';

const MIN = 60_000;
const HEAD = [
  'api',
  '--hostname',
  'github.com',
  '--method',
  'GET',
  '-H',
  'Accept: application/vnd.github+json',
  '-H',
  'X-GitHub-Api-Version: 2022-11-28',
];

function parts(key: string) {
  const ref = parseRefKey(key);
  if (ref === null) throw new Error(`not a key: ${key}`);
  return ref;
}

describe('gh argument arrays', () => {
  it('runs the sign-in check with these two arrays and deadlines', async () => {
    const gh = fakeGh({});
    await new GithubService(gh.deps).auth();
    expect(gh.calls.map((call) => [call.bin, call.args, call.timeoutMs])).toEqual([
      [GH, ['--version'], 3_000],
      [GH, ['auth', 'status', '--hostname', 'github.com', '--active', '--json', 'hosts'], 10_000],
    ]);
  });

  it('builds one GET per kind, the issues endpoint for pull requests too, the repository advisory endpoint', () => {
    const issueJq =
      '{title: .title, state: .state, reason: .state_reason, draft: .draft, pull: (.pull_request != null), merged: (.pull_request.merged_at != null)}';
    expect(lookupArgs(parts('oxc-project/oxc/pull/91'))).toEqual([
      ...HEAD,
      'repos/oxc-project/oxc/issues/91',
      '--jq',
      issueJq,
    ]);
    expect(lookupArgs(parts('cli/cli/issue/7'))).toEqual([...HEAD, 'repos/cli/cli/issues/7', '--jq', issueJq]);
    expect(lookupArgs(parts('cli/cli/commit/AEC3808'))).toEqual([
      ...HEAD,
      'repos/cli/cli/commits/aec3808',
      '--jq',
      '{sha: .sha, message: (.commit.message | split("\\n") | .[0])}',
    ]);
    expect(lookupArgs(parts('napi-rs/napi-rs/advisory/GHSA-2mgv-3h6m-5c38'))).toEqual([
      ...HEAD,
      'repos/napi-rs/napi-rs/security-advisories/GHSA-2mgv-3h6m-5c38',
      '--jq',
      '{summary: .summary, severity: .severity, state: .state}',
    ]);
  });

  it('runs a lookup with the path the sign-in check found and a 6 s deadline', async () => {
    const gh = fakeGh({});
    await new GithubService(gh.deps).refs(['o/r/pull/1']);
    const api = gh.calls.find((call) => call.args[0] === 'api')!;
    expect(api.bin).toBe(GH);
    expect(api.timeoutMs).toBe(6_000);
    expect(api.args).toEqual(lookupArgs(parts('o/r/pull/1')));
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

  it('is the env every run gets', async () => {
    const gh = fakeGh({});
    await new GithubService(gh.deps).refs(['o/r/pull/1']);
    expect(gh.calls).toHaveLength(3);
    for (const call of gh.calls) {
      expect(call.env).toEqual(ghEnv(gh.deps.base!, '/Users/u', LOGIN_PATH, 'darwin'));
      expect(call.env).not.toHaveProperty('GH_TOKEN');
      expect(call.env).not.toHaveProperty('EXA_API_KEY');
      expect(call.env.PATH.startsWith(LOGIN_PATH)).toBe(true);
    }
  });
});

describe('sign-in cache', () => {
  it('keeps a definite answer 30 minutes', async () => {
    const gh = fakeGh({});
    const github = new GithubService(gh.deps);
    expect(await github.auth()).toMatchObject({ kind: 'signed-in', login: 'octocat', path: GH, version: '2.105.0' });
    gh.advance(30 * MIN - 1);
    await github.auth();
    expect(gh.authRuns()).toBe(1);
    gh.advance(2);
    await github.auth();
    expect(gh.authRuns()).toBe(2);
  });

  it('keeps a refused token 30 minutes and a network failure 1 minute', async () => {
    const refused = fakeGh({
      auth: () =>
        exit(
          '{"hosts":{"github.com":[{"state":"error","error":"HTTP 401: Bad credentials (https://api.github.com/)","active":true,"host":"github.com","login":"someone"}]}}\n',
        ),
    });
    const a = new GithubService(refused.deps);
    expect(await a.auth()).toMatchObject({ kind: 'signed-out', reason: 'bad-token' });
    refused.advance(30 * MIN - 1);
    await a.auth();
    expect(refused.authRuns()).toBe(1);

    const offline = fakeGh({
      auth: () =>
        exit(
          '{"hosts":{"github.com":[{"state":"error","error":"Get \\"https://api.github.com/\\": proxyconnect tcp: dial tcp 127.0.0.1:9: connect: connection refused","active":true,"host":"github.com","login":"someone"}]}}\n',
        ),
    });
    const b = new GithubService(offline.deps);
    expect(await b.auth()).toMatchObject({ kind: 'error', reason: 'failed', login: 'someone' });
    offline.advance(MIN - 1);
    await b.auth();
    expect(offline.authRuns()).toBe(1);
    offline.advance(2);
    await b.auth();
    expect(offline.authRuns()).toBe(2);
  });

  it('keeps a timeout 1 minute', async () => {
    const gh = fakeGh({ auth: () => ({ ended: 'timeout', code: null, stdout: '', stderr: '' }) });
    const github = new GithubService(gh.deps);
    expect(await github.auth()).toMatchObject({ kind: 'error', reason: 'timeout' });
    gh.advance(MIN + 1);
    await github.auth();
    expect(gh.authRuns()).toBe(2);
  });

  it('makes one check for two callers at once', async () => {
    const gh = fakeGh({});
    const github = new GithubService(gh.deps);
    const [a, b] = await Promise.all([github.auth(), github.auth()]);
    expect(a).toBe(b);
    expect(gh.calls).toHaveLength(2);
  });

  it('reads no gh on PATH as not installed, with no run', async () => {
    const gh = fakeGh({}, { find: async () => null });
    const github = new GithubService(gh.deps);
    expect(await github.auth()).toMatchObject({ kind: 'not-installed', reason: null, path: null, version: null });
    expect(await github.refs(['o/r/pull/1'])).toEqual({ auth: 'not-installed', refs: { 'o/r/pull/1': null } });
    expect(gh.calls).toHaveLength(0);
  });

  it('reads a gh --version that fails as a failed check', async () => {
    const gh = fakeGh({ version: () => exit('', 'boom', 1) });
    expect(await new GithubService(gh.deps).auth()).toMatchObject({ kind: 'error', reason: 'failed', path: GH });
  });

  it('looks for gh on the env PATH it builds', async () => {
    const find = vi.fn(async () => GH);
    const gh = fakeGh({}, { find });
    await new GithubService(gh.deps).auth();
    expect(find).toHaveBeenCalledWith('gh', `${LOGIN_PATH}:/usr/bin:/bin`, { platform: 'darwin' });
  });

  it('drops the answers made under another login when the check after 30 minutes finds a new one', async () => {
    let login = 'alice';
    const gh = fakeGh({
      auth: () => signedIn(login),
      api: () => issueOut({ state: 'closed', merged: true, title: `seen by ${login}` }),
    });
    const github = new GithubService(gh.deps);
    expect((await github.refs(['o/r/pull/7'])).refs['o/r/pull/7']).toMatchObject({ title: 'seen by alice' });
    login = 'bob';
    gh.advance(31 * MIN);
    expect((await github.refs(['o/r/pull/7'])).refs['o/r/pull/7']).toMatchObject({ title: 'seen by bob' });
    expect(gh.authRuns()).toBe(2);
    expect(gh.apiRuns()).toBe(2);
  });

  it('drops them after a 401 lookup emptied the sign-in state too', async () => {
    let login = 'alice';
    const gh = fakeGh({
      auth: () => signedIn(login),
      api: (endpoint) =>
        endpoint.endsWith('/2')
          ? apiError('401', 'Bad credentials')
          : issueOut({ state: 'closed', merged: true, title: `seen by ${login}` }),
    });
    const github = new GithubService(gh.deps);
    await github.refs(['o/r/pull/7']);
    expect((await github.refs(['o/r/pull/2'])).refs['o/r/pull/2']).toBeNull();
    login = 'bob';
    expect((await github.refs(['o/r/pull/7'])).refs['o/r/pull/7']).toMatchObject({ title: 'seen by bob' });
    expect(gh.authRuns()).toBe(2);
    expect(gh.apiRuns()).toBe(3);
  });

  const KEY = 'o/r/commit/abcdef0';
  const SECRET = exit('{"sha":"abcdef0","message":"Private: secret commit title"}\n');
  const hostState = (state: string, error: string) =>
    exit(
      `${JSON.stringify({ hosts: { 'github.com': [{ state, error, active: true, host: 'github.com', login: 'alice' }] } })}\n`,
    );

  it.each<[string, () => GitRun, string | null, string]>([
    ['no account', () => signedOut(), GH, 'signed-out'],
    ['a refused token for the same login', () => hostState('error', 'HTTP 401: Bad credentials'), GH, 'signed-out'],
    ['a gh too old for --json', () => exit('', 'unknown flag: --json\n', 1), GH, 'outdated'],
    ['no gh on PATH', () => signedIn('alice'), null, 'not-installed'],
  ])(
    'drops the answers when a check finds %s, so the same login signing back in looks up again',
    async (_what, away, path, kind) => {
      let phase: 'in' | 'out' | 'back' = 'in';
      const gh = fakeGh(
        {
          auth: () => (phase === 'out' ? away() : signedIn('alice')),
          api: () => (phase === 'in' ? SECRET : apiError('404')),
        },
        { find: async () => (phase === 'out' ? path : GH) },
      );
      const github = new GithubService(gh.deps);
      expect((await github.refs([KEY])).refs[KEY]).toEqual({ kind: 'commit', title: 'Private: secret commit title' });
      phase = 'out';
      gh.advance(31 * MIN);
      expect(await github.refs([KEY])).toEqual({ auth: kind, refs: { [KEY]: null } });
      phase = 'back';
      gh.advance(31 * MIN);
      expect(await github.refs([KEY])).toEqual({ auth: 'signed-in', refs: { [KEY]: null } });
      expect(gh.apiRuns()).toBe(2);
    },
  );

  it.each<[string, () => GitRun]>([
    ['a timeout', () => ({ ended: 'timeout', code: null, stdout: '', stderr: '' })],
    ['a network failure', () => hostState('error', 'dial tcp 127.0.0.1:9: connect: connection refused')],
  ])('keeps the answers through a check that ends in %s', async (_what, blip) => {
    let down = false;
    const gh = fakeGh({ auth: () => (down ? blip() : signedIn('alice')), api: () => SECRET });
    const github = new GithubService(gh.deps);
    await github.refs([KEY]);
    down = true;
    gh.advance(31 * MIN);
    expect(await github.refs([KEY])).toEqual({ auth: 'error', refs: { [KEY]: null } });
    down = false;
    gh.advance(2 * MIN);
    expect((await github.refs([KEY])).refs[KEY]).toEqual({ kind: 'commit', title: 'Private: secret commit title' });
    expect(gh.authRuns()).toBe(3);
    expect(gh.apiRuns()).toBe(1);
  });
});

describe('Recheck', () => {
  it('checks again inside the window and clears the ref cache', async () => {
    const gh = fakeGh({});
    const github = new GithubService(gh.deps);
    await github.refs(['o/r/pull/1']);
    await github.refs(['o/r/pull/1']);
    expect(gh.authRuns()).toBe(1);
    expect(gh.apiRuns()).toBe(1);
    await github.recheck();
    expect(gh.authRuns()).toBe(2);
    await github.refs(['o/r/pull/1']);
    expect(gh.apiRuns()).toBe(2);
    expect(gh.authRuns()).toBe(2);
  });

  it('never answers from a check that started before it, and two rechecks share the new check', async () => {
    const first = deferred<GitRun>();
    let checks = 0;
    const gh = fakeGh({
      auth: () => {
        checks += 1;
        return checks === 1 ? first.promise : signedIn('fresh');
      },
    });
    const github = new GithubService(gh.deps);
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
    expect(gh.calls.map((call) => call.args[0])).toEqual(['--version', 'auth', '--version', 'auth']);
    expect(await github.auth()).toMatchObject({ kind: 'signed-in', login: 'fresh' });
    expect(gh.authRuns()).toBe(2);
  });

  it('keeps a lookup that started before it from writing the cache', async () => {
    const held = deferred<GitRun>();
    const gh = fakeGh({ api: () => held.promise });
    const github = new GithubService(gh.deps);
    const before = github.refs(['o/r/pull/1']);
    await vi.waitFor(() => expect(gh.apiRuns()).toBe(1));
    await github.recheck();
    held.resolve(issueOut());
    expect((await before).refs['o/r/pull/1']).toMatchObject({ kind: 'pull', status: 'open' });
    await github.refs(['o/r/pull/1']);
    expect(gh.apiRuns()).toBe(2);
  });
});

describe('ref cache', () => {
  const cases: Array<[string, string, Answer, number, GhRefInfo | null]> = [
    [
      'open pull request',
      'o/r/pull/1',
      issueOut(),
      5 * MIN,
      { kind: 'pull', status: 'open', title: 'Fix the scheduler deadlock' },
    ],
    [
      'draft pull request',
      'o/r/pull/1',
      issueOut({ draft: true }),
      5 * MIN,
      { kind: 'pull', status: 'draft', title: 'Fix the scheduler deadlock' },
    ],
    [
      'open issue',
      'o/r/issue/1',
      issueOut({ pull: false, draft: null }),
      5 * MIN,
      { kind: 'issue', status: 'open', title: 'Fix the scheduler deadlock' },
    ],
    [
      'merged pull request',
      'o/r/pull/1',
      issueOut({ state: 'closed', merged: true }),
      60 * MIN,
      { kind: 'pull', status: 'merged', title: 'Fix the scheduler deadlock' },
    ],
    [
      'closed pull request',
      'o/r/pull/1',
      issueOut({ state: 'closed' }),
      60 * MIN,
      { kind: 'pull', status: 'closed', title: 'Fix the scheduler deadlock' },
    ],
    [
      'completed issue',
      'o/r/issue/1',
      issueOut({ pull: false, state: 'closed', reason: 'completed' }),
      60 * MIN,
      { kind: 'issue', status: 'completed', title: 'Fix the scheduler deadlock' },
    ],
    [
      'not planned issue',
      'o/r/issue/1',
      issueOut({ pull: false, state: 'closed', reason: 'not_planned' }),
      60 * MIN,
      { kind: 'issue', status: 'not-planned', title: 'Fix the scheduler deadlock' },
    ],
    [
      'commit',
      'o/r/commit/abcdef0',
      exit('{"message":"Add a thing","sha":"abcdef0"}\n'),
      24 * 60 * MIN,
      { kind: 'commit', title: 'Add a thing' },
    ],
    [
      'advisory in triage',
      'o/r/advisory/GHSA-2mgv-3h6m-5c38',
      exit('{"summary":"S","severity":"high","state":"triage"}'),
      5 * MIN,
      { kind: 'advisory', status: 'triage', severity: 'high', title: 'S' },
    ],
    [
      'draft advisory',
      'o/r/advisory/GHSA-2mgv-3h6m-5c38',
      exit('{"summary":"S","severity":null,"state":"draft"}'),
      5 * MIN,
      { kind: 'advisory', status: 'draft', severity: null, title: 'S' },
    ],
    [
      'published advisory',
      'o/r/advisory/GHSA-2mgv-3h6m-5c38',
      exit('{"summary":"S","severity":"low","state":"published"}'),
      60 * MIN,
      { kind: 'advisory', status: 'published', severity: 'low', title: 'S' },
    ],
    [
      'closed advisory',
      'o/r/advisory/GHSA-2mgv-3h6m-5c38',
      exit('{"summary":"S","severity":null,"state":"closed"}'),
      60 * MIN,
      { kind: 'advisory', status: 'closed', severity: null, title: 'S' },
    ],
    [
      'withdrawn advisory',
      'o/r/advisory/GHSA-2mgv-3h6m-5c38',
      exit('{"summary":"S","severity":"critical","state":"withdrawn"}'),
      60 * MIN,
      { kind: 'advisory', status: 'withdrawn', severity: 'critical', title: 'S' },
    ],
    ['404', 'o/r/pull/1', apiError('404'), 10 * MIN, null],
    ['404 advisory', 'o/r/advisory/GHSA-2222-2222-2222', apiError('404'), 10 * MIN, null],
    ['410', 'o/r/issue/1', apiError('410', 'Gone'), 10 * MIN, null],
    ['422', 'o/r/commit/abcdef0', apiError('422', 'No commit found'), 10 * MIN, null],
    ['403', 'o/r/pull/1', apiError('403', 'Forbidden'), 5 * MIN, null],
    ['403 advisory', 'o/r/advisory/GHSA-2mgv-3h6m-5c38', apiError('403', 'Forbidden'), 5 * MIN, null],
    ['429', 'o/r/pull/1', apiError('429', 'Too Many Requests'), 5 * MIN, null],
    ['500', 'o/r/pull/1', apiError('500', 'Server Error'), MIN, null],
    ['an exit with no JSON', 'o/r/pull/1', exit('', 'gh: something\n', 1), MIN, null],
    ['a timeout', 'o/r/pull/1', { ended: 'timeout', code: null, stdout: '', stderr: '' }, MIN, null],
    ['output that does not read', 'o/r/pull/1', exit('{"title":1}'), MIN, null],
  ];

  it.each(cases)('keeps the answer for %s for its TTL', async (_what, key, answer, ttl, info) => {
    const gh = fakeGh({ api: () => answer });
    const github = new GithubService(gh.deps);
    expect(await github.refs([key])).toEqual({ auth: 'signed-in', refs: { [key]: info } });
    gh.advance(ttl - 1);
    expect((await github.refs([key])).refs[key]).toEqual(info);
    expect(gh.apiRuns()).toBe(1);
    gh.advance(2);
    await github.refs([key]);
    expect(gh.apiRuns()).toBe(2);
  });

  it('shares one process for pull and issue of one number and for two spellings of a repository', async () => {
    const gh = fakeGh({});
    const answer = await new GithubService(gh.deps).refs(['Cli/CLI/pull/1', 'cli/cli/issue/1', 'cli/cli/pull/1']);
    expect(gh.apiRuns()).toBe(1);
    expect(Object.keys(answer.refs)).toEqual(['Cli/CLI/pull/1', 'cli/cli/issue/1', 'cli/cli/pull/1']);
    for (const info of Object.values(answer.refs)) expect(info).toMatchObject({ kind: 'pull', status: 'open' });
  });

  it('makes one process for one key asked twice at once', async () => {
    const held = deferred<GitRun>();
    const gh = fakeGh({ api: () => held.promise });
    const github = new GithubService(gh.deps);
    const a = github.refs(['o/r/pull/1']);
    const b = github.refs(['o/r/pull/1', 'o/r/pull/1']);
    await vi.waitFor(() => expect(gh.apiRuns()).toBe(1));
    held.resolve(issueOut());
    expect((await a).refs).toEqual((await b).refs);
    expect(gh.apiRuns()).toBe(1);
  });

  it('never has more than 4 lookups open', async () => {
    const holds: Array<(run: GitRun) => void> = [];
    const gh = fakeGh({
      api: () => {
        const held = deferred<GitRun>();
        holds.push(held.resolve);
        return held.promise;
      },
    });
    const github = new GithubService(gh.deps);
    const keys = Array.from({ length: 10 }, (_, n) => `o/r/pull/${String(n + 1)}`);
    const answer = github.refs(keys);
    await vi.waitFor(() => expect(gh.apiRuns()).toBe(4));
    await new Promise((done) => setTimeout(done, 10));
    expect(gh.apiRuns()).toBe(4);
    while (gh.apiRuns() < 10 || holds.length > 0) {
      holds.shift()?.(issueOut());
      await new Promise((done) => setTimeout(done, 0));
    }
    const refs = (await answer).refs;
    expect(Object.keys(refs)).toEqual(keys);
    expect(gh.peak()).toBe(4);
  });

  it('answers null at once, not cached, for a lookup past the 64 waiting', async () => {
    const holds: Array<(run: GitRun) => void> = [];
    const gh = fakeGh({
      api: () => {
        const held = deferred<GitRun>();
        holds.push(held.resolve);
        return held.promise;
      },
    });
    const github = new GithubService(gh.deps);
    const keys = Array.from({ length: 69 }, (_, n) => `o/r/pull/${String(n + 1)}`);
    const answer = github.refs(keys);
    await vi.waitFor(() => expect(gh.apiRuns()).toBe(4));
    while (gh.apiRuns() < 68 || holds.length > 0) {
      holds.shift()?.(issueOut());
      await new Promise((done) => setTimeout(done, 0));
    }
    const refs = (await answer).refs;
    expect(gh.apiRuns()).toBe(68);
    expect(refs['o/r/pull/68']).toMatchObject({ kind: 'pull' });
    expect(refs['o/r/pull/69']).toBeNull();
    const again = github.refs(['o/r/pull/69']);
    await vi.waitFor(() => expect(gh.apiRuns()).toBe(69));
    holds.shift()?.(issueOut());
    expect((await again).refs['o/r/pull/69']).toMatchObject({ kind: 'pull' });
  });

  it('answers null after the wait and lets the lookup fill the cache', async () => {
    const held = deferred<GitRun>();
    const gh = fakeGh({ api: () => held.promise }, { refWaitMs: 20 });
    const github = new GithubService(gh.deps);
    expect((await github.refs(['o/r/pull/1'])).refs['o/r/pull/1']).toBeNull();
    held.resolve(issueOut());
    await vi.waitFor(async () =>
      expect((await github.refs(['o/r/pull/1'])).refs['o/r/pull/1']).toMatchObject({ kind: 'pull' }),
    );
    expect(gh.apiRuns()).toBe(1);
  });

  it('keeps at most 1,000 answers, the oldest leaving first', async () => {
    const gh = fakeGh({});
    const github = new GithubService(gh.deps);
    for (let start = 1; start <= 1_001; start += 12) {
      const keys = Array.from({ length: Math.min(12, 1_002 - start) }, (_, n) => `o/r/pull/${String(start + n)}`);
      await github.refs(keys);
    }
    expect(gh.apiRuns()).toBe(1_001);
    await github.refs(['o/r/pull/1001', 'o/r/pull/2']);
    expect(gh.apiRuns()).toBe(1_001);
    await github.refs(['o/r/pull/1']);
    expect(gh.apiRuns()).toBe(1_002);
  });
});

describe('fallbacks', () => {
  it('runs no lookup when signed out, and answers null for every key the scanner takes', async () => {
    const gh = fakeGh({ auth: () => signedOut() });
    const answer = await new GithubService(gh.deps).refs(['o/r/pull/1', 'o/r/commit/abcdef0', 'bad', '__proto__']);
    expect(answer).toEqual({ auth: 'signed-out', refs: { 'o/r/pull/1': null, 'o/r/commit/abcdef0': null } });
    expect(gh.apiRuns()).toBe(0);
  });

  it.each([
    [
      'a 401 body',
      exit('{\n  "message": "Bad credentials",\n  "status": "401"\n}\n', 'gh: Bad credentials (HTTP 401)\n', 1),
    ],
    ['exit code 4', exit('', 'To get started with GitHub CLI, please run:  gh auth login\n', 4)],
    ['a spawn that failed', { ended: 'error', code: null, stdout: '', stderr: '' } as const],
  ])('drops the sign-in state after %s and caches nothing', async (_what, run) => {
    const gh = fakeGh({ api: () => run });
    const github = new GithubService(gh.deps);
    expect((await github.refs(['o/r/pull/1'])).refs['o/r/pull/1']).toBeNull();
    expect(gh.authRuns()).toBe(1);
    await github.refs(['o/r/pull/1']);
    expect(gh.authRuns()).toBe(2);
    expect(gh.apiRuns()).toBe(2);
  });

  it('cleans and cuts a title', async () => {
    const gh = fakeGh({ api: () => issueOut({ title: `\u0007 Fix\n\nit ${'x'.repeat(400)}` }) });
    const info = (await new GithubService(gh.deps).refs(['o/r/pull/1'])).refs['o/r/pull/1'];
    expect(info).toMatchObject({ kind: 'pull' });
    const title = (info as { title: string }).title;
    expect(title.startsWith('Fix it xxx')).toBe(true);
    expect(title.length).toBe(256);
  });

  it('draws the kind GitHub answers, not the kind of the address', async () => {
    const gh = fakeGh({ api: () => issueOut({ pull: false, draft: null }) });
    expect((await new GithubService(gh.deps).refs(['o/r/pull/9'])).refs['o/r/pull/9']).toMatchObject({
      kind: 'issue',
      status: 'open',
    });
  });
});
