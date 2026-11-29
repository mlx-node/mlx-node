/**
 * Readers of `gh` output (`src/github/parse.ts`), on the outputs gh 2.105.0 printed on the dev machine: the sign-in
 * check with a real account, with an empty throwaway `GH_CONFIG_DIR`, with a refused token and behind a dead proxy;
 * `gh api` for an issue, a pull request, a commit, two repository advisories and a missing ref.
 */

import { describe, expect, it } from 'vite-plus/test';

import type { GitRun } from '../src/chat/work-git.js';
import {
  apiErrorStatus,
  cleanLogin,
  cleanTitle,
  parseAdvisory,
  parseAuthStatus,
  parseCommit,
  parseIssue,
  parseVersion,
  TITLE_MAX,
} from '../src/github/parse.js';

const PATH = '/opt/homebrew/bin/gh';
const AT = 1_764_400_000_000;

function exit(stdout: string, stderr = '', code = 0): GitRun {
  return { ended: 'exit', code, stdout, stderr };
}

function entry(fields: Record<string, unknown>): Record<string, unknown> {
  return {
    active: true,
    host: 'github.com',
    login: 'someone',
    tokenSource: '/tmp/gh-config/hosts.yml',
    scopes: 'gist, read:org, repo',
    gitProtocol: 'https',
    ...fields,
  };
}

function hosts(...entries: Record<string, unknown>[]): string {
  return `${JSON.stringify({ hosts: { 'github.com': entries } })}\n`;
}

const SIGNED_IN = hosts(entry({ state: 'success', login: 'octocat', tokenSource: 'keyring' }));
const NOT_LOGGED_IN = 'You are not logged into any GitHub hosts. To log in, run: gh auth login\n';
const BAD_TOKEN = hosts(entry({ state: 'error', error: 'HTTP 401: Bad credentials (https://api.github.com/)' }));
const PROXY_DOWN = hosts(
  entry({
    state: 'error',
    error: 'Get "https://api.github.com/": proxyconnect tcp: dial tcp 127.0.0.1:9: connect: connection refused',
  }),
);

describe('parseVersion', () => {
  it('reads the version from the first line', () => {
    expect(parseVersion('gh version 2.105.0 (2026-11-17)\nhttps://github.com/cli/cli/releases/tag/v2.105.0\n')).toBe(
      '2.105.0',
    );
    expect(parseVersion('gh version 2.40.0-rc.1+dev\n')).toBe('2.40.0-rc.1+dev');
  });

  it.each([
    ['another program', 'git version 2.39.5 (Apple Git-154)\n'],
    ['no version word', 'gh 2.105.0\n'],
    ['nothing', ''],
    ['a version with a slash', 'gh version 2.1/0\n'],
    ['a 33-character version', `gh version ${'1'.repeat(33)}\n`],
  ])('gives null for %s', (_what, stdout) => {
    expect(parseVersion(stdout)).toBeNull();
  });
});

describe('cleanLogin', () => {
  it('keeps a login and a bot login', () => {
    expect(cleanLogin('octocat')).toBe('octocat');
    expect(cleanLogin('my-org_bot')).toBe('my-org_bot');
    expect(cleanLogin('renovate[bot]')).toBe('renovate[bot]');
  });

  it.each([[''], ['a b'], ['x\u0007'], ['[bot]'], ['é'], ['a'.repeat(101)], [42], [null]])('refuses %j', (value) => {
    expect(cleanLogin(value)).toBeNull();
  });
});

describe('cleanTitle', () => {
  it('turns control characters into one space and trims', () => {
    expect(cleanTitle('  Fix\tthe\u0000\u0000scheduler \u007f deadlock\r\n')).toBe('Fix the scheduler deadlock');
    expect(cleanTitle('\u0001\u0002 ')).toBeNull();
    expect(cleanTitle('')).toBeNull();
    expect(cleanTitle(7)).toBeNull();
  });

  it('cuts at 256 units without splitting a surrogate pair', () => {
    const long = 'a'.repeat(400);
    expect(cleanTitle(long)).toBe('a'.repeat(TITLE_MAX));
    const pairAtCut = `${'a'.repeat(TITLE_MAX - 1)}😀tail`;
    const cut = cleanTitle(pairAtCut)!;
    expect(cut).toBe('a'.repeat(TITLE_MAX - 1));
    expect(cut.length).toBe(TITLE_MAX - 1);
    const pairBeforeCut = `${'a'.repeat(TITLE_MAX - 2)}😀tail`;
    expect(cleanTitle(pairBeforeCut)).toBe(`${'a'.repeat(TITLE_MAX - 2)}😀`);
    expect(cleanTitle(`${'a'.repeat(TITLE_MAX - 1)} b`)).toBe('a'.repeat(TITLE_MAX - 1));
  });
});

describe('parseAuthStatus', () => {
  const read = (run: GitRun) => parseAuthStatus(run, PATH, '2.105.0', AT);

  it('reads a signed-in account', () => {
    expect(read(exit(SIGNED_IN))).toEqual({
      kind: 'signed-in',
      reason: null,
      login: 'octocat',
      path: PATH,
      version: '2.105.0',
      checkedAt: AT,
    });
  });

  it('reads no account from the empty config', () => {
    expect(read(exit('{"hosts":{}}\n', NOT_LOGGED_IN))).toMatchObject({
      kind: 'signed-out',
      reason: 'no-account',
      login: null,
    });
    expect(read(exit('{"hosts":{"github.com":[]}}\n'))).toMatchObject({ kind: 'signed-out', reason: 'no-account' });
    expect(read(exit('{"hosts":{"github.com":{}}}\n'))).toMatchObject({ kind: 'signed-out', reason: 'no-account' });
  });

  it('reads only HTTP 401 as a refused token', () => {
    expect(read(exit(BAD_TOKEN))).toMatchObject({ kind: 'signed-out', reason: 'bad-token', login: 'someone' });
    expect(read(exit(hosts(entry({ state: 'error', error: 'Bad credentials' }))))).toMatchObject({
      kind: 'signed-out',
      reason: 'bad-token',
    });
  });

  it('reads a network failure as a failed check that names the account', () => {
    expect(read(exit(PROXY_DOWN))).toMatchObject({ kind: 'error', reason: 'failed', login: 'someone' });
    expect(read(exit(hosts(entry({ state: 'error', error: 'HTTP 502: Bad Gateway' }))))).toMatchObject({
      kind: 'error',
      reason: 'failed',
    });
    expect(read(exit(hosts(entry({ state: 'error' }))))).toMatchObject({ kind: 'error', reason: 'failed' });
  });

  it("reads gh's own timeout and a state it does not know", () => {
    expect(read(exit(hosts(entry({ state: 'timeout' }))))).toMatchObject({
      kind: 'error',
      reason: 'timeout',
      login: 'someone',
    });
    expect(read(exit(hosts(entry({ state: 'later' }))))).toMatchObject({ kind: 'error', reason: 'failed' });
  });

  it('reads the active account, not the first', () => {
    const two = hosts(
      entry({ state: 'error', error: 'HTTP 401: Bad credentials', active: false, login: 'old' }),
      entry({ state: 'success', active: true, login: 'new' }),
    );
    expect(read(exit(two))).toMatchObject({ kind: 'signed-in', login: 'new' });
    const none = hosts(
      entry({ state: 'success', active: false, login: 'first' }),
      entry({ state: 'error', active: false }),
    );
    expect(read(exit(none))).toMatchObject({ kind: 'signed-in', login: 'first' });
  });

  it('reads a JSON object with no hosts as unreadable', () => {
    expect(read(exit('{}\n'))).toMatchObject({ kind: 'error', reason: 'unreadable' });
  });

  it('reads an old gh, the text answer and the runs that did not finish', () => {
    expect(read(exit('', 'unknown flag: --json\n\nUsage:  gh auth status [flags]\n', 1))).toMatchObject({
      kind: 'outdated',
      reason: null,
    });
    expect(read(exit('', NOT_LOGGED_IN, 1))).toMatchObject({ kind: 'signed-out', reason: 'no-account' });
    expect(read(exit('github.com\n  ✓ Logged in to github.com\n'))).toMatchObject({
      kind: 'error',
      reason: 'unreadable',
    });
    expect(read(exit('', 'something else\n', 1))).toMatchObject({ kind: 'error', reason: 'failed' });
    expect(read({ ended: 'timeout', code: null, stdout: '', stderr: '' })).toMatchObject({
      kind: 'error',
      reason: 'timeout',
    });
    expect(read({ ended: 'error', code: null, stdout: '', stderr: '' })).toMatchObject({
      kind: 'error',
      reason: 'failed',
    });
  });

  it('drops a login that is not one', () => {
    expect(read(exit(hosts(entry({ state: 'success', login: 'x y' }))))).toMatchObject({
      kind: 'signed-in',
      login: null,
    });
  });
});

describe('parseIssue', () => {
  const issue = (fields: Record<string, unknown>) =>
    JSON.stringify({ title: 'Title', state: 'open', reason: null, draft: null, pull: false, merged: false, ...fields });

  it('reads the four pull request states', () => {
    expect(parseIssue(issue({ pull: true, draft: false }))).toEqual({ kind: 'pull', status: 'open', title: 'Title' });
    expect(parseIssue(issue({ pull: true, draft: true }))).toEqual({ kind: 'pull', status: 'draft', title: 'Title' });
    expect(parseIssue(issue({ pull: true, state: 'closed', merged: true }))).toEqual({
      kind: 'pull',
      status: 'merged',
      title: 'Title',
    });
    expect(parseIssue(issue({ pull: true, state: 'closed', merged: false }))).toEqual({
      kind: 'pull',
      status: 'closed',
      title: 'Title',
    });
  });

  it('reads the three issue states', () => {
    expect(parseIssue(issue({}))).toEqual({ kind: 'issue', status: 'open', title: 'Title' });
    expect(parseIssue(issue({ state: 'closed', reason: 'completed' }))).toEqual({
      kind: 'issue',
      status: 'completed',
      title: 'Title',
    });
    expect(parseIssue(issue({ state: 'closed', reason: null }))).toMatchObject({ status: 'completed' });
    expect(parseIssue(issue({ state: 'closed', reason: 'not_planned' }))).toMatchObject({ status: 'not-planned' });
    expect(parseIssue(issue({ state: 'closed', reason: 'duplicate' }))).toMatchObject({ status: 'not-planned' });
  });

  it('cleans the title and refuses what does not read', () => {
    expect(parseIssue(issue({ title: 'A\nB' }))).toMatchObject({ title: 'A B' });
    expect(parseIssue(issue({ state: 'locked' }))).toBeNull();
    expect(parseIssue(issue({ title: 3 }))).toBeNull();
    expect(parseIssue(issue({ title: '' }))).toBeNull();
    expect(parseIssue('not json')).toBeNull();
    expect(parseIssue('[1]')).toBeNull();
  });
});

describe('parseCommit', () => {
  it('reads the first line of the message', () => {
    expect(
      parseCommit(
        '{"message":"Add WordPress Studio support to gh skill","sha":"aec38089147ae38264668843fa6126022c56a0e4"}\n',
      ),
    ).toEqual({ kind: 'commit', title: 'Add WordPress Studio support to gh skill' });
    expect(parseCommit('{"message":null,"sha":"abc"}')).toBeNull();
    expect(parseCommit('')).toBeNull();
  });
});

describe('parseAdvisory', () => {
  it('reads the two recorded advisories', () => {
    expect(
      parseAdvisory('{"severity":null,"state":"closed","summary":"Advisory request: aliased mutable External"}\n'),
    ).toEqual({
      kind: 'advisory',
      status: 'closed',
      severity: null,
      title: 'Advisory request: aliased mutable External',
    });
    expect(
      parseAdvisory(
        '{"severity":"low","state":"published","summary":"Verbose and debug HTTP logging in gh bypasses the terminal escape sequence check"}\n',
      ),
    ).toEqual({
      kind: 'advisory',
      status: 'published',
      severity: 'low',
      title: 'Verbose and debug HTTP logging in gh bypasses the terminal escape sequence check',
    });
  });

  it('takes every state and severity GitHub lists, and no other', () => {
    for (const state of ['triage', 'draft', 'published', 'closed', 'withdrawn']) {
      expect(parseAdvisory(JSON.stringify({ summary: 's', severity: null, state }))).toMatchObject({ status: state });
    }
    for (const severity of ['critical', 'high', 'medium', 'low']) {
      expect(parseAdvisory(JSON.stringify({ summary: 's', severity, state: 'published' }))).toMatchObject({ severity });
    }
    expect(parseAdvisory(JSON.stringify({ summary: 's', severity: 'moderate', state: 'published' }))).toEqual({
      kind: 'advisory',
      status: 'published',
      severity: null,
      title: 's',
    });
    expect(parseAdvisory(JSON.stringify({ summary: 's', severity: 'low', state: 'open' }))).toBeNull();
    expect(parseAdvisory(JSON.stringify({ severity: 'low', state: 'published' }))).toBeNull();
  });
});

describe('apiErrorStatus', () => {
  it("reads the status of GitHub's error body", () => {
    expect(
      apiErrorStatus(
        '{"message":"Not Found","documentation_url":"https://docs.github.com/rest/issues/issues#get-an-issue","status":"404"}',
      ),
    ).toBe(404);
    expect(
      apiErrorStatus(
        '{\n  "message": "Bad credentials",\n  "documentation_url": "https://docs.github.com/rest",\n  "status": "401"\n}\n',
      ),
    ).toBe(401);
    expect(apiErrorStatus('{"status":403}')).toBe(403);
  });

  it('gives null when there is no body', () => {
    expect(apiErrorStatus('')).toBeNull();
    expect(apiErrorStatus('gh: Not Found (HTTP 404)')).toBeNull();
    expect(apiErrorStatus('{"status":"40a"}')).toBeNull();
    expect(apiErrorStatus('{"message":"x"}')).toBeNull();
  });
});
