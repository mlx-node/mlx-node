/**
 * Readers of `src/github/parse.ts`: the sign-in check on the outputs gh 2.105.0 printed on the dev machine (a real
 * account, an empty throwaway `GH_CONFIG_DIR`, a refused token, a dead proxy), `gh auth token`, and GitHub's answers
 * in the shapes the API gave for an issue, a pull request, a commit and two repository advisories.
 */

import { describe, expect, it } from 'vite-plus/test';

import type { GitRun } from '../src/chat/work-git.js';
import {
  cleanLabels,
  cleanLogin,
  cleanTime,
  cleanTitle,
  LABEL_MAX,
  LABELS_MAX,
  NAME_MAX,
  parseAuthStatus,
  parseVersion,
  readAdvisory,
  readCommit,
  readRelease,
  readThread,
  readToken,
  TITLE_MAX,
} from '../src/github/parse.js';
import {
  commitNode,
  issueNode,
  NO_ADVISORY,
  NO_COMMIT,
  NO_PULL,
  NO_RELEASE,
  NO_THREAD,
  pullNode,
  releaseNode,
} from './helpers/fake-gh.js';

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

describe('readThread', () => {
  it('reads the four pull request states, MERGED as merged', () => {
    expect(readThread(pullNode())).toEqual({
      kind: 'pull',
      status: 'open',
      title: 'Fix the scheduler deadlock',
      ...NO_PULL,
    });
    expect(readThread(pullNode({ isDraft: true }))).toMatchObject({ kind: 'pull', status: 'draft' });
    expect(readThread(pullNode({ state: 'MERGED', merged: true }))).toMatchObject({ kind: 'pull', status: 'merged' });
    expect(readThread(pullNode({ state: 'CLOSED', merged: true }))).toMatchObject({ status: 'merged' });
    expect(readThread(pullNode({ state: 'CLOSED' }))).toMatchObject({ kind: 'pull', status: 'closed' });
  });

  it('reads the three issue states; DUPLICATE reads as not planned', () => {
    expect(readThread(issueNode())).toEqual({
      kind: 'issue',
      status: 'open',
      title: 'Fix the scheduler deadlock',
      ...NO_THREAD,
    });
    expect(readThread(issueNode({ state: 'CLOSED', stateReason: 'COMPLETED' }))).toMatchObject({
      status: 'completed',
    });
    expect(readThread(issueNode({ state: 'CLOSED', stateReason: null }))).toMatchObject({ status: 'completed' });
    expect(readThread(issueNode({ state: 'CLOSED', stateReason: 'REOPENED' }))).toMatchObject({ status: 'completed' });
    expect(readThread(issueNode({ state: 'CLOSED', stateReason: 'NOT_PLANNED' }))).toMatchObject({
      status: 'not-planned',
    });
    expect(readThread(issueNode({ state: 'CLOSED', stateReason: 'DUPLICATE' }))).toMatchObject({
      status: 'not-planned',
    });
  });

  it('cleans the title and refuses what does not read', () => {
    expect(readThread(issueNode({ title: 'A\nB' }))).toMatchObject({ title: 'A B' });
    expect(readThread(issueNode({ state: 'LOCKED' }))).toBeNull();
    expect(readThread(pullNode({ state: 'open' }))).toBeNull();
    expect(readThread(issueNode({ title: 3 }))).toBeNull();
    expect(readThread(issueNode({ title: '' }))).toBeNull();
    expect(readThread({ ...issueNode(), __typename: 'Discussion' })).toBeNull();
    expect(readThread(null)).toBeNull();
    expect(readThread([1])).toBeNull();
  });

  const merged = pullNode({
    state: 'MERGED',
    merged: true,
    author: { __typename: 'User', login: 'octocat' },
    createdAt: '2026-11-03T09:15:00Z',
    closedAt: '2026-11-05T10:00:00Z',
    mergedAt: '2026-11-05T09:59:58Z',
    labels: {
      nodes: [
        { name: 'bug', color: 'D73A4A' },
        { name: 'perf', color: 'not-a-color' },
      ],
    },
    body: '## Summary\n\n<!-- template -->\nFixes the **scheduler** deadlock in [the pool](https://x.dev/p).',
    additions: 120,
    deletions: 7,
  });

  it('reads who opened it, when, the merge time, labels, the line counts and the excerpt', () => {
    expect(readThread(merged)).toEqual({
      kind: 'pull',
      status: 'merged',
      title: 'Fix the scheduler deadlock',
      author: 'octocat',
      openedAt: Date.UTC(2026, 10, 3, 9, 15),
      endedAt: Date.UTC(2026, 10, 5, 9, 59, 58),
      labels: [
        { name: 'bug', color: 'd73a4a' },
        { name: 'perf', color: null },
      ],
      excerpt: 'Summary Fixes the scheduler deadlock in the pool.',
      additions: 120,
      deletions: 7,
    });
  });

  it("gives a Bot author REST's [bot], once, on issues and pull requests", () => {
    const bot = { author: { __typename: 'Bot', login: 'dependabot' } };
    expect(readThread(pullNode(bot))).toMatchObject({ author: 'dependabot[bot]' });
    expect(readThread(issueNode(bot))).toMatchObject({ author: 'dependabot[bot]' });
    expect(readThread(pullNode({ author: { __typename: 'Bot', login: 'renovate[bot]' } }))).toMatchObject({
      author: 'renovate[bot]',
    });
    expect(readThread(pullNode({ author: { __typename: 'User', login: 'ghost' } }))).toMatchObject({ author: 'ghost' });
    expect(readThread(pullNode({ author: null }))).toMatchObject({ author: null });
  });

  it('ends a closed one at its close time, an open one never, a merge with no time at the close', () => {
    expect(readThread({ ...merged, state: 'CLOSED', merged: false })).toMatchObject({
      status: 'closed',
      endedAt: Date.UTC(2026, 10, 5, 10),
    });
    expect(readThread({ ...merged, mergedAt: null })).toMatchObject({
      status: 'merged',
      endedAt: Date.UTC(2026, 10, 5, 10),
    });
    expect(readThread({ ...merged, state: 'OPEN', merged: false })).toMatchObject({ status: 'open', endedAt: null });
    expect(
      readThread(issueNode({ state: 'CLOSED', stateReason: 'COMPLETED', closedAt: '2026-11-05T10:00:00Z' })),
    ).toMatchObject({ kind: 'issue', endedAt: Date.UTC(2026, 10, 5, 10) });
  });

  it('drops a detail that does not read and keeps the rest', () => {
    expect(
      readThread({
        ...merged,
        author: { __typename: 'User', login: 'not a login' },
        createdAt: 'yesterday',
        labels: { nodes: 'bug' },
        body: 7,
        additions: -1,
        deletions: 1.5,
      }),
    ).toMatchObject({
      author: null,
      openedAt: null,
      labels: [],
      excerpt: null,
      additions: null,
      deletions: null,
      endedAt: Date.UTC(2026, 10, 5, 9, 59, 58),
    });
  });
});

describe('cleanTime', () => {
  it("reads GitHub's ISO times and nothing else", () => {
    expect(cleanTime('2026-11-03T09:15:00Z')).toBe(Date.UTC(2026, 10, 3, 9, 15));
    expect(cleanTime('2026-11-03T09:15:00+02:00')).toBe(Date.UTC(2026, 10, 3, 7, 15));
    expect(cleanTime('soon')).toBeNull();
    expect(cleanTime('2026-13-45T99:00:00Z')).toBeNull();
    expect(cleanTime(1_764_400_000_000)).toBeNull();
    expect(cleanTime(`2026-11-03T09:15:00Z${' '.repeat(40)}`)).toBeNull();
  });
});

describe('cleanLabels', () => {
  it(`keeps at most ${LABELS_MAX} named labels, each name one line of at most ${LABEL_MAX}`, () => {
    const many = Array.from({ length: 14 }, (_, i) => ({ name: `l${i}`, color: '0e8a16' }));
    expect(cleanLabels(many)).toHaveLength(LABELS_MAX);
    expect(cleanLabels([{ name: ' ', color: '0e8a16' }, 'bug', null, { name: `x\n${'y'.repeat(80)}` }])).toEqual([
      { name: `x ${'y'.repeat(LABEL_MAX - 2)}`, color: null },
    ]);
    expect(cleanLabels({ name: 'bug' })).toEqual([]);
    expect(
      cleanLabels([
        { name: 'a', color: '#0e8a16' },
        { name: 'b', color: '0e8a1' },
      ]),
    ).toEqual([
      { name: 'a', color: null },
      { name: 'b', color: null },
    ]);
  });
});

describe('readCommit', () => {
  it('reads the first line of the message', () => {
    expect(readCommit(commitNode({ message: 'Add WordPress Studio support to gh skill' }))).toEqual({
      kind: 'commit',
      title: 'Add WordPress Studio support to gh skill',
      ...NO_COMMIT,
    });
    expect(readCommit(commitNode({ message: null }))).toBeNull();
    expect(readCommit(commitNode({ message: '\n\nbody only' }))).toBeNull();
    expect(readCommit({ ...commitNode(), __typename: 'Tree' })).toBeNull();
    expect(readCommit(null)).toBeNull();
  });

  const full = commitNode({
    message:
      'Fix the pool\r\n\nThe pool held a lock.\n\n- one\n- two\n\nCo-authored-by: A <a@b.c>\nSigned-off-by: A <a@b.c>',
    author: { name: 'Octo Cat', user: { login: 'octocat' } },
    committedDate: '2026-11-04T12:00:00Z',
    additions: 120,
    deletions: 7,
  });

  it('reads the author, the commit time, the line counts and the rest of the message', () => {
    expect(readCommit(full)).toEqual({
      kind: 'commit',
      title: 'Fix the pool',
      author: 'octocat',
      committedAt: Date.UTC(2026, 10, 4, 12),
      additions: 120,
      deletions: 7,
      excerpt: 'The pool held a lock. one two',
    });
  });

  it("keeps an app's login as GraphQL gives it, [bot] included", () => {
    expect(readCommit({ ...full, author: { name: 'renovate', user: { login: 'renovate[bot]' } } })).toMatchObject({
      author: 'renovate[bot]',
    });
  });

  it('names the author from the commit when GitHub has no account for it', () => {
    expect(readCommit({ ...full, author: { name: 'Octo Cat', user: null } })).toMatchObject({ author: 'Octo Cat' });
    expect(readCommit({ ...full, author: { name: 'n'.repeat(140), user: null } })).toMatchObject({
      author: 'n'.repeat(NAME_MAX),
    });
    expect(readCommit({ ...full, author: { name: null, user: null } })).toMatchObject({ author: null });
    expect(readCommit({ ...full, author: null })).toMatchObject({ author: null });
  });

  it('drops counts that are not whole and not negative', () => {
    expect(readCommit({ ...full, additions: -1, deletions: 1.5 })).toMatchObject({
      additions: null,
      deletions: null,
    });
    expect(readCommit({ ...full, additions: '12', message: 'One line' })).toMatchObject({
      additions: null,
      excerpt: null,
    });
  });
});

describe('readRelease', () => {
  it('reads the name, the author, both times and the start of the notes', () => {
    const node = releaseNode({
      createdAt: '2026-12-28T08:38:59Z',
      publishedAt: '2026-12-28T08:50:22Z',
      author: { __typename: 'User', login: 'github-actions[bot]' },
      description: '## Fixes\n\n- One **fix**',
    });
    expect(readRelease(node)).toEqual({
      kind: 'release',
      status: 'published',
      title: 'Version 1.2.3',
      author: 'github-actions[bot]',
      openedAt: Date.UTC(2026, 11, 28, 8, 38, 59),
      publishedAt: Date.UTC(2026, 11, 28, 8, 50, 22),
      excerpt: 'Fixes One fix',
    });
  });

  it('is titled by its tag when it has no name', () => {
    for (const name of [null, '', '  ']) {
      expect(readRelease(releaseNode({ name, tagName: '@napi-rs/image@1.17.1' }))).toEqual({
        kind: 'release',
        status: 'published',
        title: '@napi-rs/image@1.17.1',
        ...NO_RELEASE,
      });
    }
  });

  it('reads a draft before a pre-release, and a pre-release before the latest', () => {
    const status = (fields: Record<string, unknown>) => readRelease(releaseNode(fields));
    expect(status({ isLatest: true })).toMatchObject({ status: 'latest' });
    expect(status({ isPrerelease: true, isLatest: true })).toMatchObject({ status: 'prerelease' });
    expect(status({ isDraft: true, isPrerelease: true })).toMatchObject({ status: 'draft' });
  });

  it('refuses what is not a release', () => {
    expect(readRelease(null)).toBeNull();
    expect(readRelease(commitNode())).toBeNull();
    expect(readRelease(releaseNode({ name: null, tagName: null }))).toBeNull();
  });
});

describe('readAdvisory', () => {
  it('reads the two recorded advisories', () => {
    expect(
      readAdvisory({ severity: null, state: 'closed', summary: 'Advisory request: aliased mutable External' }),
    ).toEqual({
      kind: 'advisory',
      status: 'closed',
      severity: null,
      title: 'Advisory request: aliased mutable External',
      ...NO_ADVISORY,
    });
    expect(
      readAdvisory({
        severity: 'low',
        state: 'published',
        summary: 'Verbose and debug HTTP logging in gh bypasses the terminal escape sequence check',
      }),
    ).toEqual({
      kind: 'advisory',
      status: 'published',
      severity: 'low',
      title: 'Verbose and debug HTTP logging in gh bypasses the terminal escape sequence check',
      ...NO_ADVISORY,
    });
  });

  it('takes every state and severity GitHub lists, and no other', () => {
    for (const state of ['triage', 'draft', 'published', 'closed', 'withdrawn']) {
      expect(readAdvisory({ summary: 's', severity: null, state })).toMatchObject({ status: state });
    }
    for (const severity of ['critical', 'high', 'medium', 'low']) {
      expect(readAdvisory({ summary: 's', severity, state: 'published' })).toMatchObject({ severity });
    }
    expect(readAdvisory({ summary: 's', severity: 'moderate', state: 'published' })).toEqual({
      kind: 'advisory',
      status: 'published',
      severity: null,
      title: 's',
      ...NO_ADVISORY,
    });
    expect(readAdvisory({ summary: 's', severity: 'low', state: 'open' })).toBeNull();
    expect(readAdvisory({ severity: 'low', state: 'published' })).toBeNull();
    expect(readAdvisory('{"summary":"s"}')).toBeNull();
  });

  it('reads the author, both times, the CVE id and the description', () => {
    const body = {
      summary: 's',
      severity: 'high',
      state: 'published',
      author: { login: 'reporter', type: 'User' },
      created_at: '2026-11-01T00:00:00Z',
      published_at: '2026-11-02T00:00:00Z',
      cve_id: 'CVE-2026-12345',
      description: '### Impact\nA path escapes the root.',
    };
    expect(readAdvisory(body)).toEqual({
      kind: 'advisory',
      status: 'published',
      severity: 'high',
      title: 's',
      author: 'reporter',
      openedAt: Date.UTC(2026, 10, 1),
      publishedAt: Date.UTC(2026, 10, 2),
      cve: 'CVE-2026-12345',
      excerpt: 'Impact A path escapes the root.',
    });
    for (const cve_id of ['CVE-26-1234', 'CVE-2026-123', 'cve-2026-1234', 'CVE-2026-12a4', 'CVE-2026-1234 ', 7]) {
      expect(readAdvisory({ ...body, cve_id })).toMatchObject({ cve: null });
    }
    expect(readAdvisory({ ...body, author: 'reporter' })).toMatchObject({ author: null });
  });
});

describe('readToken', () => {
  it('takes one line of letters, digits and _', () => {
    expect(readToken('gho_abc123\n')).toBe('gho_abc123');
    expect(readToken('github_pat_11AB_cd\r\n')).toBe('github_pat_11AB_cd');
    expect(readToken('0123456789abcdef0123456789abcdef01234567')).toBe('0123456789abcdef0123456789abcdef01234567');
  });

  it.each([
    ['nothing', ''],
    ['a bare newline', '\n'],
    ['two lines', 'gho_a\ngho_b\n'],
    ['a space', 'gho_a b\n'],
    ['a leading space', ' gho_a\n'],
    ['an error line', 'no oauth token found for github.com\n'],
    ['a 256-character line', `${'a'.repeat(256)}\n`],
  ])('refuses %s', (_what, stdout) => {
    expect(readToken(stdout)).toBeNull();
  });
});
