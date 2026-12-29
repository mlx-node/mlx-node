/**
 * What `mlx_github` answers, from the shapes GitHub's GraphQL and REST answers have, through the real service, broker and
 * socket: the four tools, what is noted before a private text leaves, the limits, refusals, and the switch with the
 * sign-in behind it. A scripted `gh` and a scripted `fetch`: no real `gh` runs and no request leaves the process. Every
 * repository and person is invented.
 */

import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { FRESH_WAIT_MS, GithubAccountService } from '../src/chat/github-account/service.js';
import { parseGithubSettings } from '../src/chat/github-account/settings.js';
import type { GithubArgs } from '../src/chat/github/args.js';
import { askGithub } from '../src/chat/github/broker-client.js';
import { RESULT_MAX_BYTES, RESULT_MAX_CHARS } from '../src/chat/github/broker-wire.js';
import { errorText, parseGithubResultText, type GithubResult } from '../src/chat/github/result-text.js';
import { CHECK_PAGES_MAX, CHECK_PAGES_MS } from '../src/github/agent-queries.js';
import { localMinute } from '../src/github/agent-read.js';
import { GRAPHQL_URL } from '../src/github/api.js';
import { GithubService } from '../src/github/service.js';
import {
  deferred,
  exit,
  fakeGh,
  type FakeGh,
  type FakeGhScript,
  hang,
  json,
  signedIn,
  signedOut,
  TOKEN,
  TOKEN_2,
} from './helpers/fake-gh.js';

type Json = Record<string, unknown>;

const PRIVATE = { nameWithOwner: 'kite-labs/kite', isPrivate: true };
const PUBLIC = { nameWithOwner: 'mira-t/knots', isPrivate: false };
const AT = '2026-12-28T17:30:00Z';
const SOON = localMinute(Date.parse(AT));

function pullRow(fields: Json = {}): Json {
  return {
    __typename: 'PullRequest',
    number: 12,
    title: 'Fix the line tension',
    state: 'OPEN',
    isDraft: false,
    updatedAt: AT,
    author: { __typename: 'User', login: 'mira-t' },
    repository: PRIVATE,
    reviewDecision: 'CHANGES_REQUESTED',
    statusCheckRollup: { state: 'FAILURE' },
    ...fields,
  };
}

function issueRow(fields: Json = {}): Json {
  return {
    __typename: 'Issue',
    number: 9,
    title: 'The spool jams',
    issueState: 'OPEN',
    stateReason: null,
    updatedAt: AT,
    author: { __typename: 'User', login: 'ben-o' },
    repository: PUBLIC,
    ...fields,
  };
}

const found = (nodes: unknown[], issueCount = nodes.length): Json => ({ issueCount, nodes });

function notification(fields: Json = {}, subject: Json = {}): Json {
  return {
    id: '1',
    unread: true,
    reason: 'review_requested',
    updated_at: AT,
    subject: {
      title: 'Fix the line tension',
      url: 'https://api.github.com/repos/kite-labs/kite/pulls/12',
      type: 'PullRequest',
      ...subject,
    },
    repository: { full_name: 'kite-labs/kite', private: true },
    ...fields,
  };
}

function checkRun(name: string, conclusion: string | null, fields: Json = {}): Json {
  return {
    __typename: 'CheckRun',
    name,
    status: conclusion === null ? 'IN_PROGRESS' : 'COMPLETED',
    conclusion,
    title: null,
    detailsUrl: 'https://github.com/kite-labs/kite/actions/runs/1/job/2',
    startedAt: AT,
    checkSuite: { workflowRun: { event: 'pull_request', workflow: { name: 'CI' } } },
    ...fields,
  };
}

function rollup(nodes: unknown[], fields: Json = {}): Json {
  return {
    contexts: { totalCount: nodes.length, checkRunCountsByState: [], statusContextCountsByState: [], nodes, ...fields },
  };
}

const comment = (bodyText: string, fields: Json = {}): Json => ({
  author: { __typename: 'User', login: 'ben-o' },
  bodyText,
  createdAt: AT,
  isMinimized: false,
  ...fields,
});

function pullItem(fields: Json = {}): Json {
  return {
    __typename: 'PullRequest',
    number: 12,
    title: 'Fix the line tension',
    createdAt: AT,
    updatedAt: AT,
    author: { __typename: 'Bot', login: 'knot-helper' },
    labels: { nodes: [{ name: 'bug' }] },
    bodyText: 'The line snaps in strong wind.',
    comments: { totalCount: 1, nodes: [comment('I can see it too.')] },
    state: 'OPEN',
    isDraft: false,
    additions: 120,
    deletions: 14,
    changedFiles: 6,
    mergeable: 'CONFLICTING',
    reviewDecision: 'REVIEW_REQUIRED',
    reviews: { nodes: [] },
    statusCheckRollup: rollup([checkRun('build', 'FAILURE'), checkRun('lint', 'SUCCESS')]),
    ...fields,
  };
}

const inRepo = (fields: Json, repo: Json = PRIVATE, errors?: unknown[]): Response =>
  json({ data: { repository: { ...repo, ...fields } }, ...(errors === undefined ? {} : { errors }) });

/** GitHub keeps one part of an answer back: that part is null, and this error names it. */
const refusedPart = (...path: (string | number)[]): Json => ({ type: 'FORBIDDEN', path, message: 'secret' });
const CHECKS_OF_PULL = ['repository', 'issueOrPullRequest', 'statusCheckRollup'];
const CHECKS_OF_BRANCH = ['repository', 'branch', 'target', 'statusCheckRollup'];

interface Rig {
  gh: FakeGh;
  github: GithubService;
  account: GithubAccountService;
  dir: string;
  settings: string;
  noted: string[];
  served: number;
  allow: boolean;
  /** Asks one tool over the socket with a session's key. */
  ask: (tool: string, args?: GithubArgs, signal?: AbortSignal) => Promise<string>;
}

const rigs: Rig[] = [];

afterEach(async () => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  for (const rig of rigs.splice(0)) {
    await rig.account.close();
    rmSync(rig.dir, { recursive: true, force: true });
  }
});

/** The service with the switch in its file (`null`: no file). */
function make(script: FakeGhScript = {}, options: { on?: boolean | null; extra?: Json } = {}): Rig {
  const { on = true, extra = {} } = options;
  const dir = mkdtempSync(join(tmpdir(), 'ga-'));
  const settings = join(dir, 'github.json');
  if (on !== null) writeFileSync(settings, JSON.stringify({ version: 1, useInPersonal: on }));
  const gh = fakeGh(script, extra);
  const github = new GithubService(gh.deps);
  const account = new GithubAccountService({
    github,
    paths: { settings, brokerDir: join(dir, 's') },
    now: gh.deps.now,
  });
  let key: string | null = null;
  const rig: Rig = {
    gh,
    github,
    account,
    dir,
    settings,
    noted: [],
    served: 0,
    allow: true,
    ask: async (tool, args = {}, signal) => {
      if (key === null) {
        await account.fresh();
        key = account.issueKey('personal');
      }
      return askGithub(account.endpoint, { key: key!, tool, args }, signal);
    },
  };
  account.attach({
    servedChanged: () => {
      rig.served += 1;
    },
    stateChanged: () => {},
    privateRead: () => {
      rig.noted.push('private');
      return rig.allow;
    },
    textRead: () => {
      rig.noted.push('text');
      return rig.allow;
    },
  });
  rigs.push(rig);
  return rig;
}

function parsed<K extends GithubResult['kind']>(text: string, kind: K): Extract<GithubResult, { kind: K }> {
  const result = parseGithubResultText(text);
  if (result?.kind !== kind) throw new Error(`not a ${kind}: ${text}`);
  return result as Extract<GithubResult, { kind: K }>;
}

describe('github_inbox', () => {
  const searches = (fields: Json = {}): Response =>
    json({
      data: {
        reviews: found([pullRow()], 23),
        pulls: found([pullRow({ number: 14, reviewDecision: 'APPROVED', statusCheckRollup: null, isDraft: true })]),
        issues: found([issueRow()]),
        ...fields,
      },
    });

  it('holds the reviews, the own pull requests, the issues and the notifications', async () => {
    const rig = make({ graphql: () => searches(), rest: () => json([notification()]) });
    const inbox = parsed(await rig.ask('github_inbox'), 'inbox');
    expect(inbox.reviews).toEqual({
      total: 23,
      rows: [
        {
          ref: 'kite-labs/kite#12',
          type: 'pull',
          state: 'open',
          private: true,
          by: 'mira-t',
          updated: SOON,
          review: 'changes-requested',
          checks: 'failed',
          title: 'Fix the line tension',
        },
      ],
    });
    expect(inbox.pulls!.rows[0]).toMatchObject({ state: 'draft', review: 'approved', checks: null });
    expect(inbox.issues!.rows[0]).toMatchObject({
      ref: 'mira-t/knots#9',
      type: 'issue',
      state: 'open',
      private: false,
    });
    expect(inbox.notifications!.rows).toEqual([
      {
        ref: 'kite-labs/kite#12',
        type: 'pull',
        private: true,
        reason: 'review-requested',
        unread: true,
        updated: SOON,
        title: 'Fix the line tension',
      },
    ]);
    const { variables } = rig.gh.graphCalls[0]!;
    expect(variables).toEqual({
      reviews: 'is:open is:pr review-requested:@me sort:updated-desc',
      pulls: 'is:open is:pr author:@me sort:updated-desc',
      issues: 'is:open is:issue assignee:@me sort:updated-desc',
    });
    const bell = new URL(rig.gh.requests.find((request) => request.url !== GRAPHQL_URL)!.url);
    expect(bell.href).toBe('https://api.github.com/notifications?participating=true&per_page=50');
  });

  it('asks for the read notifications too when it is given days, from a date the host works out', async () => {
    const rig = make({ graphql: () => searches(), rest: () => json([]) });
    await rig.ask('github_inbox', { days: 7 });
    const bell = new URL(rig.gh.requests.find((request) => request.url !== GRAPHQL_URL)!.url);
    const since = new Date(rig.gh.deps.now!() - 7 * 86_400_000).toISOString().slice(0, 19);
    expect(Object.fromEntries(bell.searchParams)).toEqual({
      participating: 'true',
      per_page: '50',
      all: 'true',
      since: `${since}Z`,
    });
  });

  it.each([403, 404, 502])('loses only the notifications when GitHub answers %i for them', async (status) => {
    const rig = make({ graphql: () => searches(), rest: () => json({ message: 'no' }, status) });
    const text = await rig.ask('github_inbox');
    const inbox = parsed(text, 'inbox');
    expect(inbox.notifications).toBeNull();
    expect(inbox.reviews!.rows).toHaveLength(1);
    expect(text).toContain('== notifications: not available');
  });

  it('is no answer at all when the searches fail', async () => {
    const rig = make({ graphql: () => json({ message: 'no' }, 502), rest: () => json([notification()]) });
    expect(await rig.ask('github_inbox')).toBe(errorText('failed'));
    expect(rig.noted).toEqual([]);
  });

  it('counts a notification with no word of its repository as private', async () => {
    const quiet = { reviews: found([]), pulls: found([]), issues: found([]) };
    const open = { full_name: 'mira-t/knots', private: false };
    const rig = make({
      graphql: () => searches(quiet),
      rest: () => json([notification({ repository: open }, { type: 'Release', url: null })]),
    });
    expect(parsed(await rig.ask('github_inbox'), 'inbox').notifications!.rows[0]).toMatchObject({
      ref: 'mira-t/knots',
      type: 'release',
      private: false,
    });
    const unknown = make({
      graphql: () => searches(quiet),
      rest: () => json([notification({ repository: { full_name: 'mira-t/knots' } })]),
    });
    expect(parsed(await unknown.ask('github_inbox'), 'inbox').notifications!.rows[0]!.private).toBe(true);
    expect([rig.noted, unknown.noted]).toEqual([['text'], ['private']]);
  });

  it('counts an alert, and a type it does not know, as private in a public repository too', async () => {
    const open = { full_name: 'mira-t/knots', private: false };
    const note = async (type: string): Promise<unknown[]> => {
      const rig = make({
        graphql: () => searches({ reviews: found([]), pulls: found([]), issues: found([]) }),
        rest: () => json([notification({ repository: open }, { type, url: null, title: 'Unsafe knot in rope 1.2' })]),
      });
      const row = parsed(await rig.ask('github_inbox'), 'inbox').notifications!.rows[0]!;
      return [row.type, row.private, ...rig.noted];
    };
    expect(await note('RepositoryVulnerabilityAlert')).toEqual(['alert', true, 'private']);
    expect(await note('RepositoryDependabotAlertsThread')).toEqual(['alert', true, 'private']);
    expect(await note('RepositoryAdvisory')).toEqual(['other', true, 'private']);
    expect(await note('Release')).toEqual(['release', false, 'text']);
    expect(await note('Discussion')).toEqual(['discussion', false, 'text']);
  });

  it('stays in its limits, and the notifications go before what waits for the user', async () => {
    const title = '風'.repeat(300);
    const rows = Array.from({ length: 10 }, (_, n) => pullRow({ number: n + 1, title }));
    const rig = make({
      graphql: () => searches({ reviews: found(rows), pulls: found(rows), issues: found(rows) }),
      rest: () => json(Array.from({ length: 50 }, () => notification({}, { title }))),
    });
    const text = await rig.ask('github_inbox');
    expect(text.length).toBeLessThanOrEqual(RESULT_MAX_CHARS);
    expect(Buffer.byteLength(text)).toBeLessThanOrEqual(RESULT_MAX_BYTES);
    const inbox = parsed(text, 'inbox');
    expect(inbox.notifications).toMatchObject({ total: 50 });
    expect(inbox.notifications!.rows.length).toBeLessThan(10);
    expect(inbox.reviews!.rows.length).toBeGreaterThanOrEqual(inbox.notifications!.rows.length);
    expect(inbox.reviews!.total).toBe(10);
  });
});

describe('github_inbox and the checks GitHub keeps back', () => {
  it('says so on that row alone', async () => {
    const rig = make({
      graphql: () =>
        json({
          data: {
            reviews: found([]),
            pulls: found([
              pullRow({ number: 1, statusCheckRollup: null }),
              null,
              pullRow({ number: 3, statusCheckRollup: null }),
              pullRow({ number: 4, statusCheckRollup: { state: 'SUCCESS' } }),
            ]),
            issues: found([issueRow()]),
          },
          errors: [refusedPart('pulls', 'nodes', 2, 'statusCheckRollup')],
        }),
      rest: () => json([]),
    });
    const text = await rig.ask('github_inbox');
    const inbox = parsed(text, 'inbox');
    expect(inbox.pulls!.rows.map((row) => [row.ref, row.checks])).toEqual([
      ['kite-labs/kite#1', null],
      ['kite-labs/kite#3', 'not-available'],
      ['kite-labs/kite#4', 'passed'],
    ]);
    expect(inbox.issues!.rows[0]!.checks).toBeNull();
    expect(text).not.toContain('secret');
  });
});

describe('github_search', () => {
  it('searches with the words of the call, in one repository when it names one', async () => {
    const rig = make({ graphql: () => json({ data: { found: found([issueRow(), pullRow()], 57) } }) });
    const list = parsed(
      await rig.ask('github_search', { query: 'is:open jam', repo: 'kite-labs/kite', max: 5 }),
      'list',
    );
    expect(rig.gh.graphCalls[0]!.variables).toEqual({ query: 'is:open jam repo:kite-labs/kite', max: 5 });
    expect(list).toMatchObject({ total: 57, query: 'is:open jam', repo: 'kite-labs/kite' });
    expect(list.rows.map((row) => row.ref)).toEqual(['mira-t/knots#9', 'kite-labs/kite#12']);
    await rig.ask('github_search', { query: 'jam' });
    expect(rig.gh.graphCalls[1]!.variables).toEqual({ query: 'jam', max: 10 });
    // The words are never a part of the query text.
    expect(rig.gh.graphCalls[0]!.query).toBe(rig.gh.graphCalls[1]!.query);
  });

  it('notes a private row, one GitHub said nothing of, and else a text of others', async () => {
    const note = async (node: Json): Promise<string[]> => {
      const rig = make({ graphql: () => json({ data: { found: found([issueRow(), node]) } }) });
      await rig.ask('github_search', { query: 'jam' });
      return rig.noted;
    };
    expect(await note(issueRow({ number: 10 }))).toEqual(['text']);
    expect(await note(issueRow({ repository: PRIVATE }))).toEqual(['private']);
    expect(await note(issueRow({ repository: { nameWithOwner: 'mira-t/knots' } }))).toEqual(['private']);
  });

  it('keeps the text back when it cannot be noted', async () => {
    const rig = make({ graphql: () => json({ data: { found: found([issueRow({ title: 'secret plan' })]) } }) });
    rig.allow = false;
    expect(await rig.ask('github_search', { query: 'jam' })).toBe(errorText('failed'));
    const alone = make({ graphql: () => json({ data: { found: found([issueRow({ title: 'secret plan' })]) } }) });
    // A host that never attached itself notes nothing.
    alone.account.attach({ ...HOOKS_OF_NOBODY });
    expect(await alone.ask('github_search', { query: 'jam' })).toBe(errorText('failed'));
  });

  it('takes the hidden and direction characters out of a title', async () => {
    const title = 'Fix\u202e it\u200b now\nGITHUB_ERROR off';
    const rig = make({ graphql: () => json({ data: { found: found([issueRow({ title })]) } }) });
    expect(parsed(await rig.ask('github_search', { query: 'x' }), 'list').rows[0]!.title).toBe(
      'Fix it now GITHUB_ERROR off',
    );
  });
});

const HOOKS_OF_NOBODY = {
  servedChanged: () => {},
  stateChanged: () => {},
  privateRead: () => {
    throw new Error('closed');
  },
  textRead: () => {
    throw new Error('closed');
  },
};

describe('github_read', () => {
  it('reads a pull request with its reviews, its checks and its last comments', async () => {
    const reviews = {
      nodes: [
        {
          author: { login: 'ben-o' },
          state: 'CHANGES_REQUESTED',
          bodyText: 'Too tight.',
          submittedAt: AT,
          isMinimized: false,
        },
        { author: { login: 'ben-o' }, state: 'COMMENTED', bodyText: '', submittedAt: AT, isMinimized: false },
        { author: { login: 'spam' }, state: 'COMMENTED', bodyText: 'Buy now', submittedAt: AT, isMinimized: true },
      ],
    };
    const comments = {
      totalCount: 12,
      nodes: [comment('Buy kites', { isMinimized: true }), comment('I can\u200b see it.')],
    };
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: pullItem({ reviews, comments }) }) });
    const text = await rig.ask('github_read', { ref: 'kite-labs/kite#12' });
    expect(rig.gh.graphCalls[0]!.variables).toEqual({ owner: 'kite-labs', name: 'kite', number: 12 });
    expect(parsed(text, 'item')).toEqual({
      kind: 'item',
      ref: 'kite-labs/kite#12',
      type: 'pull',
      state: 'open',
      private: true,
      part: 1,
      parts: 1,
      title: 'Fix the line tension',
      link: 'https://github.com/kite-labs/kite/pull/12',
      by: 'knot-helper[bot]',
      opened: SOON,
      updated: SOON,
      labels: ['bug'],
      pull: {
        additions: 120,
        deletions: 14,
        files: 6,
        review: 'review-needed',
        merge: 'conflicts',
        checks: { failed: 1, running: 0, passed: 1, skipped: 0 },
      },
      comments: 12,
      blocks: [
        { kind: 'text', by: null, at: null, state: null, continued: false, text: 'The line snaps in strong wind.' },
        { kind: 'review', by: 'ben-o', at: SOON, state: 'changes-requested', continued: false, text: 'Too tight.' },
        { kind: 'comment', by: 'ben-o', at: SOON, state: null, continued: false, text: 'I can see it.' },
      ],
    });
    expect(rig.noted).toEqual(['private']);
    expect(text).not.toContain('Buy');
  });

  it('reads an issue of a public repository, closed as not planned', async () => {
    const item = {
      ...issueRow({ issueState: 'CLOSED', stateReason: 'DUPLICATE' }),
      createdAt: AT,
      labels: { nodes: [] },
      bodyText: '',
      comments: { totalCount: 0, nodes: [] },
    };
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: item }, PUBLIC) });
    expect(parsed(await rig.ask('github_read', { ref: 'mira-t/knots#9' }), 'item')).toMatchObject({
      type: 'issue',
      state: 'not-planned',
      private: false,
      link: 'https://github.com/mira-t/knots/issues/9',
      pull: null,
      blocks: [],
    });
    expect(rig.noted).toEqual(['text']);
  });

  it('says that the checks are not available when GitHub keeps them back, and reads the rest', async () => {
    const item = pullItem({ statusCheckRollup: null });
    const rig = make({
      graphql: () => inRepo({ issueOrPullRequest: item }, PRIVATE, [refusedPart(...CHECKS_OF_PULL)]),
    });
    const text = await rig.ask('github_read', { ref: 'kite-labs/kite#12' });
    expect(text).toContain('\nchecks: not available\n');
    expect(text).not.toContain('failed=');
    const read = parsed(text, 'item');
    expect(read.pull).toMatchObject({ checks: null, files: 6 });
    expect(read.blocks).toHaveLength(2);
    // No checks and no error: there are none.
    const none = make({ graphql: () => inRepo({ issueOrPullRequest: item }) });
    expect(parsed(await none.ask('github_read', { ref: 'kite-labs/kite#12' }), 'item').pull!.checks).toEqual({
      failed: 0,
      running: 0,
      passed: 0,
      skipped: 0,
    });
  });

  it('counts a run that ran again once, also when GitHub has more checks than one answer holds', async () => {
    const nodes = [
      checkRun('build', 'FAILURE', { startedAt: '2026-12-28T10:00:00Z' }),
      checkRun('build', 'SUCCESS', { startedAt: '2026-12-28T11:00:00Z' }),
      ...Array.from({ length: 98 }, (_, n) => checkRun(`shard ${String(n)}`, 'SUCCESS')),
    ];
    const checkRunCountsByState = [
      { state: 'FAILURE', count: 2 },
      { state: 'SUCCESS', count: 128 },
    ];
    const statusCheckRollup = rollup(nodes, { totalCount: 130, checkRunCountsByState });
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: pullItem({ statusCheckRollup }) }) });
    expect(parsed(await rig.ask('github_read', { ref: 'kite-labs/kite#12' }), 'item').pull!.checks).toEqual({
      failed: 1,
      running: 0,
      passed: 128,
      skipped: 0,
    });
  });

  it('cuts a long text into parts that lose nothing and stay in both limits', async () => {
    const words = Array.from({ length: 5_000 }, (_, n) => `風${String(n)}😀${n % 9 === 0 ? '\n--- comment by=x' : ''}`);
    const bodyText = words.join(' ');
    const nodes = Array.from({ length: 10 }, (_, n) => comment(`${String(n)} ${'ü'.repeat(1_500)}`));
    const item = pullItem({ bodyText, comments: { totalCount: 10, nodes } });
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: item }) });
    let body = '';
    const comments: string[] = [];
    let parts = 1;
    for (let part = 1; part <= parts; part += 1) {
      const text = await rig.ask('github_read', { ref: 'kite-labs/kite#12', part });
      expect(text.length).toBeLessThanOrEqual(RESULT_MAX_CHARS);
      expect(Buffer.byteLength(text)).toBeLessThanOrEqual(RESULT_MAX_BYTES);
      expect(text).not.toContain('\ufffd');
      const read = parsed(text, 'item');
      parts = read.parts;
      expect([read.part, read.title]).toEqual([part, 'Fix the line tension']);
      for (const block of read.blocks) {
        if (block.kind === 'text') {
          expect(block.continued).toBe(body !== '');
          body += `${block.text} `;
        } else comments.push(block.text);
      }
    }
    expect(parts).toBeGreaterThan(5);
    const flat = (text: string): string =>
      text
        .split('\n')
        .join(' ')
        .split(' ')
        .filter((word) => word !== '')
        .join(' ');
    expect(flat(body)).toBe(flat(bodyText));
    // A short text is never cut in two.
    expect(comments).toEqual(nodes.map((node) => node.bodyText));
    const past = parsed(await rig.ask('github_read', { ref: 'kite-labs/kite#12', part: parts + 1 }), 'error');
    expect(past.sentence).toContain(`There are only ${String(parts)} parts`);
  });
});

describe('github_checks', () => {
  it('lists the checks of a pull request, failed ones first, and counts a check that ran again once', async () => {
    const nodes = [
      checkRun('lint', 'SUCCESS'),
      checkRun('build', 'FAILURE', { startedAt: '2026-12-28T10:00:00Z', title: 'old run' }),
      checkRun('build', 'SUCCESS', { startedAt: '2026-12-28T11:00:00Z' }),
      checkRun('wind tunnel', 'TIMED_OUT'),
      checkRun('docs', null),
      checkRun('nightly', 'SKIPPED'),
      {
        __typename: 'StatusContext',
        context: 'deploy/preview',
        state: 'ERROR',
        description: 'No\u202e space left',
        targetUrl: 'https://ci.example/7',
        createdAt: AT,
      },
    ];
    const item = {
      __typename: 'PullRequest',
      title: 'Fix the line tension',
      headRefOid: '0a1b2c3d4e5f',
      statusCheckRollup: rollup(nodes),
    };
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: item }) });
    expect(parsed(await rig.ask('github_checks', { target: 'kite-labs/kite#12' }), 'checks')).toEqual({
      kind: 'checks',
      target: 'kite-labs/kite#12',
      state: 'failed',
      private: true,
      counts: { failed: 2, running: 1, passed: 2, skipped: 1 },
      title: 'Fix the line tension',
      commit: '0a1b2c3',
      rows: [
        {
          state: 'failed',
          name: 'CI / wind tunnel',
          about: 'timed out',
          link: 'https://github.com/kite-labs/kite/actions/runs/1/job/2',
        },
        { state: 'failed', name: 'deploy/preview', about: 'No space left', link: 'https://ci.example/7' },
        { state: 'running', name: 'CI / docs', about: null, link: null },
        { state: 'passed', name: 'CI / lint', about: null, link: null },
        { state: 'passed', name: 'CI / build', about: null, link: null },
        { state: 'skipped', name: 'CI / nightly', about: null, link: null },
      ],
    });
    expect(rig.noted).toEqual(['private']);
  });

  it('keeps the checks of two apps and of two workflow files apart, also with one name', async () => {
    const suite = (app: number, workflow: number): Json => ({
      checkSuite: {
        app: { databaseId: app },
        workflowRun: { event: 'push', workflow: { databaseId: workflow, name: 'CI' } },
      },
    });
    const later = { startedAt: '2026-12-29T12:00:00Z' };
    const nodes = [
      checkRun('build', 'FAILURE', suite(1, 1)),
      checkRun('build', 'SUCCESS', { ...suite(1, 2), ...later }),
      checkRun('build', 'SUCCESS', { ...suite(2, 1), ...later }),
    ];
    const item = {
      __typename: 'PullRequest',
      title: 'Tie it',
      headRefOid: '0a1b2c3',
      statusCheckRollup: rollup(nodes),
    };
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: item }) });
    expect(parsed(await rig.ask('github_checks', { target: 'kite-labs/kite#12' }), 'checks')).toMatchObject({
      state: 'failed',
      counts: { failed: 1, passed: 2 },
    });
  });

  it('counts a check that waits for a new run as running, not as the old result', async () => {
    const nodes = [checkRun('build', null, { status: 'QUEUED', startedAt: null }), checkRun('build', 'SUCCESS')];
    const item = {
      __typename: 'PullRequest',
      title: 'Tie it',
      headRefOid: '0a1b2c3',
      statusCheckRollup: rollup(nodes),
    };
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: item }) });
    expect(parsed(await rig.ask('github_checks', { target: 'kite-labs/kite#12' }), 'checks')).toMatchObject({
      state: 'running',
      counts: { failed: 0, running: 1, passed: 0, skipped: 0 },
    });
  });

  it('reads the main branch and a named one', async () => {
    const target = { __typename: 'Commit', oid: '0a1b2c3d4e5f', messageHeadline: 'Tie it', statusCheckRollup: null };
    const rig = make({
      graphql: (call) =>
        inRepo({ branch: { name: call.variables.branch === undefined ? 'main' : 'wind/2', target } }, PUBLIC),
    });
    expect(parsed(await rig.ask('github_checks', { target: 'mira-t/knots' }), 'checks')).toMatchObject({
      target: 'mira-t/knots@main',
      state: 'none',
      title: 'Tie it',
      rows: [],
    });
    expect(parsed(await rig.ask('github_checks', { target: 'mira-t/knots@wind/2' }), 'checks').target).toBe(
      'mira-t/knots@wind/2',
    );
    expect(rig.gh.graphCalls.map((call) => call.variables)).toEqual([
      { owner: 'mira-t', name: 'knots' },
      { owner: 'mira-t', name: 'knots', branch: 'refs/heads/wind/2' },
    ]);
  });

  it("uses GitHub's own counts when it holds back checks, and stays in its limits", async () => {
    const nodes = Array.from({ length: 100 }, (_, n) =>
      checkRun(`${'風'.repeat(110)} ${String(n)}`, n < 60 ? 'FAILURE' : 'SUCCESS', { title: '風'.repeat(300) }),
    );
    const item = {
      __typename: 'PullRequest',
      title: 'Fix',
      headRefOid: 'abc',
      statusCheckRollup: rollup(nodes, {
        totalCount: 230,
        checkRunCountsByState: [
          { state: 'FAILURE', count: 61 },
          { state: 'SUCCESS', count: 150 },
          { state: 'IN_PROGRESS', count: 9 },
        ],
        statusContextCountsByState: [{ state: 'SUCCESS', count: 10 }],
      }),
    };
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: item }) });
    const text = await rig.ask('github_checks', { target: 'kite-labs/kite#12' });
    expect(text.length).toBeLessThanOrEqual(RESULT_MAX_CHARS);
    expect(Buffer.byteLength(text)).toBeLessThanOrEqual(RESULT_MAX_BYTES);
    const checks = parsed(text, 'checks');
    expect(checks.counts).toEqual({ failed: 61, running: 9, passed: 160, skipped: 0 });
    expect(checks.rows.every((row) => row.state === 'failed')).toBe(true);
    expect(text).toContain(`listed: ${String(checks.rows.length)} of 230`);
    // The rows cut away to fit are failed ones too.
    expect(text).toContain(`\nnot listed: ${String(61 - checks.rows.length)} failed checks.`);
  });

  describe('that GitHub keeps back', () => {
    const passed = { __typename: 'StatusContext', context: 'deploy', state: 'SUCCESS', createdAt: AT };
    const ofPull = (statusCheckRollup: unknown): Json => ({
      issueOrPullRequest: { __typename: 'PullRequest', title: 'Fix', headRefOid: 'abc', statusCheckRollup },
    });
    const ofBranch = (statusCheckRollup: unknown): Json => ({
      branch: { name: 'main', target: { __typename: 'Commit', oid: 'abc', messageHeadline: 'Fix', statusCheckRollup } },
    });
    const node = (...rest: (string | number)[]): Json => refusedPart(...CHECKS_OF_PULL, 'contexts', 'nodes', ...rest);

    it.each<[string, Json, Json, string]>([
      ['all of a pull request', ofPull(null), refusedPart(...CHECKS_OF_PULL), 'no-access'],
      ['all of a branch', ofBranch(null), refusedPart(...CHECKS_OF_BRANCH), 'no-access'],
      ['the list', ofPull(rollup([], { nodes: null, totalCount: 3 })), node(), 'no-access'],
      ['each check', ofPull(rollup([null, null])), node(0), 'no-access'],
      ['a field each check must have', ofPull(rollup([null])), node(0, 'name'), 'no-access'],
      ['the check runs, but not the statuses', ofPull(rollup([passed, null])), node(1), 'no-access'],
      ['the branch', { branch: null }, refusedPart('repository', 'branch'), 'no-access'],
      ['them with no word of which part', ofPull(null), { message: 'secret' }, 'failed'],
    ])('are no result: %s', async (_what, fields, error, code) => {
      const rig = make({ graphql: () => inRepo(fields, PRIVATE, [error]) });
      const target = 'branch' in fields ? 'kite-labs/kite' : 'kite-labs/kite#12';
      const result = parsed(await rig.ask('github_checks', { target }), 'error');
      expect(result.code).toBe(code);
      expect(rig.noted).toEqual([]);
    });

    it('are read when the error is about another part, or about a detail of one', async () => {
      const errors = [refusedPart('repository', 'issueOrPullRequest', 'reviews'), node(0, 'checkSuite', 'workflowRun')];
      const bare = checkRun('build', 'FAILURE', { checkSuite: { workflowRun: null } });
      const some = make({ graphql: () => inRepo(ofPull(rollup([bare])), PRIVATE, errors) });
      const checks = parsed(await some.ask('github_checks', { target: 'kite-labs/kite#12' }), 'checks');
      expect(checks).toMatchObject({ state: 'failed', rows: [{ name: 'build' }] });
      const none = make({ graphql: () => inRepo(ofPull(null), PRIVATE, errors.slice(0, 1)) });
      expect(parsed(await none.ask('github_checks', { target: 'kite-labs/kite#12' }), 'checks').state).toBe('none');
    });
  });

  describe('past the first 100', () => {
    /** 130 checks in answers of `size`; the last one ended with `last`, all others passed. */
    function manyChecks(last: string | null, options: { size?: number; later?: FakeGhScript['graphql'] } = {}): Rig {
      const { size = 100, later } = options;
      const all = Array.from({ length: 130 }, (_, n) => checkRun(`shard ${String(n)}`, n === 129 ? last : 'SUCCESS'));
      const fields = (from: number): Json =>
        rollup(all.slice(from, from + size), {
          totalCount: 130,
          pageInfo: { hasNextPage: from + size < 130, endCursor: `c${String(from + size)}` },
          checkRunCountsByState: [
            { state: 'SUCCESS', count: last === 'SUCCESS' ? 130 : 129 },
            ...(last === 'SUCCESS' ? [] : [{ state: last ?? 'IN_PROGRESS', count: 1 }]),
          ],
        });
      return make({
        graphql: (call) => {
          const after = call.variables.after as string | undefined;
          if (after !== undefined && later !== undefined) return later(call);
          const statusCheckRollup = fields(after === undefined ? 0 : Number(after.slice(1)));
          return inRepo({
            issueOrPullRequest: { __typename: 'PullRequest', title: 'Fix', headRefOid: 'abc', statusCheckRollup },
          });
        },
      });
    }
    const ask = (rig: Rig): Promise<string> => rig.ask('github_checks', { target: 'kite-labs/kite#12' });
    const HELD_BACK = '\nnot listed: 1 failed check.';

    it.each([
      ['FAILURE', 'failed'],
      [null, 'running'],
    ] as const)('finds the one that ended with %s', async (last, state) => {
      const rig = manyChecks(last);
      const text = await ask(rig);
      const checks = parsed(text, 'checks');
      expect([checks.state, checks.rows.length]).toEqual([state, 130]);
      expect(checks.rows[0]).toMatchObject({ state, name: 'CI / shard 129' });
      expect(checks.counts).toMatchObject({ [state]: 1, passed: 129 });
      expect(rig.gh.graphCalls.map((call) => call.variables.after)).toEqual([undefined, 'c100']);
      expect(text).not.toContain('not listed:');
    });

    it('are not asked for when none failed and none is running', async () => {
      const rig = manyChecks('SUCCESS');
      expect(parsed(await ask(rig), 'checks').counts).toMatchObject({ failed: 0, passed: 130 });
      expect(rig.gh.graphCalls).toHaveLength(1);
    });

    it('are asked for a few times only, and the text says what is not listed', async () => {
      const rig = manyChecks('FAILURE', { size: 10 });
      const text = await ask(rig);
      expect(rig.gh.graphCalls).toHaveLength(CHECK_PAGES_MAX);
      const checks = parsed(text, 'checks');
      expect([checks.state, checks.counts.failed]).toEqual(['failed', 1]);
      expect(checks.rows.every((row) => row.state === 'passed')).toBe(true);
      expect(text).toContain(HELD_BACK);
    });

    it.each<[string, () => Response]>([
      ['does not come', () => json({ message: 'no' }, 502)],
      [
        'is refused',
        () =>
          inRepo(
            { issueOrPullRequest: { __typename: 'PullRequest', headRefOid: 'abc', statusCheckRollup: null } },
            PRIVATE,
            [refusedPart(...CHECKS_OF_PULL)],
          ),
      ],
      [
        'is of another commit',
        () =>
          inRepo({
            issueOrPullRequest: {
              __typename: 'PullRequest',
              headRefOid: 'def',
              statusCheckRollup: rollup([checkRun('of the next commit', 'FAILURE')]),
            },
          }),
      ],
    ])('leave the first ones as they are when a page %s', async (_what, page) => {
      const rig = manyChecks('FAILURE', { later: page });
      const text = await ask(rig);
      expect(rig.gh.graphCalls).toHaveLength(2);
      expect(parsed(text, 'checks')).toMatchObject({ state: 'failed', counts: { failed: 1, passed: 129 } });
      expect(text).toContain(HELD_BACK);
      expect(text).not.toContain('of the next commit');
    });

    it('end with their time, so the first ones still leave the host', async () => {
      const late = new AbortController();
      const real = AbortSignal.timeout.bind(AbortSignal);
      vi.spyOn(AbortSignal, 'timeout').mockImplementation((ms) => (ms === CHECK_PAGES_MS ? late.signal : real(ms)));
      const asked = deferred<AbortSignal>();
      const rig = manyChecks('FAILURE', {
        size: 20,
        later: (call) => {
          asked.resolve(call.request.signal!);
          return hang(call.request);
        },
      });
      const answer = ask(rig);
      const signal = await asked.promise;
      late.abort();
      expect(signal.aborted).toBe(true);
      expect(await answer).toContain(HELD_BACK);
      expect(rig.gh.graphCalls).toHaveLength(2);
    });
  });

  it('says what is wrong with an issue, a missing branch and an empty repository', async () => {
    const issue = make({ graphql: () => inRepo({ issueOrPullRequest: { __typename: 'Issue' } }) });
    expect(parsed(await issue.ask('github_checks', { target: 'kite-labs/kite#9' }), 'error').sentence).toContain(
      'issue',
    );
    const none = make({ graphql: () => inRepo({ branch: null }) });
    expect(parsed(await none.ask('github_checks', { target: 'kite-labs/kite@x' }), 'error').sentence).toContain(
      'branch',
    );
    expect(parsed(await none.ask('github_checks', { target: 'kite-labs/kite' }), 'error').sentence).toContain('empty');
    expect([...issue.noted, ...none.noted]).toEqual([]);
  });
});

describe('what GitHub refuses', () => {
  const read = (rig: Rig): Promise<string> => rig.ask('github_read', { ref: 'kite-labs/kite#12' });

  it('names a missing item, a refused one and a failure, never with the words of GitHub', async () => {
    const missing = {
      data: { repository: null },
      errors: [{ type: 'NOT_FOUND', path: ['repository'], message: 'secret' }],
    };
    const refused = {
      data: { repository: null },
      errors: [{ type: 'FORBIDDEN', path: ['repository'], message: 'secret' }],
    };
    expect(await read(make({ graphql: () => json(missing) }))).toBe(errorText('not-found'));
    expect(await read(make({ graphql: () => json(refused) }))).toBe(errorText('no-access'));
    expect(await read(make({ graphql: () => json({ message: 'secret' }, 403) }))).toBe(errorText('no-access'));
    expect(await read(make({ graphql: () => json({ message: 'secret' }, 500) }))).toBe(errorText('failed'));
    expect(await read(make({ graphql: () => json('x') }))).toBe(errorText('failed'));
  });

  it('says until when a rate limit lasts, when GitHub says so', async () => {
    const reset = 1_764_400_600;
    const headers = { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': String(reset) };
    const until = localMinute(reset * 1000)
      .split('T')
      .join(' ');
    const limits: FakeGhScript[] = [
      { graphql: () => json({ message: 'slow down' }, 403, headers) },
      { graphql: () => json({ message: 'slow down' }, 429, headers) },
      { graphql: () => json({ errors: [{ type: 'RATE_LIMIT', message: 'secret' }] }, 200, headers) },
      { graphql: () => json({ errors: [{ type: 'RATE_LIMITED', message: 'secret' }] }, 200, headers) },
    ];
    for (const script of limits) {
      const error = parsed(await read(make(script)), 'error');
      expect([error.code, error.sentence.includes(`until ${until}.`)]).toEqual(['rate-limited', true]);
    }
    const second = make({ graphql: () => json({ message: 'You have exceeded a secondary rate limit' }, 403) });
    expect(await read(second)).toBe(errorText('rate-limited'));
  });

  it('checks the sign-in once after a 401 and asks again with the new token', async () => {
    let tokens = 0;
    const rig = make({
      token: () => exit(`${tokens++ === 0 ? TOKEN : TOKEN_2}\n`),
      graphql: (call) =>
        call.request.headers.authorization === `Bearer ${TOKEN}`
          ? json({ message: 'Bad credentials' }, 401)
          : inRepo({ issueOrPullRequest: pullItem() }),
    });
    expect(parsed(await read(rig), 'item').title).toBe('Fix the line tension');
    expect(rig.gh.authRuns()).toBe(2);
    expect(rig.served).toBe(1);
  });

  it('is signed out after a second 401: the keys go, and the host hears of it', async () => {
    const rig = make({ graphql: () => json({ message: 'Bad credentials' }, 401) });
    expect(await read(rig)).toBe(errorText('signed-out'));
    // The key went with the sign-in.
    expect(await read(rig)).toBe(errorText('signed-out'));
    expect(rig.gh.graphCalls).toHaveLength(2);
    expect(rig.account.serves('personal')).toBe(false);
    expect(rig.served).toBe(2);
    expect(rig.account.issueKey('personal')).toBeNull();
  });

  it('never shows the token, in a text of GitHub too', async () => {
    const rig = make({ graphql: () => inRepo({ issueOrPullRequest: pullItem({ bodyText: `it is ${TOKEN}` }) }) });
    const text = await read(rig);
    expect(text).toContain('[redacted]');
    expect(text).not.toContain(TOKEN);
    expect(rig.account.secretNeedles()).toContain(TOKEN);
  });

  it('ends the request to GitHub when the call is cancelled, and notes nothing', async () => {
    const asked = deferred<AbortSignal>();
    const rig = make({
      graphql: (call) => {
        asked.resolve(call.request.signal!);
        return hang(call.request);
      },
    });
    const stop = new AbortController();
    const answer = rig.ask('github_read', { ref: 'kite-labs/kite#12' }, stop.signal);
    const signal = await asked.promise;
    expect(signal.aborted).toBe(false);
    stop.abort();
    expect(await answer).toBe(errorText('failed'));
    await vi.waitFor(() => expect(signal.aborted).toBe(true));
    expect(rig.noted).toEqual([]);
  });

  it('reads the arguments of the wire again', async () => {
    const rig = make();
    expect(parsed(await rig.ask('github_read', { ref: 'kite' }), 'error').code).toBe('bad-request');
    expect(parsed(await rig.ask('github_delete', {}), 'error').code).toBe('bad-request');
    expect(rig.gh.requests).toEqual([]);
  });
});

describe('the switch and the sign-in', () => {
  it('is off until the user turns it on, and then asks neither gh nor GitHub', async () => {
    for (const on of [null, false]) {
      const rig = make({}, { on });
      await rig.account.start();
      await rig.account.fresh();
      expect(rig.account.serves('personal')).toBe(false);
      expect(rig.account.issueKey('personal')).toBeNull();
      expect(rig.account.endpoint).toBe('');
      expect([rig.gh.calls.length, rig.gh.requests.length, existsSync(join(rig.dir, 's'))]).toEqual([0, 0, false]);
    }
  });

  it('serves Personal alone, once gh is signed in', async () => {
    const rig = make();
    await rig.account.fresh();
    expect((['personal', 'chat', 'work'] as const).map((mode) => rig.account.serves(mode))).toEqual([
      true,
      false,
      false,
    ]);
    expect(rig.account.issueKey('chat')).toBeNull();
    expect(rig.account.endpoint).not.toBe('');
    expect(rig.served).toBe(1);
    const out = make({ auth: () => signedOut() });
    await out.account.fresh();
    expect([out.account.serves('personal'), out.account.issueKey('personal'), out.served]).toEqual([false, null, 0]);
  });

  it('goes on and off at once, keeps the setting in a file of the user alone, and revokes the keys', async () => {
    const rig = make({ graphql: () => json({ data: { found: found([]) } }) }, { on: null });
    expect(await rig.account.auth()).toMatchObject({ kind: 'signed-in', useInPersonal: false });
    expect(await rig.account.setSwitches({ useInPersonal: true })).toMatchObject({
      login: 'octocat',
      useInPersonal: true,
    });
    expect([rig.served, rig.account.serves('personal')]).toEqual([1, true]);
    expect(JSON.parse(readFileSync(rig.settings, 'utf8'))).toEqual({ version: 1, useInPersonal: true });
    if (process.platform !== 'win32') expect(statSync(rig.settings).mode & 0o777).toBe(0o600);
    expect(parsed(await rig.ask('github_search', { query: 'x' }), 'list').rows).toEqual([]);
    expect(await rig.account.setSwitches({ useInPersonal: false })).toMatchObject({ useInPersonal: false });
    expect([rig.served, rig.account.serves('personal')]).toEqual([2, false]);
    expect(await rig.ask('github_search', { query: 'x' })).toBe(errorText('off'));
  });

  it('reads a file it does not know as off', () => {
    for (const text of [
      '',
      '{',
      '[]',
      '{"useInPersonal":true}',
      '{"version":2,"useInPersonal":true}',
      '{"version":1}',
    ]) {
      expect(parseGithubSettings(text)).toEqual({ version: 1, useInPersonal: false });
    }
    expect(parseGithubSettings('{"version":1,"useInPersonal":true,"x":1}')).toEqual({
      version: 1,
      useInPersonal: true,
    });
  });

  it('waits 3 seconds for a slow check, which goes on and tells the host', async () => {
    const slow = deferred<ReturnType<typeof signedIn>>();
    const rig = make({ auth: () => slow.promise });
    await rig.account.start();
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    let done = false;
    const fresh = rig.account.fresh().then(() => {
      done = true;
    });
    await vi.advanceTimersByTimeAsync(FRESH_WAIT_MS - 1);
    expect(done).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    await fresh;
    expect([rig.account.serves('personal'), rig.served]).toEqual([false, 0]);
    vi.useRealTimers();
    slow.resolve(signedIn());
    await vi.waitFor(() => expect(rig.account.serves('personal')).toBe(true));
    expect(rig.served).toBe(1);
  });

  it('hears of a sign-out from any check, and keeps the sign-in through a check that could not ask', async () => {
    let auth = signedIn();
    const rig = make({ auth: () => auth });
    await rig.account.fresh();
    auth = { ended: 'timeout', code: null, stdout: '', stderr: '' };
    expect(await rig.account.recheck()).toMatchObject({ kind: 'error' });
    expect([rig.account.serves('personal'), rig.served]).toEqual([true, 1]);
    expect(await rig.ask('github_inbox')).toBe(errorText('failed'));
    auth = signedOut();
    await rig.github.recheck();
    expect([rig.account.serves('personal'), rig.served]).toEqual([false, 2]);
  });

  it('tells the host when another account signs in', async () => {
    let login = 'octocat';
    const rig = make({ auth: () => signedIn(login) });
    await rig.account.fresh();
    login = 'mira-t';
    rig.gh.touchHosts();
    await rig.account.fresh();
    expect([rig.account.serves('personal'), rig.served]).toEqual([true, 2]);
  });
});
