/**
 * A scripted `gh` and a scripted GitHub API for the GitHub service and routes: every `gh` run is logged with its argv,
 * env and deadline, every request with its URL, method, headers and body, and each answer may be held until the test
 * releases it. No real `gh` runs, no request leaves the process, the real token and `hosts.yml` are never read, and
 * the clock is the test's.
 */

import type { GitRun } from '../../src/chat/work-git.js';
import { GRAPHQL_URL } from '../../src/github/api.js';
import type { GithubDeps } from '../../src/github/service.js';
import type { GhThreadDetail } from '../../src/github/types.js';

export const GH = '/opt/homebrew/bin/gh';
export const LOGIN_PATH = '/opt/homebrew/bin:/Users/u/.local/bin';
export const VERSION_OUT = 'gh version 2.105.0 (2026-11-17)\nhttps://github.com/cli/cli/releases/tag/v2.105.0\n';
/** Shaped like a gh token so the reader takes it, and easy to find wherever it should not be. */
export const TOKEN = 'gho_LeakCanaryAAAAAAAAAAAAAAAAAAAAAAAAAAAA';
export const TOKEN_2 = 'gho_LeakCanaryBBBBBBBBBBBBBBBBBBBBBBBBBBBB';

export type Answer = GitRun | Promise<GitRun>;
export type Reply = Response | Promise<Response>;

export interface GhCall {
  bin: string;
  args: readonly string[];
  env: Readonly<Record<string, string>>;
  timeoutMs: number;
}

export interface ApiRequestLog {
  url: string;
  method: string;
  /** Lower-case names. */
  headers: Record<string, string>;
  body: string | null;
  redirect: RequestRedirect | undefined;
  signal: AbortSignal | null;
}

/** One alias of a GraphQL request, read back from its variables. */
export interface GraphAlias {
  alias: string;
  kind: 'number' | 'commit' | 'release';
  owner: unknown;
  repo: unknown;
  /** The number, the commit expression or the tag. */
  id: unknown;
}

export interface GraphCall {
  query: string;
  variables: Record<string, unknown>;
  aliases: GraphAlias[];
  request: ApiRequestLog;
}

export function exit(stdout: string, stderr = '', code = 0): GitRun {
  return { ended: 'exit', code, stdout, stderr };
}

export function signedIn(login = 'octocat'): GitRun {
  return exit(
    `${JSON.stringify({ hosts: { 'github.com': [{ state: 'success', active: true, host: 'github.com', login, tokenSource: 'keyring' }] } })}\n`,
  );
}

export function signedOut(): GitRun {
  return exit('{"hosts":{}}\n', 'You are not logged into any GitHub hosts. To log in, run: gh auth login\n');
}

export function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', ...headers } });
}

/** A pull request node as GraphQL answers it, open, with nothing but its title. */
export function pullNode(fields: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    __typename: 'PullRequest',
    title: 'Fix the scheduler deadlock',
    state: 'OPEN',
    isDraft: false,
    merged: false,
    mergedAt: null,
    closedAt: null,
    createdAt: null,
    author: null,
    labels: { nodes: [] },
    body: '',
    additions: null,
    deletions: null,
    ...fields,
  };
}

export function issueNode(fields: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    __typename: 'Issue',
    title: 'Fix the scheduler deadlock',
    state: 'OPEN',
    stateReason: null,
    closedAt: null,
    createdAt: null,
    author: null,
    labels: { nodes: [] },
    body: '',
    ...fields,
  };
}

export function commitNode(fields: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    __typename: 'Commit',
    message: 'Add a thing',
    committedDate: null,
    additions: null,
    deletions: null,
    author: null,
    ...fields,
  };
}

export function releaseNode(fields: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    __typename: 'Release',
    name: 'Version 1.2.3',
    tagName: 'v1.2.3',
    isDraft: false,
    isPrerelease: false,
    isLatest: false,
    createdAt: null,
    publishedAt: null,
    author: null,
    description: null,
    ...fields,
  };
}

const NODES = {
  number: { field: 'issueOrPullRequest', node: pullNode },
  commit: { field: 'object', node: commitNode },
  release: { field: 'release', node: releaseNode },
} as const;

/** Marks an alias whose repository GitHub answers null. */
export const NO_REPO = Symbol('no repository');

/**
 * A 200 GraphQL answer: `nodeOf` gives each alias its node (undefined: the default one), or {@link NO_REPO}.
 */
export function graphAnswer(
  call: GraphCall,
  nodeOf: (alias: GraphAlias) => unknown = () => undefined,
  errors?: unknown[],
  headers: Record<string, string> = {},
): Response {
  const data: Record<string, unknown> = {};
  for (const alias of call.aliases) {
    const given = nodeOf(alias);
    const { field, node: made } = NODES[alias.kind];
    const node = given === undefined ? made() : given;
    if (node === NO_REPO) data[alias.alias] = null;
    else data[alias.alias] = { [field]: node };
  }
  return json(errors === undefined ? { data } : { data, errors }, 200, headers);
}

/** The pull request, issue and commit details of an answer that names none of them. */
export const NO_THREAD: GhThreadDetail = { author: null, openedAt: null, endedAt: null, labels: [], excerpt: null };
export const NO_PULL = { ...NO_THREAD, additions: null, deletions: null };
export const NO_COMMIT = { author: null, committedAt: null, additions: null, deletions: null, excerpt: null } as const;
export const NO_RELEASE = { author: null, openedAt: null, publishedAt: null, excerpt: null } as const;
export const NO_ADVISORY = { author: null, openedAt: null, publishedAt: null, cve: null, excerpt: null } as const;

export interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
}

export function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

/** A request that never answers, and fails when its signal aborts. */
export function hang(request: ApiRequestLog): Promise<Response> {
  return new Promise((_, fail) => {
    const signal = request.signal;
    if (signal === null) return;
    signal.addEventListener('abort', () => fail(signal.reason), { once: true });
  });
}

export interface FakeGhScript {
  version?: () => Answer;
  auth?: () => Answer;
  token?: () => Answer;
  graphql?: (call: GraphCall) => Reply;
  /** Any other request. Default: 404. */
  rest?: (url: URL, request: ApiRequestLog) => Reply;
}

export interface FakeGh {
  deps: Partial<GithubDeps>;
  calls: GhCall[];
  requests: ApiRequestLog[];
  graphCalls: GraphCall[];
  advance: (ms: number) => void;
  /** What `gh auth login`, `logout` or `switch` does to `hosts.yml`. */
  touchHosts: () => void;
  authRuns: () => number;
  tokenRuns: () => number;
  restRuns: () => number;
}

function aliasesOf(variables: Record<string, unknown>): GraphAlias[] {
  const out: GraphAlias[] = [];
  for (let i = 0; Object.hasOwn(variables, `o${String(i)}`); i += 1) {
    const n = String(i);
    const kind = Object.hasOwn(variables, `k${n}`)
      ? 'number'
      : Object.hasOwn(variables, `t${n}`)
        ? 'release'
        : 'commit';
    out.push({
      alias: `r${n}`,
      kind,
      owner: variables[`o${n}`],
      repo: variables[`n${n}`],
      id: variables[`${{ number: 'k', commit: 's', release: 't' }[kind]}${n}`],
    });
  }
  return out;
}

function logOf(url: string, init: RequestInit): ApiRequestLog {
  const headers: Record<string, string> = {};
  new Headers(init.headers).forEach((value, name) => {
    headers[name] = value;
  });
  return {
    url,
    method: init.method ?? 'GET',
    headers,
    body: typeof init.body === 'string' ? init.body : null,
    redirect: init.redirect,
    signal: init.signal ?? null,
  };
}

export function fakeGh(script: FakeGhScript, extra: Partial<GithubDeps> = {}): FakeGh {
  let now = 1_764_400_000_000;
  let hosts = 1_000;
  const calls: GhCall[] = [];
  const requests: ApiRequestLog[] = [];
  const graphCalls: GraphCall[] = [];
  const answer = (args: readonly string[]): Answer => {
    if (args[0] === '--version') return script.version?.() ?? exit(VERSION_OUT);
    if (args[0] === 'auth' && args[1] === 'token') return script.token?.() ?? exit(`${TOKEN}\n`);
    if (args[0] === 'auth') return script.auth?.() ?? signedIn();
    return exit('', `unknown command ${args[0] ?? ''}`, 1);
  };
  const deps: Partial<GithubDeps> = {
    platform: 'darwin',
    base: { HOME: '/Users/u', PATH: '/usr/bin:/bin', GH_TOKEN: 'ghp_secret', EXA_API_KEY: 'exa-secret' },
    home: '/Users/u',
    loginPath: Promise.resolve(LOGIN_PATH),
    find: async () => GH,
    run: async (bin, args, env, options) => {
      calls.push({ bin, args, env, timeoutMs: options.timeoutMs });
      return answer(args);
    },
    fetch: async (url, init) => {
      const request = logOf(url, init);
      requests.push(request);
      if (url === GRAPHQL_URL && request.method === 'POST' && request.body !== null) {
        const parsed = JSON.parse(request.body) as { query: string; variables: Record<string, unknown> };
        const call: GraphCall = { ...parsed, aliases: aliasesOf(parsed.variables), request };
        graphCalls.push(call);
        return script.graphql?.(call) ?? graphAnswer(call);
      }
      return script.rest?.(new URL(url), request) ?? json({ message: 'Not Found', status: '404' }, 404);
    },
    hostsMtime: async () => hosts,
    now: () => now,
    ...extra,
  };
  return {
    deps,
    calls,
    requests,
    graphCalls,
    advance: (ms) => {
      now += ms;
    },
    touchHosts: () => {
      hosts += 1;
    },
    authRuns: () => calls.filter((call) => call.args[0] === 'auth' && call.args[1] === 'status').length,
    tokenRuns: () => calls.filter((call) => call.args[0] === 'auth' && call.args[1] === 'token').length,
    restRuns: () => requests.filter((request) => request.url !== GRAPHQL_URL).length,
  };
}
