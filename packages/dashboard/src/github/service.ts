/**
 * GitHub on the transport thread: the sign-in check through the GitHub CLI, and the link lookups over HTTPS with the
 * token `gh auth token` hands over. `gh` runs through `runBin` (no shell, stdin closed, its own process group, a
 * deadline) with argument arrays only. The token lives in this object's private state and in the `Authorization`
 * header of requests to api.github.com, nowhere else. Nothing is kept of the answers: the page's store is the cache.
 */

import { stat } from 'node:fs/promises';
import { homedir } from 'node:os';

import { findOnPath, type FindOnPathOptions } from '../chat/skills/cli-check.js';
import { runBin, type GitRun } from '../chat/work-git.js';
import { apiCall, API_HOST, type GhFetch, GRAPHQL_URL, resetAtOf } from './api.js';
import { ghEnv, hostsFile } from './env.js';
import { buildQuery, type GraphLookup, readBatch } from './graphql.js';
import { parseAuthStatus, parseVersion, readAdvisory, readToken } from './parse.js';
import { parseRefKey, refLookupKey, type GhRefParts } from './ref.js';
import type { GhAuthState, GhRefResult, GhRefsResponse } from './types.js';

export const VERSION_ARGS: readonly string[] = ['--version'];
export const AUTH_ARGS: readonly string[] = [
  'auth',
  'status',
  '--hostname',
  'github.com',
  '--active',
  '--json',
  'hosts',
];
export const TOKEN_ARGS: readonly string[] = ['auth', 'token', '--hostname', 'github.com'];

/** A definite sign-in answer is kept this long; an `error` only {@link AUTH_ERROR_MS}. */
export const AUTH_FRESH_MS = 30 * 60_000;
export const AUTH_ERROR_MS = 60_000;

export interface GithubDeps {
  platform: NodeJS.Platform;
  /** The app's own environment; `gh`'s is built from a few of its variables (`ghEnv`). */
  base: NodeJS.ProcessEnv;
  home: string;
  /** The login shell's `PATH`, which the first run waits for. */
  loginPath: Promise<string | null> | undefined;
  find: (name: string, path: string | undefined, options: FindOnPathOptions) => Promise<string | null>;
  run: (
    bin: string,
    args: readonly string[],
    env: Readonly<Record<string, string>>,
    options: { timeoutMs: number },
  ) => Promise<GitRun>;
  fetch: GhFetch;
  /** The mtime in ms of gh's `hosts.yml`; null when it cannot be read. */
  hostsMtime: (path: string) => Promise<number | null>;
  now: () => number;
  versionMs: number;
  authMs: number;
  tokenMs: number;
  /** One request with its redirects: connect, headers and body. */
  fetchMs: number;
}

async function readMtime(path: string): Promise<number | null> {
  try {
    return (await stat(path)).mtimeMs;
  } catch {
    return null;
  }
}

/** The answer of one sign-in check. `token` is set exactly while `state` is 'signed-in'. */
interface Session {
  state: GhAuthState;
  token: string | null;
  at: number;
  /** null when the check could not build gh's env. */
  hostsPath: string | null;
  hostsMtime: number | null;
}

interface Flight {
  seq: number;
  promise: Promise<Session>;
}

const UNAUTHORIZED = Symbol('unauthorized');
type Asked = Map<string, GhRefResult> | typeof UNAUTHORIZED;

const FAILED: GhRefResult = { status: 'failed' };
const MISSING: GhRefResult = { status: 'missing' };
const UNASKED: GhRefResult = { status: 'unasked' };

function sessionTtl(session: Session): number {
  return session.state.kind === 'error' ? AUTH_ERROR_MS : AUTH_FRESH_MS;
}

export class GithubService {
  readonly #deps: GithubDeps;
  #current: Session | null = null;
  /** The number of the newest check started. */
  #seq = 0;
  #flight: Flight | null = null;

  constructor(deps: Partial<GithubDeps> = {}) {
    const platform = deps.platform ?? process.platform;
    this.#deps = {
      platform,
      base: process.env,
      home: homedir(),
      loginPath: undefined,
      find: findOnPath,
      run: (bin, args, env, options) => runBin(bin, args, env, options, platform),
      fetch: (url, init) => fetch(url, init),
      hostsMtime: readMtime,
      now: Date.now,
      versionMs: 3_000,
      authMs: 10_000,
      tokenMs: 5_000,
      fetchMs: 10_000,
      ...deps,
    };
  }

  /**
   * The kept sign-in state, or a new check when it has expired or gh's `hosts.yml` changed (a caller joins a running
   * one).
   */
  async auth(): Promise<GhAuthState> {
    return (await this.#session()).state;
  }

  /** The token of the kept sign-in, when there is one; never a new check. */
  heldToken(): string | null {
    return this.#current?.token ?? null;
  }

  /** A state from a check that started after this call: one already running is waited for and its answer dropped. */
  async recheck(): Promise<GhAuthState> {
    const after = this.#seq;
    for (;;) {
      const flight = this.#startCheck();
      const session = await flight.promise;
      if (flight.seq > after) return session.state;
    }
  }

  /**
   * What GitHub says about each distinct key that passes the scanner, keyed by the strings sent: one GraphQL request
   * for the pull requests, issues, commits and releases, one REST request per advisory. Not signed in: every entry is
   * 'unasked' and nothing is sent. A 401 drops the token, checks the sign-in once and asks once more; a second 401 reads as a
   * refused token.
   */
  async refs(keys: readonly string[]): Promise<GhRefsResponse> {
    const wanted = new Map<string, GhRefParts>();
    for (const key of keys) {
      if (wanted.has(key)) continue;
      const parts = parseRefKey(key);
      if (parts !== null) wanted.set(key, parts);
    }
    let session = await this.#session();
    let asked = await this.#ask(wanted, session);
    if (asked === UNAUTHORIZED) {
      if (this.#current === session) this.#current = null;
      session = await this.#session();
      asked = await this.#ask(wanted, session);
      if (asked === UNAUTHORIZED) {
        if (this.#current === session) this.#current = this.#refusedToken(session);
        return this.#unasked(wanted, 'signed-out', null);
      }
    }
    if (asked === null) return this.#unasked(wanted, session.state.kind, session.state.login);
    const refs = new Map<string, GhRefResult>();
    for (const [key, parts] of wanted) refs.set(key, asked.get(refLookupKey(parts)) ?? FAILED);
    return { auth: session.state.kind, login: session.state.login, refs: Object.fromEntries(refs) };
  }

  #unasked(wanted: ReadonlyMap<string, GhRefParts>, auth: GhAuthState['kind'], login: string | null): GhRefsResponse {
    const refs = new Map<string, GhRefResult>();
    for (const key of wanted.keys()) refs.set(key, UNASKED);
    return { auth, login: auth === 'signed-in' ? login : null, refs: Object.fromEntries(refs) };
  }

  #refusedToken(session: Session): Session {
    const now = this.#deps.now();
    return {
      ...session,
      state: { ...session.state, kind: 'signed-out', reason: 'bad-token', checkedAt: now },
      token: null,
      at: now,
    };
  }

  async #session(): Promise<Session> {
    for (;;) {
      const cached = this.#current;
      if (cached === null || this.#deps.now() - cached.at >= sessionTtl(cached)) return this.#startCheck().promise;
      if (cached.hostsPath === null) return cached;
      const mtime = await this.#deps.hostsMtime(cached.hostsPath);
      if (this.#current !== cached) continue;
      if (mtime === cached.hostsMtime) return cached;
      // A login, logout or switch: the token may no longer be the account's.
      this.#current = null;
      return this.#startCheck().promise;
    }
  }

  #startCheck(): Flight {
    if (this.#flight !== null) return this.#flight;
    this.#seq += 1;
    const seq = this.#seq;
    const flight: Flight = { seq, promise: this.#check(seq) };
    this.#flight = flight;
    return flight;
  }

  async #check(seq: number): Promise<Session> {
    let session: Session;
    try {
      session = await this.#readSession();
    } catch {
      session = {
        state: { kind: 'error', reason: 'failed', login: null, path: null, version: null, checkedAt: this.#deps.now() },
        token: null,
        at: this.#deps.now(),
        hostsPath: null,
        hostsMtime: null,
      };
    }
    if (this.#flight?.seq === seq) this.#flight = null;
    this.#current = session;
    return session;
  }

  async #readSession(): Promise<Session> {
    const env = await this.#env();
    const hostsPath = hostsFile(env, this.#deps.platform);
    // Read before gh runs, so a change during the check is seen by the next call.
    const hostsMtime = await this.#deps.hostsMtime(hostsPath);
    let state = await this.#readAuth(env);
    let token: string | null = null;
    if (state.kind === 'signed-in' && state.path !== null) {
      const run = await this.#deps.run(state.path, TOKEN_ARGS, env, { timeoutMs: this.#deps.tokenMs });
      if (run.ended === 'timeout') state = { ...state, kind: 'error', reason: 'timeout' };
      else if (run.ended === 'error') state = { ...state, kind: 'error', reason: 'failed' };
      else {
        token = run.code === 0 ? readToken(run.stdout) : null;
        // No anonymous calls: a token gh cannot hand over (a locked keychain) is a sign-in that does not work.
        if (token === null) state = { ...state, kind: 'signed-out', reason: 'bad-token' };
      }
    }
    return { state, token, at: this.#deps.now(), hostsPath, hostsMtime };
  }

  async #readAuth(env: Record<string, string>): Promise<GhAuthState> {
    let path: string | null = null;
    try {
      path = await this.#deps.find('gh', env.PATH, { platform: this.#deps.platform });
      if (path === null) {
        return {
          kind: 'not-installed',
          reason: null,
          login: null,
          path: null,
          version: null,
          checkedAt: this.#deps.now(),
        };
      }
      const [version, status] = await Promise.all([
        this.#deps.run(path, VERSION_ARGS, env, { timeoutMs: this.#deps.versionMs }),
        this.#deps.run(path, AUTH_ARGS, env, { timeoutMs: this.#deps.authMs }),
      ]);
      if (version.ended !== 'exit' || version.code !== 0) {
        return { kind: 'error', reason: 'failed', login: null, path, version: null, checkedAt: this.#deps.now() };
      }
      return parseAuthStatus(status, path, parseVersion(version.stdout), this.#deps.now());
    } catch {
      return { kind: 'error', reason: 'failed', login: null, path, version: null, checkedAt: this.#deps.now() };
    }
  }

  async #env(): Promise<Record<string, string>> {
    const loginPath = (await this.#deps.loginPath) ?? null;
    return ghEnv(this.#deps.base, this.#deps.home, loginPath, this.#deps.platform);
  }

  /** The result of each lookup key, {@link UNAUTHORIZED} on any 401, or null when the session has no token. */
  async #ask(wanted: ReadonlyMap<string, GhRefParts>, session: Session): Promise<Asked | null> {
    const token = session.state.kind === 'signed-in' ? session.token : null;
    if (token === null) return null;
    const lookups = new Map<string, GhRefParts>();
    for (const parts of wanted.values()) {
      const key = refLookupKey(parts);
      if (!lookups.has(key)) lookups.set(key, parts);
    }
    const graphKeys: string[] = [];
    const graph: GraphLookup[] = [];
    const advisories: Array<[string, Extract<GhRefParts, { kind: 'advisory' }>]> = [];
    for (const [key, parts] of lookups) {
      if (parts.kind === 'advisory') advisories.push([key, parts]);
      else {
        graphKeys.push(key);
        graph.push(parts);
      }
    }
    const [batch, singles] = await Promise.all([
      graph.length === 0 ? Promise.resolve<GhRefResult[]>([]) : this.#graphql(graph, token),
      Promise.all(advisories.map(([, parts]) => this.#advisory(parts, token))),
    ]);
    if (batch === UNAUTHORIZED) return UNAUTHORIZED;
    const results = new Map<string, GhRefResult>();
    graphKeys.forEach((key, index) => results.set(key, batch[index] ?? FAILED));
    for (const [index, [key]] of advisories.entries()) {
      const result = singles[index];
      if (result === UNAUTHORIZED) return UNAUTHORIZED;
      results.set(key, result ?? FAILED);
    }
    return results;
  }

  async #graphql(lookups: readonly GraphLookup[], token: string): Promise<GhRefResult[] | typeof UNAUTHORIZED> {
    const reply = await apiCall(this.#deps.fetch, new URL(GRAPHQL_URL), {
      method: 'POST',
      body: JSON.stringify(buildQuery(lookups)),
      token,
      timeoutMs: this.#deps.fetchMs,
    });
    if (!reply.ok) return lookups.map(() => FAILED);
    if (reply.status === 401) return UNAUTHORIZED;
    const resetAt = resetAtOf(reply.headers, this.#deps.now());
    if (reply.status === 403 || reply.status === 429) return lookups.map(() => ({ status: 'refused', resetAt }));
    if (reply.status !== 200) return lookups.map(() => FAILED);
    return readBatch(reply.body, lookups, resetAt);
  }

  /** The repository endpoint, never the global `advisories/{id}`: that one holds only published, reviewed ones. */
  async #advisory(
    parts: Extract<GhRefParts, { kind: 'advisory' }>,
    token: string,
  ): Promise<GhRefResult | typeof UNAUTHORIZED> {
    const url = new URL(`https://${API_HOST}/repos/${parts.owner}/${parts.repo}/security-advisories/${parts.ghsa}`);
    const reply = await apiCall(this.#deps.fetch, url, { method: 'GET', token, timeoutMs: this.#deps.fetchMs });
    if (!reply.ok) return FAILED;
    switch (reply.status) {
      case 200: {
        const info = readAdvisory(reply.body);
        return info === null ? FAILED : { status: 'rich', info };
      }
      case 401:
        return UNAUTHORIZED;
      case 404:
      case 410:
      case 422:
        return MISSING;
      case 403:
      case 429:
        return { status: 'refused', resetAt: resetAtOf(reply.headers, this.#deps.now()) };
      default:
        return FAILED;
    }
  }
}
