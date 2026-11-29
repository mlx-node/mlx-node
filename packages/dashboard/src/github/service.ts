/**
 * The GitHub CLI on the transport thread: the sign-in check and the link lookups. `gh` runs through `runBin` (no
 * shell, stdin closed, its own process group, a deadline) with argument arrays only, and only parts that passed
 * `parseRefKey` reach them. Answers stay in memory; nothing is written to disk.
 */

import { homedir } from 'node:os';

import { findOnPath, type FindOnPathOptions } from '../chat/skills/cli-check.js';
import { runBin, type GitRun } from '../chat/work-git.js';
import { ghEnv } from './env.js';
import { apiErrorStatus, parseAdvisory, parseAuthStatus, parseCommit, parseIssue, parseVersion } from './parse.js';
import { parseRefKey, refCacheKey, type GhRefParts } from './ref.js';
import type { GhAuthState, GhRefInfo, GhRefsResponse } from './types.js';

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
/** Always a GET with no field, so a lookup can never turn into a write. */
export const API_HEAD: readonly string[] = [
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
export const ISSUE_JQ =
  '{title: .title, state: .state, reason: .state_reason, draft: .draft, ' +
  'pull: (.pull_request != null), merged: (.pull_request.merged_at != null)}';
export const COMMIT_JQ = '{sha: .sha, message: (.commit.message | split("\\n") | .[0])}';
export const ADVISORY_JQ = '{summary: .summary, severity: .severity, state: .state}';

/** A definite sign-in answer is kept this long; an `error` only {@link AUTH_ERROR_MS}. */
export const AUTH_FRESH_MS = 30 * 60_000;
export const AUTH_ERROR_MS = 60_000;
/** Lookup processes at once, and lookups waiting for one; the auth check's two processes are apart. */
export const LOOKUP_PROCS = 4;
export const LOOKUP_QUEUE = 64;
export const REF_CACHE_MAX = 1_000;
export const REF_TTL = {
  /** An open or draft pull request, an open issue, an advisory in triage or draft. */
  live: 5 * 60_000,
  /** A merged or closed pull request, a closed issue, a published, closed or withdrawn advisory. */
  settled: 60 * 60_000,
  commit: 24 * 60 * 60_000,
  /** HTTP 404, 410, 422. */
  missing: 10 * 60_000,
  /** HTTP 403, 429. */
  refused: 5 * 60_000,
  /** Any other failure, a timeout, output that does not read. */
  failed: 60_000,
} as const;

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
  now: () => number;
  versionMs: number;
  authMs: number;
  lookupMs: number;
  /** How long one key of a `refs` call waits; the lookup goes on after it and fills the cache. */
  refWaitMs: number;
}

/** The argument array of one lookup. Pull requests and issues share the issues endpoint, which answers both. */
export function lookupArgs(parts: GhRefParts): string[] {
  const repo = `repos/${parts.owner}/${parts.repo}`;
  switch (parts.kind) {
    case 'number':
      return [...API_HEAD, `${repo}/issues/${parts.number}`, '--jq', ISSUE_JQ];
    case 'commit':
      return [...API_HEAD, `${repo}/commits/${parts.sha}`, '--jq', COMMIT_JQ];
    case 'advisory':
      // The repository endpoint, never the global `advisories/{id}`: that one holds only published, reviewed ones.
      return [...API_HEAD, `${repo}/security-advisories/${parts.ghsa}`, '--jq', ADVISORY_JQ];
  }
}

function authTtl(state: GhAuthState): number {
  return state.kind === 'error' ? AUTH_ERROR_MS : AUTH_FRESH_MS;
}

function infoTtl(info: GhRefInfo): number {
  switch (info.kind) {
    case 'pull':
      return info.status === 'open' || info.status === 'draft' ? REF_TTL.live : REF_TTL.settled;
    case 'issue':
      return info.status === 'open' ? REF_TTL.live : REF_TTL.settled;
    case 'commit':
      return REF_TTL.commit;
    case 'advisory':
      return info.status === 'triage' || info.status === 'draft' ? REF_TTL.live : REF_TTL.settled;
  }
}

interface Outcome {
  info: GhRefInfo | null;
  /** null: not cached. */
  ttl: number | null;
  /** The sign-in is gone (401, exit code 4) or `gh` is: the next call checks again. */
  dropAuth: boolean;
}

function outcomeOf(parts: GhRefParts, run: GitRun): Outcome {
  const plain = (ttl: number | null, dropAuth = false): Outcome => ({ info: null, ttl, dropAuth });
  if (run.ended === 'error') return plain(null, true);
  if (run.ended === 'timeout') return plain(REF_TTL.failed);
  if (run.code === 0) {
    const info =
      parts.kind === 'number'
        ? parseIssue(run.stdout)
        : parts.kind === 'commit'
          ? parseCommit(run.stdout)
          : parseAdvisory(run.stdout);
    return info === null ? plain(REF_TTL.failed) : { info, ttl: infoTtl(info), dropAuth: false };
  }
  if (run.code === 4) return plain(null, true);
  const status = apiErrorStatus(run.stdout);
  if (status === 401) return plain(null, true);
  if (status === 404 || status === 410 || status === 422) return plain(REF_TTL.missing);
  if (status === 403 || status === 429) return plain(REF_TTL.refused);
  return plain(REF_TTL.failed);
}

interface AuthFlight {
  seq: number;
  promise: Promise<GhAuthState>;
}

export class GithubService {
  private readonly deps: GithubDeps;
  private authCache: { state: GhAuthState; at: number } | null = null;
  /** The number of the newest check started. */
  private seq = 0;
  private flight: AuthFlight | null = null;
  /** Apart from `authCache`, which a 401 lookup empties: lookups run only while signed in, so this login owns the cache. */
  private refsLogin: string | null = null;
  private readonly refCache = new Map<string, { info: GhRefInfo | null; expires: number }>();
  private readonly flying = new Map<string, Promise<GhRefInfo | null>>();
  /** Raised by every clear; a lookup from an older one answers its caller but writes nothing. */
  private generation = 0;
  private active = 0;
  private readonly waiting: Array<() => void> = [];

  constructor(deps: Partial<GithubDeps> = {}) {
    const platform = deps.platform ?? process.platform;
    this.deps = {
      platform,
      base: process.env,
      home: homedir(),
      loginPath: undefined,
      find: findOnPath,
      run: (bin, args, env, options) => runBin(bin, args, env, options, platform),
      now: Date.now,
      versionMs: 3_000,
      authMs: 10_000,
      lookupMs: 6_000,
      refWaitMs: 12_000,
      ...deps,
    };
  }

  /** The cached sign-in state, or a new check when it has expired (a caller during a check joins it). */
  auth(): Promise<GhAuthState> {
    const cached = this.authCache;
    if (cached !== null && this.deps.now() - cached.at < authTtl(cached.state)) return Promise.resolve(cached.state);
    return this.startCheck().promise;
  }

  /**
   * A state from a check that started after this call: one already running is waited for and its answer dropped.
   * Clears the ref cache, so no answer made under the old sign-in is served again.
   */
  async recheck(): Promise<GhAuthState> {
    const after = this.seq;
    for (;;) {
      const flight = this.startCheck();
      const state = await flight.promise;
      if (flight.seq > after) {
        this.clearRefs();
        return state;
      }
    }
  }

  /**
   * What GitHub says about each distinct key that passes the scanner, keyed by the strings sent. Not signed in: every
   * entry is null and no lookup runs.
   */
  async refs(keys: readonly string[]): Promise<GhRefsResponse> {
    const wanted = new Map<string, GhRefParts>();
    for (const key of keys) {
      if (wanted.has(key)) continue;
      const parts = parseRefKey(key);
      if (parts !== null) wanted.set(key, parts);
    }
    const auth = await this.auth();
    const refs = new Map<string, GhRefInfo | null>();
    for (const key of wanted.keys()) refs.set(key, null);
    const bin = auth.path;
    if (auth.kind === 'signed-in' && bin !== null) {
      await Promise.all(
        [...wanted].map(async ([key, parts]) => {
          refs.set(key, await this.lookup(parts, bin));
        }),
      );
    }
    return { auth: auth.kind, refs: Object.fromEntries(refs) };
  }

  private startCheck(): AuthFlight {
    if (this.flight !== null) return this.flight;
    this.seq += 1;
    const seq = this.seq;
    const flight: AuthFlight = { seq, promise: this.check(seq) };
    this.flight = flight;
    return flight;
  }

  private async check(seq: number): Promise<GhAuthState> {
    const state = await this.readAuth();
    if (this.flight?.seq === seq) this.flight = null;
    // An 'error' (a timeout, a network failure) says nothing about the sign-in, so it keeps the cache.
    if (state.kind === 'signed-in' ? state.login !== this.refsLogin : state.kind !== 'error') {
      this.clearRefs();
      this.refsLogin = state.kind === 'signed-in' ? state.login : null;
    }
    this.authCache = { state, at: this.deps.now() };
    return state;
  }

  private async readAuth(): Promise<GhAuthState> {
    let path: string | null = null;
    try {
      const env = await this.env();
      path = await this.deps.find('gh', env.PATH, { platform: this.deps.platform });
      if (path === null) {
        return {
          kind: 'not-installed',
          reason: null,
          login: null,
          path: null,
          version: null,
          checkedAt: this.deps.now(),
        };
      }
      const [version, status] = await Promise.all([
        this.deps.run(path, VERSION_ARGS, env, { timeoutMs: this.deps.versionMs }),
        this.deps.run(path, AUTH_ARGS, env, { timeoutMs: this.deps.authMs }),
      ]);
      if (version.ended !== 'exit' || version.code !== 0) {
        return { kind: 'error', reason: 'failed', login: null, path, version: null, checkedAt: this.deps.now() };
      }
      return parseAuthStatus(status, path, parseVersion(version.stdout), this.deps.now());
    } catch {
      return { kind: 'error', reason: 'failed', login: null, path, version: null, checkedAt: this.deps.now() };
    }
  }

  private async env(): Promise<Record<string, string>> {
    const loginPath = (await this.deps.loginPath) ?? null;
    return ghEnv(this.deps.base, this.deps.home, loginPath, this.deps.platform);
  }

  private clearRefs(): void {
    this.generation += 1;
    this.refCache.clear();
    this.flying.clear();
  }

  private lookup(parts: GhRefParts, bin: string): Promise<GhRefInfo | null> {
    const key = refCacheKey(parts);
    const hit = this.refCache.get(key);
    if (hit !== undefined && this.deps.now() < hit.expires) return Promise.resolve(hit.info);
    let flying = this.flying.get(key);
    if (flying === undefined) {
      const slot = this.acquire();
      if (slot === null) return Promise.resolve(null);
      flying = this.runLookup(key, parts, bin, slot);
      this.flying.set(key, flying);
    }
    return this.within(flying);
  }

  private async runLookup(key: string, parts: GhRefParts, bin: string, slot: Promise<void>): Promise<GhRefInfo | null> {
    const generation = this.generation;
    await slot;
    let outcome: Outcome;
    try {
      const env = await this.env();
      const run = await this.deps.run(bin, lookupArgs(parts), env, { timeoutMs: this.deps.lookupMs });
      outcome = outcomeOf(parts, run);
    } catch {
      outcome = { info: null, ttl: REF_TTL.failed, dropAuth: false };
    } finally {
      this.release();
    }
    // After a clear the map holds only newer lookups, and this answer was made under the old sign-in.
    if (generation === this.generation) {
      this.flying.delete(key);
      if (outcome.dropAuth) this.authCache = null;
      if (outcome.ttl !== null) this.store(key, outcome.info, this.deps.now() + outcome.ttl);
    }
    return outcome.info;
  }

  private store(key: string, info: GhRefInfo | null, expires: number): void {
    this.refCache.delete(key);
    this.refCache.set(key, { info, expires });
    for (const oldest of this.refCache.keys()) {
      if (this.refCache.size <= REF_CACHE_MAX) break;
      this.refCache.delete(oldest);
    }
  }

  /** A slot for one lookup process, a promise of one when all are busy, or null when the queue is full. */
  private acquire(): Promise<void> | null {
    if (this.active < LOOKUP_PROCS) {
      this.active += 1;
      return Promise.resolve();
    }
    if (this.waiting.length >= LOOKUP_QUEUE) return null;
    return new Promise((resolve) => this.waiting.push(resolve));
  }

  private release(): void {
    const next = this.waiting.shift();
    if (next !== undefined) next();
    else this.active -= 1;
  }

  private within(lookup: Promise<GhRefInfo | null>): Promise<GhRefInfo | null> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve(null), this.deps.refWaitMs);
      timer.unref?.();
      void lookup.then((info) => {
        clearTimeout(timer);
        resolve(info);
      });
    });
  }
}
