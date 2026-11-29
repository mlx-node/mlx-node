/**
 * A scripted `gh` for the GitHub service and routes: every run is logged with its argv, env and deadline, and each
 * answer may be held until the test releases it. No real `gh` runs, and the clock is the test's.
 */

import type { GitRun } from '../../src/chat/work-git.js';
import { API_HEAD, type GithubDeps } from '../../src/github/service.js';

export const GH = '/opt/homebrew/bin/gh';
export const LOGIN_PATH = '/opt/homebrew/bin:/Users/u/.local/bin';
export const VERSION_OUT = 'gh version 2.105.0 (2026-11-17)\nhttps://github.com/cli/cli/releases/tag/v2.105.0\n';

export type Answer = GitRun | Promise<GitRun>;

export interface GhCall {
  bin: string;
  args: readonly string[];
  env: Readonly<Record<string, string>>;
  timeoutMs: number;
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

export function apiError(status: string, message = 'Not Found'): GitRun {
  return exit(
    JSON.stringify({ message, documentation_url: 'https://docs.github.com/rest', status }),
    `gh: ${message} (HTTP ${status})\n`,
    1,
  );
}

export function issueOut(fields: Record<string, unknown> = {}): GitRun {
  return exit(
    `${JSON.stringify({ title: 'Fix the scheduler deadlock', state: 'open', reason: null, draft: false, pull: true, merged: false, ...fields })}\n`,
  );
}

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

export interface FakeGhScript {
  version?: () => Answer;
  auth?: () => Answer;
  /** The endpoint argument, e.g. `repos/o/r/issues/1`. */
  api?: (endpoint: string) => Answer;
}

export interface FakeGh {
  deps: Partial<GithubDeps>;
  calls: GhCall[];
  /** Runs started and not yet answered. */
  open: () => number;
  /** The most runs open at one time. */
  peak: () => number;
  advance: (ms: number) => void;
  authRuns: () => number;
  apiRuns: () => number;
}

export function fakeGh(script: FakeGhScript, extra: Partial<GithubDeps> = {}): FakeGh {
  let now = 1_764_400_000_000;
  let open = 0;
  let peak = 0;
  const calls: GhCall[] = [];
  const answer = (args: readonly string[]): Answer => {
    if (args[0] === '--version') return script.version?.() ?? exit(VERSION_OUT);
    if (args[0] === 'auth') return script.auth?.() ?? signedIn();
    return script.api?.(args[API_HEAD.length] ?? '') ?? issueOut();
  };
  const deps: Partial<GithubDeps> = {
    platform: 'darwin',
    base: { HOME: '/Users/u', PATH: '/usr/bin:/bin', GH_TOKEN: 'ghp_secret', EXA_API_KEY: 'exa-secret' },
    home: '/Users/u',
    loginPath: Promise.resolve(LOGIN_PATH),
    find: async () => GH,
    run: async (bin, args, env, options) => {
      calls.push({ bin, args, env, timeoutMs: options.timeoutMs });
      open += 1;
      peak = Math.max(peak, open);
      try {
        return await answer(args);
      } finally {
        open -= 1;
      }
    },
    now: () => now,
    ...extra,
  };
  return {
    deps,
    calls,
    open: () => open,
    peak: () => peak,
    advance: (ms) => {
      now += ms;
    },
    authRuns: () => calls.filter((call) => call.args[0] === 'auth').length,
    apiRuns: () => calls.filter((call) => call.args[0] === 'api').length,
  };
}
