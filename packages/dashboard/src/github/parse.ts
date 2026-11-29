/**
 * Readers of `gh` output. `JSON.parse` in a `try`, then every field checked by hand; text is read with `includes` and
 * `split`, never a pattern.
 */

import type { GitRun } from '../chat/work-git.js';
import type {
  GhAdvisorySeverity,
  GhAdvisoryStatus,
  GhAuthReason,
  GhAuthState,
  GhIssueStatus,
  GhPullStatus,
  GhRefInfo,
} from './types.js';

const VERSION_MAX = 32;
const LOGIN_MAX = 100;
const BOT_TAIL = '[bot]';
export const TITLE_MAX = 256;

const ADVISORY_STATES: readonly GhAdvisoryStatus[] = ['triage', 'draft', 'published', 'closed', 'withdrawn'];
const ADVISORY_SEVERITIES: readonly GhAdvisorySeverity[] = ['critical', 'high', 'medium', 'low'];

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** The JSON object `text` holds, or null when it is not JSON or not an object. */
function jsonObject(text: string): Json | null {
  try {
    const value: unknown = JSON.parse(text);
    return isObject(value) ? value : null;
  } catch {
    return null;
  }
}

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

function isLetter(code: number): boolean {
  return (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

function firstLine(text: string): string {
  const end = text.indexOf('\n');
  const line = end === -1 ? text : text.slice(0, end);
  return line.endsWith('\r') ? line.slice(0, -1) : line;
}

/** `gh version 2.105.0 (2026-11-17)` → `2.105.0`; null for any other first line. */
export function parseVersion(stdout: string): string | null {
  const words = firstLine(stdout).split(' ');
  if (words[0] !== 'gh' || words[1] !== 'version') return null;
  const version = words[2];
  if (version === undefined || version.length < 1 || version.length > VERSION_MAX) return null;
  for (let i = 0; i < version.length; i += 1) {
    const code = version.charCodeAt(i);
    const ch = version.charAt(i);
    if (!isDigit(code) && !isLetter(code) && ch !== '.' && ch !== '+' && ch !== '-') return null;
  }
  return version;
}

/** A GitHub login (an app's ends in `[bot]`), else null. */
export function cleanLogin(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const name = value.endsWith(BOT_TAIL) ? value.slice(0, -BOT_TAIL.length) : value;
  if (name.length < 1 || name.length > LOGIN_MAX) return null;
  for (let i = 0; i < name.length; i += 1) {
    const code = name.charCodeAt(i);
    const ch = name.charAt(i);
    if (!isDigit(code) && !isLetter(code) && ch !== '-' && ch !== '_') return null;
  }
  return value;
}

/**
 * One line of at most {@link TITLE_MAX} UTF-16 units: control characters read as spaces, runs of spaces as one, no
 * space at either end, and a cut never splits a surrogate pair. Null when nothing is left.
 */
export function cleanTitle(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  let out = '';
  let space = false;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 0x20 || code === 0x7f) {
      space = out !== '';
      continue;
    }
    if (space) out += ' ';
    space = false;
    out += value.charAt(i);
  }
  if (out.length > TITLE_MAX) {
    const high = out.charCodeAt(TITLE_MAX - 1);
    out = out.slice(0, high >= 0xd800 && high <= 0xdbff ? TITLE_MAX - 1 : TITLE_MAX);
    if (out.endsWith(' ')) out = out.slice(0, -1);
  }
  return out === '' ? null : out;
}

function state(
  kind: GhAuthState['kind'],
  reason: GhAuthReason | null,
  login: string | null,
  path: string | null,
  version: string | null,
  now: number,
): GhAuthState {
  return { kind, reason, login, path, version, checkedAt: now };
}

/**
 * The sign-in state from one run of `gh auth status --hostname github.com --active --json hosts`. A refused token and
 * a network failure both read `state: "error"`; only GitHub's 401 text means the token is bad.
 */
export function parseAuthStatus(run: GitRun, path: string, version: string | null, now: number): GhAuthState {
  const make = (kind: GhAuthState['kind'], reason: GhAuthReason | null, login: string | null = null): GhAuthState =>
    state(kind, reason, login, path, version, now);
  if (run.ended === 'timeout') return make('error', 'timeout');
  if (run.ended === 'error') return make('error', 'failed');
  const body = jsonObject(run.stdout);
  if (body !== null) {
    if (!isObject(body.hosts)) return make('error', 'unreadable');
    const list = body.hosts['github.com'];
    if (!Array.isArray(list) || list.length === 0) return make('signed-out', 'no-account');
    const entries: unknown[] = list;
    const entry = entries.find((item) => isObject(item) && item.active === true) ?? entries[0];
    if (!isObject(entry)) return make('error', 'failed');
    const login = cleanLogin(entry.login);
    if (entry.state === 'success') return make('signed-in', null, login);
    if (entry.state === 'timeout') return make('error', 'timeout', login);
    if (
      entry.state === 'error' &&
      typeof entry.error === 'string' &&
      (entry.error.includes('HTTP 401') || entry.error.includes('Bad credentials'))
    ) {
      return make('signed-out', 'bad-token', login);
    }
    return make('error', 'failed', login);
  }
  if (run.stderr.includes('unknown flag')) return make('outdated', null);
  if (run.stderr.toLowerCase().includes('not logged in')) return make('signed-out', 'no-account');
  if (run.code === 0) return make('error', 'unreadable');
  return make('error', 'failed');
}

/** A pull request or an issue from `repos/{o}/{r}/issues/{n}` through `ISSUE_JQ`; null when it does not read. */
export function parseIssue(stdout: string): GhRefInfo | null {
  const body = jsonObject(stdout);
  if (body === null) return null;
  const title = cleanTitle(body.title);
  if (title === null || (body.state !== 'open' && body.state !== 'closed')) return null;
  const open = body.state === 'open';
  if (body.pull === true) {
    let status: GhPullStatus;
    if (open) status = body.draft === true ? 'draft' : 'open';
    else status = body.merged === true ? 'merged' : 'closed';
    return { kind: 'pull', status, title };
  }
  let status: GhIssueStatus = 'open';
  if (!open) status = body.reason === 'not_planned' || body.reason === 'duplicate' ? 'not-planned' : 'completed';
  return { kind: 'issue', status, title };
}

/** A commit from `repos/{o}/{r}/commits/{sha}` through `COMMIT_JQ`: the first line of its message. */
export function parseCommit(stdout: string): GhRefInfo | null {
  const body = jsonObject(stdout);
  if (body === null || typeof body.message !== 'string') return null;
  const title = cleanTitle(body.message);
  return title === null ? null : { kind: 'commit', title };
}

/** A repository security advisory through `ADVISORY_JQ`. A severity GitHub does not list reads as none. */
export function parseAdvisory(stdout: string): GhRefInfo | null {
  const body = jsonObject(stdout);
  if (body === null) return null;
  const title = cleanTitle(body.summary);
  const status = ADVISORY_STATES.find((value) => value === body.state);
  if (title === null || status === undefined) return null;
  const severity = ADVISORY_SEVERITIES.find((value) => value === body.severity) ?? null;
  return { kind: 'advisory', status, severity, title };
}

/** The HTTP status in GitHub's error body, which `gh api` prints on stdout when it exits non-zero; else null. */
export function apiErrorStatus(stdout: string): number | null {
  const body = jsonObject(stdout);
  if (body === null) return null;
  const status = body.status;
  if (typeof status === 'number') return Number.isInteger(status) ? status : null;
  if (typeof status !== 'string' || status.length < 1 || status.length > 3) return null;
  for (let i = 0; i < status.length; i += 1) if (!isDigit(status.charCodeAt(i))) return null;
  return Number(status);
}
