/**
 * Readers of `gh` output and GitHub's API answers. `JSON.parse` in a `try`, then every field checked by hand; text is
 * read with `includes` and `split`, never a pattern.
 */

import type { GitRun } from '../chat/work-git.js';
import { plainExcerpt } from './excerpt.js';
import type {
  GhAdvisorySeverity,
  GhAdvisoryStatus,
  GhAuthReason,
  GhAuthState,
  GhIssueStatus,
  GhLabel,
  GhPullStatus,
  GhRefInfo,
  GhReleaseStatus,
} from './types.js';

const VERSION_MAX = 32;
const LOGIN_MAX = 100;
const BOT_TAIL = '[bot]';
export const TITLE_MAX = 256;
export const LABELS_MAX = 10;
export const LABEL_MAX = 50;
/** A commit's author name when it has no GitHub login. */
export const NAME_MAX = 100;
const DATE_MAX = 40;
const COUNT_MAX = 1_000_000_000;
const CVE_DIGITS_MAX = 19;
const TOKEN_MAX = 255;

const ADVISORY_STATES: readonly GhAdvisoryStatus[] = ['triage', 'draft', 'published', 'closed', 'withdrawn'];
const ADVISORY_SEVERITIES: readonly GhAdvisorySeverity[] = ['critical', 'high', 'medium', 'low'];

type Json = Record<string, unknown>;

export function isObject(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** The JSON object `text` holds, or null when it is not JSON or not an object. */
export function jsonObject(text: string): Json | null {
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
  return cleanLine(value, TITLE_MAX);
}

function cleanLine(value: unknown, max: number): string | null {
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
  if (out.length > max) {
    const high = out.charCodeAt(max - 1);
    out = out.slice(0, high >= 0xd800 && high <= 0xdbff ? max - 1 : max);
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

/** Epoch ms of an ISO 8601 time as GitHub writes it; null for anything else. */
export function cleanTime(value: unknown): number | null {
  if (typeof value !== 'string' || value.length < 10 || value.length > DATE_MAX) return null;
  const at = Date.parse(value);
  return Number.isFinite(at) ? at : null;
}

/** A line count of `stats`: a whole number from 0 to a billion. */
function cleanCount(value: unknown): number | null {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= COUNT_MAX ? value : null;
}

/** A label color: 6 hex digits, lower-cased. */
function cleanColor(value: unknown): string | null {
  if (typeof value !== 'string' || value.length !== 6) return null;
  for (let i = 0; i < 6; i += 1) {
    const code = value.charCodeAt(i);
    if (!isDigit(code) && !((code >= 0x41 && code <= 0x46) || (code >= 0x61 && code <= 0x66))) return null;
  }
  return value.toLowerCase();
}

/** At most {@link LABELS_MAX} labels with a name that reads, in GitHub's order. */
export function cleanLabels(value: unknown): GhLabel[] {
  if (!Array.isArray(value)) return [];
  const labels: GhLabel[] = [];
  for (const item of value as unknown[]) {
    if (labels.length === LABELS_MAX) break;
    if (!isObject(item)) continue;
    const name = cleanLine(item.name, LABEL_MAX);
    if (name !== null) labels.push({ name, color: cleanColor(item.color) });
  }
  return labels;
}

/** `CVE-` then a 4-digit year, `-` and 4 or more digits; null for anything else. */
function cleanCve(value: unknown): string | null {
  if (typeof value !== 'string' || !value.startsWith('CVE-') || value[8] !== '-') return null;
  const year = value.slice(4, 8);
  const number = value.slice(9);
  if (number.length < 4 || number.length > CVE_DIGITS_MAX) return null;
  for (const part of [year, number]) {
    for (let i = 0; i < part.length; i += 1) if (!isDigit(part.charCodeAt(i))) return null;
  }
  return value;
}

/**
 * The token `gh auth token` printed: one line of 1 to 255 letters, digits and `_`, else null. Nothing of `stdout`
 * goes anywhere else.
 */
export function readToken(stdout: string): string | null {
  let end = stdout.length;
  if (stdout.endsWith('\n')) end -= 1;
  if (end > 0 && stdout.charAt(end - 1) === '\r') end -= 1;
  if (end < 1 || end > TOKEN_MAX) return null;
  for (let i = 0; i < end; i += 1) {
    const code = stdout.charCodeAt(i);
    if (!isDigit(code) && !isLetter(code) && stdout.charAt(i) !== '_') return null;
  }
  return stdout.slice(0, end);
}

/** `author { __typename login }` of an issue or a pull request; GraphQL drops the `[bot]` REST writes for an app. */
function actorLogin(value: unknown): string | null {
  if (!isObject(value) || typeof value.login !== 'string') return null;
  const bot = value.__typename === 'Bot' && !value.login.endsWith(BOT_TAIL);
  return cleanLogin(bot ? `${value.login}${BOT_TAIL}` : value.login);
}

/**
 * A pull request or an issue from GraphQL `issueOrPullRequest`: the node GitHub answers decides the kind. A merged
 * pull request ends at its merge time (its close time when that does not read), any other closed one at its close
 * time. `stateReason` `NOT_PLANNED` and `DUPLICATE` read as not planned. Null when the node does not read.
 */
export function readThread(node: unknown): GhRefInfo | null {
  if (!isObject(node)) return null;
  const title = cleanTitle(node.title);
  if (title === null) return null;
  const closedAt = cleanTime(node.closedAt);
  const author = actorLogin(node.author);
  const openedAt = cleanTime(node.createdAt);
  const labels = cleanLabels(isObject(node.labels) ? node.labels.nodes : null);
  const excerpt = plainExcerpt(node.body);
  if (node.__typename === 'PullRequest') {
    let status: GhPullStatus;
    if (node.state === 'OPEN') status = node.isDraft === true ? 'draft' : 'open';
    else if (node.state === 'MERGED' || (node.state === 'CLOSED' && node.merged === true)) status = 'merged';
    else if (node.state === 'CLOSED') status = 'closed';
    else return null;
    let endedAt: number | null = null;
    if (status === 'merged') endedAt = cleanTime(node.mergedAt) ?? closedAt;
    else if (status === 'closed') endedAt = closedAt;
    return {
      kind: 'pull',
      status,
      title,
      additions: cleanCount(node.additions),
      deletions: cleanCount(node.deletions),
      author,
      openedAt,
      endedAt,
      labels,
      excerpt,
    };
  }
  if (node.__typename !== 'Issue') return null;
  let status: GhIssueStatus;
  if (node.state === 'OPEN') status = 'open';
  else if (node.state === 'CLOSED') {
    const reason = typeof node.stateReason === 'string' ? node.stateReason.toLowerCase() : null;
    status = reason === 'not_planned' || reason === 'duplicate' ? 'not-planned' : 'completed';
  } else return null;
  return {
    kind: 'issue',
    status,
    title,
    author,
    openedAt,
    endedAt: status === 'open' ? null : closedAt,
    labels,
    excerpt,
  };
}

/**
 * A commit from GraphQL `object(expression:)`: the first line of its message as the title, the rest as the excerpt,
 * the GitHub login of its author (GraphQL keeps an app's `[bot]` here), else the name in the commit, the committer
 * time and the line counts. Null when the node is not a commit that reads.
 */
export function readCommit(node: unknown): GhRefInfo | null {
  if (!isObject(node) || node.__typename !== 'Commit' || typeof node.message !== 'string') return null;
  const message = node.message;
  const end = message.indexOf('\n');
  const title = cleanTitle(firstLine(message));
  if (title === null) return null;
  const who = isObject(node.author) ? node.author : null;
  const user = who !== null && isObject(who.user) ? who.user.login : null;
  return {
    kind: 'commit',
    title,
    author: cleanLogin(user) ?? (who === null ? null : cleanLine(who.name, NAME_MAX)),
    committedAt: cleanTime(node.committedDate),
    additions: cleanCount(node.additions),
    deletions: cleanCount(node.deletions),
    excerpt: end === -1 ? null : plainExcerpt(message.slice(end + 1)),
  };
}

/**
 * A release from GraphQL `release(tagName:)`: its name as the title, its tag when it has none, and the start of its
 * notes as the excerpt. Null when the node does not read.
 */
export function readRelease(node: unknown): GhRefInfo | null {
  if (!isObject(node) || node.__typename !== 'Release') return null;
  const title = cleanTitle(node.name) ?? cleanTitle(node.tagName);
  if (title === null) return null;
  let status: GhReleaseStatus = 'published';
  if (node.isDraft === true) status = 'draft';
  else if (node.isPrerelease === true) status = 'prerelease';
  else if (node.isLatest === true) status = 'latest';
  return {
    kind: 'release',
    status,
    title,
    author: actorLogin(node.author),
    openedAt: cleanTime(node.createdAt),
    publishedAt: cleanTime(node.publishedAt),
    excerpt: plainExcerpt(node.description),
  };
}

/**
 * A repository security advisory from REST `repos/{o}/{r}/security-advisories/{id}`. A severity GitHub does not list
 * reads as none. Null when the summary or the state does not read.
 */
export function readAdvisory(body: unknown): GhRefInfo | null {
  if (!isObject(body)) return null;
  const title = cleanTitle(body.summary);
  const status = ADVISORY_STATES.find((value) => value === body.state);
  if (title === null || status === undefined) return null;
  const severity = ADVISORY_SEVERITIES.find((value) => value === body.severity) ?? null;
  return {
    kind: 'advisory',
    status,
    severity,
    title,
    author: isObject(body.author) ? cleanLogin(body.author.login) : null,
    openedAt: cleanTime(body.created_at),
    publishedAt: cleanTime(body.published_at),
    cve: cleanCve(body.cve_id),
    excerpt: plainExcerpt(body.description),
  };
}
