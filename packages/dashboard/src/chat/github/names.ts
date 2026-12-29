/**
 * How a repository, an issue or pull request and a branch are written, read character by character. Only what these
 * functions take reaches a GraphQL variable; nothing of it is ever put into a query text or a path. This module has no
 * imports: the server, the host and the link lookups read with it.
 */

const OWNER_MAX = 39;
const REPO_MAX = 100;
const NUMBER_DIGITS_MAX = 10;
const NUMBER_MAX = 2_147_483_647;
const BRANCH_MAX = 200;
/** What a git branch name cannot hold, besides a space and a control character. */
const BRANCH_REFUSED = '~^:?*[\\';
const HYPHEN = 0x2d;
const UNDERSCORE = 0x5f;
const DOT = 0x2e;

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

function isLetter(code: number): boolean {
  return (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

function isRepoCode(code: number): boolean {
  return isLetter(code) || isDigit(code) || code === HYPHEN || code === UNDERSCORE || code === DOT;
}

export function isOwnerName(text: string): boolean {
  if (text.length < 1 || text.length > OWNER_MAX) return false;
  const first = text.charCodeAt(0);
  if (!isLetter(first) && !isDigit(first)) return false;
  for (let i = 1; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (!isLetter(code) && !isDigit(code) && code !== HYPHEN && code !== UNDERSCORE) return false;
  }
  return true;
}

export function isRepoName(text: string): boolean {
  if (text.length < 1 || text.length > REPO_MAX) return false;
  if (text.charCodeAt(0) === HYPHEN) return false;
  let dotsOnly = true;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code !== DOT) dotsOnly = false;
    if (!isRepoCode(code)) return false;
  }
  return !dotsOnly;
}

/** The number of an issue or a pull request: digits with no leading zero. */
export function isItemNumber(text: string): boolean {
  if (text.length < 1 || text.length > NUMBER_DIGITS_MAX) return false;
  if (text.charCodeAt(0) === 0x30) return false;
  for (let i = 0; i < text.length; i += 1) if (!isDigit(text.charCodeAt(i))) return false;
  return Number(text) <= NUMBER_MAX;
}

export function isBranchName(text: string): boolean {
  if (text.length < 1 || text.length > BRANCH_MAX || text.charCodeAt(0) === HYPHEN) return false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code <= 0x20 || code === 0x7f || BRANCH_REFUSED.includes(text.charAt(i))) return false;
  }
  return !text.startsWith('/') && !text.endsWith('/') && !text.includes('//') && !text.includes('..');
}

export type GithubTarget =
  | { kind: 'repo'; owner: string; repo: string }
  | { kind: 'item'; owner: string; repo: string; number: number }
  | { kind: 'branch'; owner: string; repo: string; branch: string };

/** `other-host`: a web address that is not on github.com. `example`: the `owner/repo` of a description, copied. */
export type TargetRead = GithubTarget | 'other-host' | 'example' | null;

const WRAPS: Readonly<Record<string, string>> = { '<': '>', '`': '`', '"': '"', "'": "'", '(': ')', '[': ']' };
/** What people and models write between a repository and a number. */
const NUMBER_WORDS = ['pr', 'pull', 'pulls', 'request', 'issue', 'issues', 'number', 'no.'];
const ITEM_SEGMENTS = ['pull', 'pulls', 'issue', 'issues'];
const BRANCH_SEGMENTS = ['tree', 'commits'];
/** The pages of a repository that name nothing in it. */
const REPO_SEGMENTS = ['pulls', 'issues', 'actions', 'branches', 'commits'];

function unwrapped(raw: string): string {
  let text = raw.trim();
  while (text.length > 2 && WRAPS[text[0]!] === text[text.length - 1]) text = text.slice(1, -1).trim();
  return text;
}

/** `text` without the `.` or `,` a sentence puts after it. */
function withoutStop(text: string): string {
  return text.endsWith('.') || text.endsWith(',') ? text.slice(0, -1) : text;
}

function itemOf(owner: string, repo: string, number: string): GithubTarget | null {
  return isItemNumber(number) ? { kind: 'item', owner, repo, number: Number(number) } : null;
}

function branchOf(owner: string, repo: string, branch: string): GithubTarget | null {
  return isBranchName(branch) ? { kind: 'branch', owner, repo, branch } : null;
}

/** `rocket` of the clone address `rocket.git`. */
function withoutGit(name: string): string {
  return name.endsWith('.git') ? name.slice(0, -4) : name;
}

/** The parts after `github.com/`, or of `owner/repo/pull/12`. */
function fromSegments(parts: readonly string[]): GithubTarget | null {
  const [owner = '', name = '', kind, ...rest] = parts.filter((part) => part !== '');
  const repo = withoutGit(name);
  if (!isOwnerName(owner) || !isRepoName(repo)) return null;
  if (kind === undefined) return { kind: 'repo', owner, repo };
  if (rest.length === 0) {
    if (REPO_SEGMENTS.includes(kind)) return { kind: 'repo', owner, repo };
    return itemOf(owner, repo, withoutStop(kind));
  }
  if (ITEM_SEGMENTS.includes(kind)) return itemOf(owner, repo, withoutStop(rest[0]!));
  if (BRANCH_SEGMENTS.includes(kind)) return branchOf(owner, repo, rest.join('/'));
  return null;
}

function fromUrl(text: string): TargetRead {
  let url: URL;
  try {
    url = new URL(text);
  } catch {
    return null;
  }
  const host = url.hostname.startsWith('www.') ? url.hostname.slice(4) : url.hostname;
  if (host !== 'github.com' || url.port !== '' || url.username !== '' || url.password !== '') return 'other-host';
  try {
    return fromSegments(url.pathname.split('/').map((part) => decodeURIComponent(part)));
  } catch {
    return null;
  }
}

/** What follows `owner/repo` in `owner/repo#12`, `owner/repo 12`, `owner/repo PR #12` and `owner/repo@branch`. */
function fromTail(owner: string, repo: string, tail: string): GithubTarget | null {
  if (tail === '') return { kind: 'repo', owner, repo };
  if (tail.startsWith('@')) return branchOf(owner, repo, tail.slice(1));
  if (!tail.startsWith('#') && !tail.startsWith(' ')) return null;
  const words = tail.split(' ').filter((word) => word !== '' && !NUMBER_WORDS.includes(word.toLowerCase()));
  if (words.length !== 1) return null;
  const number = withoutStop(words[0]!);
  return itemOf(owner, repo, number.startsWith('#') ? number.slice(1) : number);
}

/** What `raw` names on github.com; null for anything that does not read. */
export function readTarget(raw: string): TargetRead {
  const text = unwrapped(raw);
  const low = text.toLowerCase();
  let read: TargetRead;
  if (low.startsWith('https://') || low.startsWith('http://')) read = fromUrl(text);
  else if (low.startsWith('github.com/') || low.startsWith('www.github.com/')) read = fromUrl(`https://${text}`);
  else {
    const slash = text.indexOf('/');
    if (slash === -1) return null;
    let end = slash + 1;
    while (end < text.length && isRepoCode(text.charCodeAt(end))) end += 1;
    const owner = text.slice(0, slash);
    const repo = withoutGit(text.slice(slash + 1, end));
    if (text[end] === '/') read = fromSegments(text.split('/'));
    else if (!isOwnerName(owner) || !isRepoName(repo)) return null;
    else read = fromTail(owner, repo, text.slice(end));
  }
  if (typeof read !== 'object' || read === null) return read;
  return read.owner.toLowerCase() === 'owner' && read.repo.toLowerCase() === 'repo' ? 'example' : read;
}

/** The one form the host and the results use: `owner/repo`, `owner/repo#12` or `owner/repo@branch`. */
export function targetText(target: GithubTarget): string {
  const repo = `${target.owner}/${target.repo}`;
  if (target.kind === 'item') return `${repo}#${String(target.number)}`;
  return target.kind === 'branch' ? `${repo}@${target.branch}` : repo;
}
