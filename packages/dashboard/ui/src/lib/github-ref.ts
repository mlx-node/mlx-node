/**
 * github.com addresses of a pull request, an issue, a commit, a release or a repository security advisory, read by a
 * hand-written scanner. The key it makes is what the page asks the host for (`GET /api/github/refs`), in the grammar of
 * the host's own scanner (`src/github/ref.ts`).
 */

import type { GhRefKind } from './github-types';
import { isWhitespace } from './text-scan';
import { hostKey, httpUrl } from './web-tools';

export interface GithubRef {
  kind: GhRefKind;
  owner: string;
  repo: string;
  /** The number, the lower-cased sha, the GHSA id or the release's tag, decoded (`@scope/name@1.0.0`). */
  id: string;
  /** `owner/repo/kind/id`: the host request key and the page cache key. */
  key: string;
  /** `owner/repo#91`, `owner/repo@abc1234`, `owner/repo GHSA-xxxx-xxxx-xxxx` or `owner/repo v1.2.3`. */
  label: string;
}

/** One part of a sent message: text, or a GitHub address drawn as a GitHub link. */
export type GithubSegment = string | { ref: GithubRef; href: string };

const MAX_LINKS = 50;
const PULL_TABS = new Set(['files', 'commits', 'checks', 'changes']);
const GHSA_ALPHABET = '23456789cfghjmpqrvwx';
/** What a git ref name cannot hold, besides a space and a control character. */
const TAG_REFUSED = '~^:?*[\\';
const TRAILING = '.,;:!?\'")]>}';

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

function isLetter(code: number): boolean {
  return (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

function isHex(code: number): boolean {
  return isDigit(code) || (code >= 0x41 && code <= 0x46) || (code >= 0x61 && code <= 0x66);
}

function isOwner(text: string): boolean {
  if (text.length < 1 || text.length > 39) return false;
  const first = text.charCodeAt(0);
  if (!isLetter(first) && !isDigit(first)) return false;
  for (let i = 1; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (!isLetter(code) && !isDigit(code) && code !== 0x2d && code !== 0x5f) return false;
  }
  return true;
}

function isRepo(text: string): boolean {
  if (text.length < 1 || text.length > 100 || text[0] === '-') return false;
  let dotsOnly = true;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code !== 0x2e) dotsOnly = false;
    if (!isLetter(code) && !isDigit(code) && code !== 0x2e && code !== 0x5f && code !== 0x2d) return false;
  }
  return !dotsOnly;
}

function isNumber(text: string): boolean {
  if (text.length < 1 || text.length > 10 || text[0] === '0') return false;
  for (let i = 0; i < text.length; i += 1) if (!isDigit(text.charCodeAt(i))) return false;
  return Number(text) <= 2147483647;
}

function isSha(text: string): boolean {
  if (text.length < 7 || text.length > 40) return false;
  for (let i = 0; i < text.length; i += 1) if (!isHex(text.charCodeAt(i))) return false;
  return true;
}

/** `GHSA-` then three groups of 4 from GitHub's id alphabet, joined by `-`; exact case. */
function isGhsa(text: string): boolean {
  if (text.length !== 19 || !text.startsWith('GHSA-')) return false;
  for (let i = 5; i < 19; i += 1) {
    const ch = text[i]!;
    if (i === 9 || i === 14) {
      if (ch !== '-') return false;
    } else if (!GHSA_ALPHABET.includes(ch)) {
      return false;
    }
  }
  return true;
}

/** A git tag of printable ASCII, as the host's scanner takes one. */
function isTag(text: string): boolean {
  if (text.length < 1 || text.length > 100 || text[0] === '-') return false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code <= 0x20 || code >= 0x7f || TAG_REFUSED.includes(text[i]!)) return false;
  }
  return !text.startsWith('/') && !text.endsWith('/') && !text.includes('//');
}

/** The tag of `/releases/tag/{tag}`: github.com escapes its `/` and `@`, a typed address may not. */
function tagOf(parts: readonly string[]): string | null {
  try {
    const tag = decodeURIComponent(parts.join('/'));
    return isTag(tag) ? tag : null;
  } catch {
    return null;
  }
}

function make(kind: GhRefKind, owner: string, repo: string, id: string): GithubRef {
  const label =
    kind === 'commit'
      ? `${owner}/${repo}@${id.slice(0, 7)}`
      : kind === 'advisory' || kind === 'release'
        ? `${owner}/${repo} ${id}`
        : `${owner}/${repo}#${id}`;
  return { kind, owner, repo, id, key: `${owner}/${repo}/${kind}/${id}`, label };
}

/**
 * The ref an address names, or null for any other address (or text that is not one). `/pull/{n}/commits/{sha}` names
 * the commit, with the key of `/commit/{sha}`, not the pull request.
 */
export function githubRef(href: string): GithubRef | null {
  const url = httpUrl(href.trim());
  if (url === null) return null;
  const host = hostKey(url);
  if (host !== 'github.com' && host !== 'www.github.com') return null;
  if (url.username !== '' || url.password !== '' || url.port !== '') return null;
  const parts = url.pathname.slice(1).split('/');
  if (parts.length > 1 && parts[parts.length - 1] === '') parts.pop();
  if (parts[2] === 'releases' && parts[3] === 'tag') {
    const [owner, repo] = parts as [string, string];
    const tag = tagOf(parts.slice(4));
    return isOwner(owner) && isRepo(repo) && tag !== null ? make('release', owner, repo, tag) : null;
  }
  for (const part of parts) if (part === '' || part.includes('%')) return null;
  const [owner, repo, kind, id, extra, sha] = parts;
  if (owner === undefined || repo === undefined || kind === undefined || id === undefined) return null;
  if (!isOwner(owner) || !isRepo(repo)) return null;
  if (kind === 'pull' && isNumber(id)) {
    if (parts.length === 4 || (parts.length === 5 && extra !== undefined && PULL_TABS.has(extra))) {
      return make('pull', owner, repo, id);
    }
    if (parts.length === 6 && extra === 'commits' && sha !== undefined && isSha(sha)) {
      return make('commit', owner, repo, sha.toLowerCase());
    }
    return null;
  }
  if (parts.length !== 4 && !(kind === 'security' && parts.length === 5)) return null;
  if (kind === 'issues' && isNumber(id)) return make('issue', owner, repo, id);
  if (kind === 'commit' && isSha(id)) return make('commit', owner, repo, id.toLowerCase());
  if (kind === 'security' && id === 'advisories' && extra !== undefined && isGhsa(extra)) {
    return make('advisory', owner, repo, extra);
  }
  return null;
}

/**
 * Sent text split into text and GitHub addresses. An address starts at `https://` or `http://` inside a word, ends
 * before whitespace or the first character above U+007F, and loses trailing punctuation; only a ref becomes a GitHub link.
 */
export function githubSegments(text: string): GithubSegment[] {
  const out: GithubSegment[] = [];
  let links = 0;
  let textStart = 0;
  let i = 0;
  while (i < text.length && links < MAX_LINKS) {
    const at = text.indexOf('http', i);
    if (at === -1) break;
    if (!text.startsWith('https://', at) && !text.startsWith('http://', at)) {
      i = at + 4;
      continue;
    }
    let end = at;
    while (end < text.length && text.charCodeAt(end) <= 0x7f && !isWhitespace(text[end]!)) end += 1;
    let cut = end;
    while (cut > at && TRAILING.includes(text[cut - 1]!)) cut -= 1;
    const address = text.slice(at, cut);
    const ref = githubRef(address);
    const url = ref === null ? null : httpUrl(address);
    if (ref !== null && url !== null) {
      if (at > textStart) out.push(text.slice(textStart, at));
      out.push({ ref, href: url.href });
      links += 1;
      textStart = cut;
      i = cut;
    } else {
      i = end;
    }
  }
  if (textStart < text.length) out.push(text.slice(textStart));
  return out;
}
