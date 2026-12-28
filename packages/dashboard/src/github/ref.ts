/**
 * The scanner: a page key `owner/repo/kind/id` is checked character by character before any part of it reaches a
 * GraphQL variable or an API path. A key it rejects is never asked and never named in an answer. No part it takes can
 * start with `-` or hold `/`, `%`, `?`, `#`, `@`, `{`, `}`, a space or a control character, except a release tag
 * (`@scope/name@1.0.0`), which reaches a GraphQL variable only, never a path.
 */

export type GhRefParts =
  | { kind: 'number'; owner: string; repo: string; number: string }
  | { kind: 'commit'; owner: string; repo: string; sha: string }
  | { kind: 'advisory'; owner: string; repo: string; ghsa: string }
  | { kind: 'release'; owner: string; repo: string; tag: string };

const KEY_MAX = 256;
const OWNER_MAX = 39;
const REPO_MAX = 100;
const NUMBER_DIGITS_MAX = 10;
const NUMBER_MAX = 2_147_483_647;
const SHA_MIN = 7;
const SHA_MAX = 40;
const TAG_MAX = 100;
/** What a git ref name cannot hold, besides a space and a control character. */
const TAG_REFUSED = '~^:?*[\\';
const GHSA_PREFIX = 'GHSA-';
const GHSA_LENGTH = 19;
const GHSA_GROUP = 4;
/** GitHub's advisory id alphabet. */
const GHSA_ALPHABET = '23456789cfghjmpqrvwx';

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

function isLetter(code: number): boolean {
  return (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

function isHex(code: number): boolean {
  return isDigit(code) || (code >= 0x41 && code <= 0x46) || (code >= 0x61 && code <= 0x66);
}

const HYPHEN = 0x2d;
const UNDERSCORE = 0x5f;
const DOT = 0x2e;

function isOwner(text: string): boolean {
  if (text.length < 1 || text.length > OWNER_MAX) return false;
  const first = text.charCodeAt(0);
  if (!isLetter(first) && !isDigit(first)) return false;
  for (let i = 1; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (!isLetter(code) && !isDigit(code) && code !== HYPHEN && code !== UNDERSCORE) return false;
  }
  return true;
}

function isRepo(text: string): boolean {
  if (text.length < 1 || text.length > REPO_MAX) return false;
  if (text.charCodeAt(0) === HYPHEN) return false;
  let dotsOnly = true;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code !== DOT) dotsOnly = false;
    if (!isLetter(code) && !isDigit(code) && code !== HYPHEN && code !== UNDERSCORE && code !== DOT) return false;
  }
  return !dotsOnly;
}

function isNumber(text: string): boolean {
  if (text.length < 1 || text.length > NUMBER_DIGITS_MAX) return false;
  if (text.charCodeAt(0) === 0x30) return false;
  for (let i = 0; i < text.length; i += 1) if (!isDigit(text.charCodeAt(i))) return false;
  return Number(text) <= NUMBER_MAX;
}

function isSha(text: string): boolean {
  if (text.length < SHA_MIN || text.length > SHA_MAX) return false;
  for (let i = 0; i < text.length; i += 1) if (!isHex(text.charCodeAt(i))) return false;
  return true;
}

function inGhsaAlphabet(code: number): boolean {
  for (let i = 0; i < GHSA_ALPHABET.length; i += 1) if (GHSA_ALPHABET.charCodeAt(i) === code) return true;
  return false;
}

/** `GHSA-xxxx-xxxx-xxxx`, exact case, each `x` from {@link GHSA_ALPHABET}. */
function isGhsa(text: string): boolean {
  if (text.length !== GHSA_LENGTH || !text.startsWith(GHSA_PREFIX)) return false;
  let at = GHSA_PREFIX.length;
  for (let group = 0; group < 3; group += 1) {
    if (group > 0) {
      if (text.charCodeAt(at) !== HYPHEN) return false;
      at += 1;
    }
    for (let i = 0; i < GHSA_GROUP; i += 1) {
      if (!inGhsaAlphabet(text.charCodeAt(at))) return false;
      at += 1;
    }
  }
  return at === text.length;
}

/** A git tag of printable ASCII: `v1.2.3`, `@scope/name@1.2.3`. */
function isTag(text: string): boolean {
  if (text.length < 1 || text.length > TAG_MAX || text.charCodeAt(0) === HYPHEN) return false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code <= 0x20 || code >= 0x7f || TAG_REFUSED.includes(text.charAt(i))) return false;
  }
  return !text.startsWith('/') && !text.endsWith('/') && !text.includes('//');
}

/** The parts of a page key, or null when any part fails the grammar. Only a release tag may hold a `/`. */
export function parseRefKey(key: string): GhRefParts | null {
  if (key.length < 1 || key.length > KEY_MAX) return null;
  const parts = key.split('/');
  if (parts.length < 4) return null;
  const [owner, repo, kind, id] = parts as [string, string, string, string];
  if (!isOwner(owner) || !isRepo(repo)) return null;
  if (kind === 'release') {
    const tag = parts.slice(3).join('/');
    return isTag(tag) ? { kind: 'release', owner, repo, tag } : null;
  }
  if (parts.length !== 4) return null;
  switch (kind) {
    case 'pull':
    case 'issue':
      return isNumber(id) ? { kind: 'number', owner, repo, number: id } : null;
    case 'commit':
      return isSha(id) ? { kind: 'commit', owner, repo, sha: id.toLowerCase() } : null;
    case 'advisory':
      return isGhsa(id) ? { kind: 'advisory', owner, repo, ghsa: id } : null;
    default:
      return null;
  }
}

/**
 * The key of one lookup in a batch: owner and repo lower-cased (GitHub does not tell them apart), so `pull` and
 * `issue` of one number, and two spellings of one repository, share one.
 */
export function refLookupKey(parts: GhRefParts): string {
  const repo = `${parts.owner.toLowerCase()}/${parts.repo.toLowerCase()}`;
  switch (parts.kind) {
    case 'number':
      return `${repo}#${parts.number}`;
    case 'commit':
      return `${repo}@${parts.sha}`;
    case 'advisory':
      return `${repo}!${parts.ghsa}`;
    case 'release':
      return `${repo}:${parts.tag}`;
  }
}
