/**
 * Hand-written (zero-regex) parsers, validators, hooks/MCP detector, and symlink-free tree scanner for user skills.
 *
 * Every path step uses `lstat` so symbolic links, FIFOs, sockets, and device nodes are never followed or copied.
 */

import { type Stats } from 'node:fs';
import { lstat, open, readdir, readFile } from 'node:fs/promises';
import { basename, join } from 'node:path';

import { ApiError } from '../../api/errors.js';
import { ALLOWED_BUILTINS, BLOCKED, HIDDEN, refusedName } from '../commands.js';
import { BUNDLED_SKILL_NAMES, sha256Hex } from '../skills/manifest.js';
import { SKILL_REFUSAL_REASONS, type SkillDirSnapshot, type SkillFileInfo } from './types.js';

export type { SkillDirSnapshot };

export const MAX_FILE_BYTES = 256 * 1024;
export const MAX_SKILL_BYTES = 2 * 1024 * 1024;
export const MAX_SKILL_FILES = 100;
export const MAX_SKILLS_PER_PLAN = 50;
export const MAX_DETAIL_MARKDOWN_BYTES = 64 * 1024;
const MAX_WALK_DEPTH = 16;

const SCRIPT_EXTENSIONS: ReadonlySet<string> = new Set([
  '.sh',
  '.bash',
  '.zsh',
  '.py',
  '.js',
  '.mjs',
  '.cjs',
  '.ts',
  '.rb',
  '.ps1',
  '.cmd',
  '.bat',
  '.rhai',
]);

const SKIPPED_ROOT_CHILD_DIRS: ReadonlySet<string> = new Set([
  '.git',
  '.github',
  '.grok-plugin',
  '.claude-plugin',
  'node_modules',
  'hooks',
  'skills',
]);

/** Plugin/hook/MCP top-level entries that must never be copied into a standalone skill directory. */
export const PLUGIN_DESCRIPTOR_TOP_LEVEL: ReadonlySet<string> = new Set([
  'hooks',
  'hooks.json',
  '.mcp.json',
  'plugin.json',
  '.grok-plugin',
  '.claude-plugin',
]);

function isLowerAlpha(code: number): boolean {
  return code >= 0x61 && code <= 0x7a;
}

function isUpperAlpha(code: number): boolean {
  return code >= 0x41 && code <= 0x5a;
}

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

function isLowerAlphaNum(code: number): boolean {
  return isLowerAlpha(code) || isDigit(code);
}

function isHexChar(code: number): boolean {
  return isDigit(code) || (code >= 0x61 && code <= 0x66) || (code >= 0x41 && code <= 0x46);
}

function isControlOrNull(code: number): boolean {
  return code < 0x20 || code === 0x7f;
}

function hasControlOrWhitespace(text: string): boolean {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code <= 0x20 || code === 0x7f) return true;
  }
  return false;
}

function hasControlChars(text: string): boolean {
  for (let i = 0; i < text.length; i += 1) {
    if (isControlOrNull(text.charCodeAt(i))) return true;
  }
  return false;
}

/**
 * Lowercase `a-z`, `0-9`, `-`, 1..64 chars, starts and ends with alphanumeric, and not in legacy `BLOCKED`/`HIDDEN`.
 * Preserved for journal recovery, listing already-installed skills on disk, and removal across upgrades.
 */
export function isValidSkillName(name: string): boolean {
  if (name.length < 1 || name.length > 64) return false;
  if (!isLowerAlphaNum(name.charCodeAt(0)) || !isLowerAlphaNum(name.charCodeAt(name.length - 1))) return false;
  for (let i = 0; i < name.length; i += 1) {
    const code = name.charCodeAt(i);
    if (!isLowerAlphaNum(code) && code !== 0x2d) return false;
  }
  return !BLOCKED.has(name) && !HIDDEN.has(name);
}

/**
 * Reserved names that new skill installs and updates must not claim: refused commands/app commands, allowed Work
 * built-ins, and bundled app skills.
 */
export function isReservedSkillName(name: string): boolean {
  return (
    refusedName(name) ||
    ALLOWED_BUILTINS.work.includes(name) ||
    (BUNDLED_SKILL_NAMES as readonly string[]).includes(name)
  );
}

/** Valid skill name that is also allowed for new installs and updates (not reserved). */
export function isInstallableSkillName(name: string): boolean {
  return isValidSkillName(name) && !isReservedSkillName(name);
}

/**
 * Validates a direct child folder basename under `<target>/skills/`:
 * non-empty, <= 100 chars, no `/`, `\`, NUL or control chars, not `.`/`..`, no leading `.`, not blank.
 */
export function isSafeFolderName(name: string): boolean {
  if (name.length === 0 || name.length > 100) return false;
  if (name === '.' || name === '..' || name.startsWith('.')) return false;
  if (name.includes('/') || name.includes('\\')) return false;
  if (hasControlChars(name)) return false;
  if (name.trim() === '') return false;
  return true;
}

/** Lowercases, converts spaces and underscores to hyphens, strips leading/trailing hyphens, and validates. */
export function normalizeSkillName(raw: string): string | null {
  const trimmed = raw.trim().toLowerCase();
  if (trimmed === '') return null;
  let converted = '';
  for (let i = 0; i < trimmed.length; i += 1) {
    const ch = trimmed.charAt(i);
    if (ch === ' ' || ch === '\t' || ch === '_') converted += '-';
    else converted += ch;
  }
  let start = 0;
  let end = converted.length;
  while (start < end && converted.charCodeAt(start) === 0x2d) start += 1;
  while (end > start && converted.charCodeAt(end - 1) === 0x2d) end -= 1;
  const candidate = converted.slice(start, end);
  return isValidSkillName(candidate) ? candidate : null;
}

/** True for a 40-char SHA-1 or 64-char SHA-256 hex commit hash. */
export function isFullCommitSha(ref: string): boolean {
  if (ref.length !== 40 && ref.length !== 64) return false;
  for (let i = 0; i < ref.length; i += 1) {
    if (!isHexChar(ref.charCodeAt(i))) return false;
  }
  return true;
}

function isRepoTokenChar(code: number): boolean {
  return (
    isLowerAlpha(code) ||
    isUpperAlpha(code) ||
    isDigit(code) ||
    code === 0x2d || // -
    code === 0x2e || // .
    code === 0x5f // _
  );
}

function isSafeRepoSegment(segment: string): boolean {
  if (segment === '' || segment === '.' || segment === '..' || segment.length > 100) return false;
  if (segment.startsWith('-')) return false;
  for (let i = 0; i < segment.length; i += 1) {
    if (!isRepoTokenChar(segment.charCodeAt(i))) return false;
  }
  return true;
}

function isSafeHost(host: string): boolean {
  if (host === '' || host.length > 253 || host.startsWith('-') || host.startsWith('.') || host.endsWith('.')) {
    return false;
  }
  // Optional port (e.g. host:8443) or IPv6 literal ([::1]:8443).
  let hostPart = host;
  if (host.startsWith('[')) {
    const close = host.indexOf(']');
    if (close === -1) return false;
    hostPart = host.slice(1, close);
    const rest = host.slice(close + 1);
    if (rest !== '') {
      if (!rest.startsWith(':') || rest.length < 2) return false;
      for (let i = 1; i < rest.length; i += 1) if (!isDigit(rest.charCodeAt(i))) return false;
    }
    if (hostPart === '') return false;
    for (let i = 0; i < hostPart.length; i += 1) {
      const c = hostPart.charCodeAt(i);
      if (!isHexChar(c) && c !== 0x3a && c !== 0x2e) return false;
    }
    return true;
  }
  const colon = host.indexOf(':');
  if (colon !== -1) {
    hostPart = host.slice(0, colon);
    const port = host.slice(colon + 1);
    if (port === '' || port.length > 5) return false;
    for (let i = 0; i < port.length; i += 1) if (!isDigit(port.charCodeAt(i))) return false;
  }
  if (hostPart === '' || hostPart.startsWith('-') || hostPart.endsWith('-')) return false;
  for (let i = 0; i < hostPart.length; i += 1) {
    const c = hostPart.charCodeAt(i);
    if (!isLowerAlpha(c) && !isUpperAlpha(c) && !isDigit(c) && c !== 0x2d && c !== 0x2e) return false;
  }
  return true;
}

/**
 * Strict Git ref validator (zero-regex) shared across direct git sources, marketplace catalogs, and fetch boundaries.
 * Rejects option injection (leading `-`), empty/overlong refs, whitespace/control chars, `..`, `@{`, `//`,
 * leading/trailing `/` or `.`, `.lock` component suffixes, and forbidden git ref metacharacters.
 */
export function isValidGitRef(ref: string): boolean {
  if (ref === '' || ref.length > 256 || ref === '@') return false;
  if (ref.startsWith('-') || ref.startsWith('/') || ref.endsWith('/') || ref.startsWith('.') || ref.endsWith('.')) {
    return false;
  }
  if (hasControlOrWhitespace(ref)) return false;
  if (ref.includes('..') || ref.includes('@{') || ref.includes('//')) return false;
  for (let i = 0; i < ref.length; i += 1) {
    const ch = ref.charAt(i);
    if (
      ch.trim() === '' ||
      ch === '~' ||
      ch === '^' ||
      ch === ':' ||
      ch === '?' ||
      ch === '*' ||
      ch === '[' ||
      ch === '\\'
    ) {
      return false;
    }
  }
  for (const component of ref.split('/')) {
    if (component === '' || component.startsWith('.') || component.endsWith('.lock')) return false;
  }
  return true;
}

/**
 * Validates and normalizes a relative POSIX subdirectory (no leading `/`, no `\`, no `..`, no empty segments).
 * Returns `''` for `'.'` / `'./'` only when `allowDot` is true; returns `null` when invalid.
 */
export function normalizeRelSubdir(raw: string, opts: { allowDot?: boolean } = {}): string | null {
  if (raw === '' || hasControlChars(raw) || raw.includes('\\')) return null;
  let value = raw;
  while (value.startsWith('./')) value = value.slice(2);
  while (value.endsWith('/') && value.length > 1) value = value.slice(0, -1);
  if (value === '.' || value === '') return opts.allowDot === true ? '' : null;
  if (value.startsWith('/')) return null;
  const segments = value.split('/');
  for (const seg of segments) {
    if (seg === '' || seg === '.' || seg === '..' || seg.length > 255) return null;
  }
  return segments.join('/');
}

/** True when a git URL points to github.com (case-insensitive host). */
export function isGithubUrl(url: string): boolean {
  const lower = url.toLowerCase();
  const schemeSep = lower.indexOf('://');
  if (schemeSep !== -1) {
    const afterScheme = lower.slice(schemeSep + 3);
    const slash = afterScheme.indexOf('/');
    const authority = slash === -1 ? afterScheme : afterScheme.slice(0, slash);
    const at = authority.lastIndexOf('@');
    const hostPort = at === -1 ? authority : authority.slice(at + 1);
    const colon = hostPort.indexOf(':');
    const host = colon === -1 ? hostPort : hostPort.slice(0, colon);
    return host === 'github.com';
  }
  const at = lower.indexOf('@');
  const colon = lower.indexOf(':');
  if (at !== -1 && colon > at) {
    const host = lower.slice(at + 1, colon);
    return host === 'github.com';
  }
  return false;
}

function stripOneDotGit(text: string): string {
  return text.endsWith('.git') ? text.slice(0, -4) : text;
}

/**
 * Normalizes a git URL for allowlist comparison (matching `mlx-agent`):
 * folds case on scheme and host only, and strips at most one trailing `.git`.
 */
export function normalizeGitUrlForPolicy(url: string): string {
  const trimmed = url.trim();
  const schemeSep = trimmed.indexOf('://');
  if (schemeSep !== -1) {
    const scheme = trimmed.slice(0, schemeSep).toLowerCase();
    const rest = trimmed.slice(schemeSep + 3);
    const slash = rest.indexOf('/');
    if (slash === -1) return `${scheme}://${rest.toLowerCase()}`;
    const authority = rest.slice(0, slash);
    let path = rest.slice(slash);
    while (path.length > 1 && path.endsWith('/')) path = path.slice(0, -1);
    path = stripOneDotGit(path);
    const at = authority.lastIndexOf('@');
    const normAuthority =
      at === -1 ? authority.toLowerCase() : `${authority.slice(0, at + 1)}${authority.slice(at + 1).toLowerCase()}`;
    return `${scheme}://${normAuthority}${path}`;
  }
  const at = trimmed.indexOf('@');
  const colon = trimmed.indexOf(':');
  if (at !== -1 && colon > at) {
    const user = trimmed.slice(0, at);
    const host = trimmed.slice(at + 1, colon).toLowerCase();
    let path = trimmed.slice(colon + 1);
    while (path.length > 1 && path.endsWith('/')) path = path.slice(0, -1);
    path = stripOneDotGit(path);
    return `${user}@${host}:${path}`;
  }
  return stripOneDotGit(trimmed);
}

export interface ParsedGitSource {
  raw: string;
  url: string;
  ref?: string;
  subdir?: string;
  origin: 'github' | 'git';
}

export type ParseGitSourceResult = { ok: true; value: ParsedGitSource } | { ok: false; message: string };

export interface ParseGitSourceOptions {
  /** Tests only: allow `file://` URLs when cloning local bare git fixtures. Default false. */
  allowFileProtocol?: boolean;
}

/**
 * Parses a git source string:
 * - GitHub shorthand: `owner/repo`, `owner/repo@ref`, `owner/repo#subdir`, `owner/repo@ref#subdir`
 * - HTTPS/HTTP/SSH/git URL: `https://host/owner/repo[.git][@ref][#subdir]`
 * - SCP SSH URL: `git@host:owner/repo.git[@ref][#subdir]`
 *
 * Rejects leading `-` (git argument injection), whitespace, NUL/control chars, `..` in subdir,
 * and disallowed schemes (`file://` unless `allowFileProtocol` is explicitly enabled for tests).
 */
export function parseGitSourceInput(rawInput: string, opts: ParseGitSourceOptions = {}): ParseGitSourceResult {
  const raw = rawInput.trim();
  if (raw === '') return { ok: false, message: 'Enter a repository name or git URL.' };
  if (raw.length > 2048) return { ok: false, message: 'Repository source is too long.' };
  if (hasControlOrWhitespace(raw)) {
    return { ok: false, message: 'Repository source cannot contain spaces or control characters.' };
  }
  if (raw.startsWith('-')) {
    return { ok: false, message: 'Repository source cannot start with "-".' };
  }

  // Extract optional `#subdir`
  let beforeHash = raw;
  let subdir: string | undefined;
  const hashIdx = raw.indexOf('#');
  if (hashIdx !== -1) {
    beforeHash = raw.slice(0, hashIdx);
    const rawSubdir = raw.slice(hashIdx + 1);
    if (rawSubdir.includes('#')) {
      return { ok: false, message: 'Repository source cannot contain multiple "#" fragments.' };
    }
    const normalized = normalizeRelSubdir(rawSubdir);
    if (normalized === null) {
      return { ok: false, message: 'Subfolder path is invalid.' };
    }
    subdir = normalized;
  }

  if (beforeHash === '') return { ok: false, message: 'Enter a repository name or git URL.' };

  // 1. URL with explicit scheme (`scheme://...`)
  const schemeSep = beforeHash.indexOf('://');
  if (schemeSep !== -1) {
    const scheme = beforeHash.slice(0, schemeSep).toLowerCase();
    const allowedSchemes =
      opts.allowFileProtocol === true ? ['https', 'http', 'ssh', 'git', 'file'] : ['https', 'http', 'ssh', 'git'];
    if (!allowedSchemes.includes(scheme)) {
      return { ok: false, message: `Unsupported URL scheme "${scheme}://". Use https://, ssh://, or owner/repo.` };
    }
    const afterScheme = beforeHash.slice(schemeSep + 3);
    if (scheme === 'file') {
      // Only reachable in tests when allowFileProtocol === true.
      const atIdx = afterScheme.lastIndexOf('@');
      let filePath = afterScheme;
      let ref: string | undefined;
      if (atIdx !== -1) {
        const candidateRef = afterScheme.slice(atIdx + 1);
        if (!isValidGitRef(candidateRef)) return { ok: false, message: 'Invalid git ref after "@".' };
        ref = candidateRef;
        filePath = afterScheme.slice(0, atIdx);
      }
      if (!filePath.startsWith('/') || filePath.length < 2) {
        return { ok: false, message: 'Invalid file:// repository URL.' };
      }
      return {
        ok: true,
        value: {
          raw,
          url: `file://${filePath}`,
          ...(ref === undefined ? {} : { ref }),
          ...(subdir === undefined ? {} : { subdir }),
          origin: 'git',
        },
      };
    }

    const firstSlash = afterScheme.indexOf('/');
    if (firstSlash === -1) {
      return { ok: false, message: 'Repository URL must include a repository path.' };
    }
    const authority = afterScheme.slice(0, firstSlash);
    const pathAndRef = afterScheme.slice(firstSlash + 1);
    if (authority === '' || pathAndRef === '') {
      return { ok: false, message: 'Repository URL must include a host and repository path.' };
    }

    // Reject embedded credentials in http(s); allow user@ in ssh://
    let hostPart = authority;
    if (authority.includes('@')) {
      if (scheme === 'http' || scheme === 'https') {
        return { ok: false, message: 'Do not embed credentials in HTTP(S) repository URLs.' };
      }
      const at = authority.indexOf('@');
      const user = authority.slice(0, at);
      hostPart = authority.slice(at + 1);
      if (user === '' || user.includes(':') || !isSafeRepoSegment(user)) {
        return { ok: false, message: 'Invalid user in SSH repository URL.' };
      }
    }
    if (!isSafeHost(hostPart)) {
      return { ok: false, message: 'Repository URL has an invalid host.' };
    }

    let pathPart = pathAndRef;
    let ref: string | undefined;
    const atInPath = pathAndRef.indexOf('@');
    if (atInPath !== -1) {
      pathPart = pathAndRef.slice(0, atInPath);
      const candidateRef = pathAndRef.slice(atInPath + 1);
      if (!isValidGitRef(candidateRef)) {
        return { ok: false, message: 'Invalid git ref after "@".' };
      }
      ref = candidateRef;
    }
    if (pathPart === '' || pathPart.includes('..') || pathPart.includes('\\') || pathPart.startsWith('/')) {
      return { ok: false, message: 'Repository URL path is invalid.' };
    }

    const url = `${scheme}://${authority}/${pathPart}`;
    return {
      ok: true,
      value: {
        raw,
        url,
        ...(ref === undefined ? {} : { ref }),
        ...(subdir === undefined ? {} : { subdir }),
        origin: isGithubUrl(url) ? 'github' : 'git',
      },
    };
  }

  // Reject other colon schemes like `javascript:...` or `ext:...` unless valid SCP `user@host:path`
  const colonIdx = beforeHash.indexOf(':');
  if (colonIdx !== -1) {
    const left = beforeHash.slice(0, colonIdx);
    const right = beforeHash.slice(colonIdx + 1);
    const atIdx = left.indexOf('@');
    if (atIdx === -1 || left.indexOf('@', atIdx + 1) !== -1) {
      return { ok: false, message: 'Invalid repository URL. Use owner/repo, https://..., or git@host:owner/repo.git.' };
    }
    const user = left.slice(0, atIdx);
    const host = left.slice(atIdx + 1);
    if (!isSafeRepoSegment(user) || !isSafeHost(host)) {
      return { ok: false, message: 'Invalid SSH repository host or user.' };
    }
    if (right === '' || right.startsWith('/') || right.includes('\\') || right.includes('..')) {
      return { ok: false, message: 'Invalid SSH repository path.' };
    }
    let pathPart = right;
    let ref: string | undefined;
    const refAt = right.indexOf('@');
    if (refAt !== -1) {
      pathPart = right.slice(0, refAt);
      const candidateRef = right.slice(refAt + 1);
      if (!isValidGitRef(candidateRef)) {
        return { ok: false, message: 'Invalid git ref after "@".' };
      }
      ref = candidateRef;
    }
    if (pathPart === '' || pathPart.startsWith('-')) {
      return { ok: false, message: 'Invalid SSH repository path.' };
    }
    const url = `${left}:${pathPart}`;
    return {
      ok: true,
      value: {
        raw,
        url,
        ...(ref === undefined ? {} : { ref }),
        ...(subdir === undefined ? {} : { subdir }),
        origin: isGithubUrl(url) ? 'github' : 'git',
      },
    };
  }

  // 3. GitHub shorthand: `owner/repo[@ref]`
  let repoPart = beforeHash;
  let ref: string | undefined;
  const atIdx = beforeHash.indexOf('@');
  if (atIdx !== -1) {
    repoPart = beforeHash.slice(0, atIdx);
    const candidateRef = beforeHash.slice(atIdx + 1);
    if (!isValidGitRef(candidateRef)) {
      return { ok: false, message: 'Invalid git ref after "@".' };
    }
    ref = candidateRef;
  }
  const slashParts = repoPart.split('/');
  if (slashParts.length !== 2) {
    return { ok: false, message: 'Enter GitHub shorthand as owner/repo or a full git URL.' };
  }
  const owner = slashParts[0]!;
  const repoRaw = slashParts[1]!;
  const repo = stripOneDotGit(repoRaw);
  if (!isSafeRepoSegment(owner) || !isSafeRepoSegment(repo)) {
    return { ok: false, message: 'Invalid GitHub owner or repository name.' };
  }
  const url = `https://github.com/${owner}/${repo}.git`;
  return {
    ok: true,
    value: {
      raw,
      url,
      ...(ref === undefined ? {} : { ref }),
      ...(subdir === undefined ? {} : { subdir }),
      origin: 'github',
    },
  };
}

export interface ParsedFrontmatter {
  name?: string;
  description: string;
  argumentHint?: string;
  userInvocable: boolean;
  whenToUse?: string;
  body: string;
}

function normalizeNewlines(text: string): string {
  const stripped = text.startsWith('\uFEFF') ? text.slice(1) : text;
  if (!stripped.includes('\r')) return stripped;
  let out = '';
  for (let i = 0; i < stripped.length; i += 1) {
    const ch = stripped.charAt(i);
    if (ch === '\r') {
      out += '\n';
      if (stripped.charAt(i + 1) === '\n') i += 1;
    } else {
      out += ch;
    }
  }
  return out;
}

function unquoteYamlScalar(raw: string): string {
  if (raw.length >= 2 && raw.startsWith('"') && raw.endsWith('"')) {
    const inner = raw.slice(1, -1);
    let out = '';
    for (let i = 0; i < inner.length; i += 1) {
      const ch = inner.charAt(i);
      if (ch === '\\' && i + 1 < inner.length) {
        const next = inner.charAt(i + 1);
        i += 1;
        if (next === 'n') out += '\n';
        else if (next === 'r') out += '\r';
        else if (next === 't') out += '\t';
        else if (next === '"' || next === '\\' || next === '/') out += next;
        else out += `\\${next}`;
      } else {
        out += ch;
      }
    }
    return out;
  }
  if (raw.length >= 2 && raw.startsWith("'") && raw.endsWith("'")) {
    const inner = raw.slice(1, -1);
    let out = '';
    for (let i = 0; i < inner.length; i += 1) {
      const ch = inner.charAt(i);
      if (ch === "'" && inner.charAt(i + 1) === "'") {
        out += "'";
        i += 1;
      } else {
        out += ch;
      }
    }
    return out;
  }
  // Strip unquoted trailing inline comment (` #...`)
  const commentIdx = raw.indexOf(' #');
  return (commentIdx === -1 ? raw : raw.slice(0, commentIdx)).trim();
}

function leadingSpaces(line: string): number {
  let n = 0;
  while (n < line.length && line.charCodeAt(n) === 0x20) n += 1;
  return n;
}

function isBlockIndicator(value: string): 'literal' | 'folded' | null {
  if (value === '|' || value === '|-' || value === '|+') return 'literal';
  if (value === '>' || value === '>-' || value === '>+') return 'folded';
  return null;
}

function foldBlockLines(lines: readonly string[]): string {
  const paragraphs: string[] = [];
  let current: string[] = [];
  for (const line of lines) {
    if (line.trim() === '') {
      if (current.length > 0) {
        paragraphs.push(current.join(' '));
        current = [];
      }
    } else {
      current.push(line.trim());
    }
  }
  if (current.length > 0) paragraphs.push(current.join(' '));
  return paragraphs.join('\n\n');
}

function extractFirstParagraph(body: string): string {
  const lines = body.split('\n');
  const collected: string[] = [];
  let inCodeFence = false;
  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (trimmed.startsWith('```') || trimmed.startsWith('~~~')) {
      inCodeFence = !inCodeFence;
      if (collected.length > 0) break;
      continue;
    }
    if (inCodeFence) continue;
    if (trimmed === '') {
      if (collected.length > 0) break;
      continue;
    }
    if (
      trimmed.startsWith('#') ||
      trimmed.startsWith('<!--') ||
      trimmed === '---' ||
      trimmed === '***' ||
      trimmed === '___'
    ) {
      if (collected.length > 0) break;
      continue;
    }
    collected.push(trimmed);
  }
  const text = collected.join(' ').trim();
  return text.length > 500 ? `${text.slice(0, 497)}...` : text;
}

/**
 * Hand-written YAML frontmatter parser matching `mlx-agent` `08-skills.md`:
 * extracts `name`, `description`, `argument-hint`, `user-invocable`, `when-to-use`,
 * `metadata.short-description`, and falls back to the first paragraph of the body for `description`.
 */
export function parseSkillFrontmatter(markdown: string): ParsedFrontmatter {
  const normalized = normalizeNewlines(markdown);
  const lines = normalized.split('\n');
  const fields = new Map<string, string>();
  const metadata = new Map<string, string>();
  let body = normalized;

  if (lines.length > 0 && lines[0]!.trimEnd() === '---') {
    let closeIdx = -1;
    for (let i = 1; i < lines.length; i += 1) {
      const trimmedEnd = lines[i]!.trimEnd();
      if (trimmedEnd === '---' || trimmedEnd === '...') {
        closeIdx = i;
        break;
      }
    }
    if (closeIdx !== -1) {
      const fmLines = lines.slice(1, closeIdx);
      body = lines.slice(closeIdx + 1).join('\n');

      let i = 0;
      while (i < fmLines.length) {
        const line = fmLines[i]!;
        const trimmed = line.trim();
        if (trimmed === '' || trimmed.startsWith('#')) {
          i += 1;
          continue;
        }
        // Only parse top-level keys (column 0)
        if (line.startsWith(' ') || line.startsWith('\t')) {
          i += 1;
          continue;
        }
        const colon = line.indexOf(':');
        if (colon === -1) {
          i += 1;
          continue;
        }
        const key = line.slice(0, colon).trim().toLowerCase();
        const rawValue = line.slice(colon + 1).trim();
        i += 1;

        const blockKind = isBlockIndicator(rawValue);
        if (blockKind !== null) {
          const blockLines: string[] = [];
          let blockIndent = -1;
          while (i < fmLines.length) {
            const nextLine = fmLines[i]!;
            if (nextLine.trim() === '') {
              blockLines.push('');
              i += 1;
              continue;
            }
            const indent = leadingSpaces(nextLine);
            if (indent === 0) break;
            if (blockIndent === -1) blockIndent = indent;
            blockLines.push(nextLine.slice(Math.min(blockIndent, indent)));
            i += 1;
          }
          // Trim trailing blank lines
          while (blockLines.length > 0 && blockLines[blockLines.length - 1]!.trim() === '') {
            blockLines.pop();
          }
          const value = blockKind === 'literal' ? blockLines.join('\n') : foldBlockLines(blockLines);
          fields.set(key, value.trim());
          continue;
        }

        if (rawValue === '') {
          // Nested map (e.g. `metadata:`) or indented plain scalar continuation
          const nested: string[] = [];
          while (i < fmLines.length) {
            const nextLine = fmLines[i]!;
            if (nextLine.trim() === '') {
              i += 1;
              continue;
            }
            if (!nextLine.startsWith(' ') && !nextLine.startsWith('\t')) break;
            nested.push(nextLine.trim());
            i += 1;
          }
          if (key === 'metadata') {
            for (const sub of nested) {
              if (sub.startsWith('#')) continue;
              const subColon = sub.indexOf(':');
              if (subColon === -1) continue;
              const subKey = sub.slice(0, subColon).trim().toLowerCase();
              const subVal = unquoteYamlScalar(sub.slice(subColon + 1).trim());
              if (subKey !== '' && subVal !== '') metadata.set(subKey, subVal);
            }
          } else if (nested.length > 0 && !nested[0]!.startsWith('- ')) {
            fields.set(key, unquoteYamlScalar(nested.join(' ')));
          }
          continue;
        }

        // Single-line scalar, possibly followed by indented plain-scalar continuation lines
        let value = unquoteYamlScalar(rawValue);
        const isQuoted =
          (rawValue.startsWith('"') && rawValue.endsWith('"')) || (rawValue.startsWith("'") && rawValue.endsWith("'"));
        if (!isQuoted) {
          const cont: string[] = [];
          while (i < fmLines.length) {
            const nextLine = fmLines[i]!;
            if (nextLine.trim() === '') break;
            if (!nextLine.startsWith(' ') && !nextLine.startsWith('\t')) break;
            const trimmedNext = nextLine.trim();
            if (trimmedNext.startsWith('- ') || trimmedNext.startsWith('#')) break;
            cont.push(trimmedNext);
            i += 1;
          }
          if (cont.length > 0) value = `${value} ${cont.join(' ')}`.trim();
        }
        fields.set(key, value);
      }
    }
  }

  const rawName = fields.get('name')?.trim();
  const rawDescription = fields.get('description')?.trim();
  const metaShortDesc = metadata.get('short-description')?.trim();
  const description =
    rawDescription !== undefined && rawDescription !== ''
      ? rawDescription
      : metaShortDesc !== undefined && metaShortDesc !== ''
        ? metaShortDesc
        : extractFirstParagraph(body);

  const rawHint = fields.get('argument-hint')?.trim();
  const rawUserInvocable = fields.get('user-invocable')?.trim().toLowerCase();
  const rawWhenToUse = fields.get('when-to-use')?.trim();

  return {
    ...(rawName !== undefined && rawName !== '' ? { name: rawName } : {}),
    description,
    ...(rawHint !== undefined && rawHint !== '' ? { argumentHint: rawHint } : {}),
    userInvocable: rawUserInvocable !== 'false',
    ...(rawWhenToUse !== undefined && rawWhenToUse !== '' ? { whenToUse: rawWhenToUse } : {}),
    body,
  };
}

export async function lstatOrNull(path: string): Promise<Stats | null> {
  try {
    return await lstat(path);
  } catch {
    return null;
  }
}

/**
 * Resolves a relative POSIX path below `rootDir`, calling `lstat` on EVERY segment so no symlink is ever traversed.
 * Throws `symlink-blocked` if any segment is a symlink; returns `null` if any segment is missing or not a directory.
 */
export async function resolveSafeChildDir(rootDir: string, relPosixPath: string): Promise<string | null> {
  const normalized = relPosixPath === '' ? '' : normalizeRelSubdir(relPosixPath, { allowDot: true });
  if (normalized === null) return null;
  if (normalized === '') {
    const st = await lstatOrNull(rootDir);
    if (st === null) return null;
    if (st.isSymbolicLink()) {
      throw new ApiError('E_BAD_REQUEST', 'Symbolic links are not allowed.', SKILL_REFUSAL_REASONS.symlinkBlocked);
    }
    return st.isDirectory() ? rootDir : null;
  }
  let current = rootDir;
  for (const segment of normalized.split('/')) {
    current = join(current, segment);
    const st = await lstatOrNull(current);
    if (st === null) return null;
    if (st.isSymbolicLink()) {
      throw new ApiError('E_BAD_REQUEST', 'Symbolic links are not allowed.', SKILL_REFUSAL_REASONS.symlinkBlocked);
    }
    if (!st.isDirectory()) return null;
  }
  return current;
}

async function readSafeRegularFile(rootDir: string, relSegments: readonly string[]): Promise<string | null> {
  let current = rootDir;
  for (let i = 0; i < relSegments.length; i += 1) {
    current = join(current, relSegments[i]!);
    const st = await lstatOrNull(current);
    if (st === null || st.isSymbolicLink()) return null;
    const isLast = i === relSegments.length - 1;
    if (isLast) {
      if (!st.isFile() || st.size > MAX_FILE_BYTES) return null;
      try {
        return await readFile(current, 'utf8');
      } catch {
        return null;
      }
    }
    if (!st.isDirectory()) return null;
  }
  return null;
}

function isNonEmptyDeclaration(value: unknown): boolean {
  if (value === null || value === undefined || value === false) return false;
  if (typeof value === 'string') return value.trim() !== '';
  if (Array.isArray(value)) return value.length > 0;
  if (typeof value === 'object') return Object.keys(value as Record<string, unknown>).length > 0;
  return Boolean(value);
}

/**
 * Inspects `rootDir` (never following symlinks) for `hooks/`, `hooks.json`, `.mcp.json`,
 * or plugin manifests declaring `hooks` or `mcpServers`.
 */
export async function detectHooksOrMcp(rootDir: string): Promise<string[]> {
  const found = new Set<string>();

  const hooksEntry = await lstatOrNull(join(rootDir, 'hooks'));
  if (hooksEntry !== null) {
    found.add(hooksEntry.isDirectory() ? 'hooks/' : 'hooks');
  }

  for (const file of ['hooks.json', '.mcp.json']) {
    if ((await lstatOrNull(join(rootDir, file))) !== null) {
      found.add(file);
    }
  }

  for (const dir of ['.grok-plugin', '.claude-plugin']) {
    const dirSt = await lstatOrNull(join(rootDir, dir));
    if (dirSt !== null && !dirSt.isSymbolicLink() && dirSt.isDirectory()) {
      if ((await lstatOrNull(join(rootDir, dir, 'hooks.json'))) !== null) {
        found.add(`${dir}/hooks.json`);
      }
      if ((await lstatOrNull(join(rootDir, dir, '.mcp.json'))) !== null) {
        found.add(`${dir}/.mcp.json`);
      }
    }
  }

  const manifests: readonly (readonly string[])[] = [
    ['plugin.json'],
    ['.grok-plugin', 'plugin.json'],
    ['.claude-plugin', 'plugin.json'],
  ];

  for (const segments of manifests) {
    const raw = await readSafeRegularFile(rootDir, segments);
    if (raw === null) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      continue;
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) continue;
    const obj = parsed as Record<string, unknown>;
    const label = segments.join('/');
    if (isNonEmptyDeclaration(obj.hooks)) {
      found.add(`${label} (hooks)`);
    }
    if (isNonEmptyDeclaration(obj.mcpServers) || isNonEmptyDeclaration(obj.mcp_servers)) {
      found.add(`${label} (mcpServers)`);
    }
  }

  return [...found].sort();
}

export interface DiscoveredSkillCandidate {
  dir: string;
  relDir: string;
  fallbackName: string;
  isRootSkill: boolean;
}

export interface DiscoverSkillsOptions {
  /** Explicit skill directories (e.g. Anthropic marketplace `source: "./"` + `skills: ["./skills/xlsx", ...]`). */
  explicitSkillDirs?: readonly string[];
  /** Fallback name if `rootDir/SKILL.md` omits `name` in frontmatter. */
  fallbackName?: string;
}

function isSafeEntryName(name: string): boolean {
  if (name === '' || name === '.' || name === '..' || name.length > 255) return false;
  if (name.includes('/') || name.includes('\\')) return false;
  return !hasControlChars(name);
}

/**
 * Discovers candidate skill directories below `rootDir` (never following symlinks):
 * 1. Explicit skill dirs when specified by a marketplace entry.
 * 2. Single skill at `rootDir/SKILL.md`.
 * 3. `rootDir/skills/<name>/SKILL.md` (rejects symlinks under `skills/`).
 * 4. Direct child directories `rootDir/<name>/SKILL.md`.
 */
export async function discoverSkillsInDir(
  rootDir: string,
  opts: DiscoverSkillsOptions = {},
): Promise<DiscoveredSkillCandidate[]> {
  const out: DiscoveredSkillCandidate[] = [];
  const seenDirs = new Set<string>();

  const pushCandidate = (candidate: DiscoveredSkillCandidate): void => {
    if (seenDirs.has(candidate.dir)) return;
    seenDirs.add(candidate.dir);
    out.push(candidate);
    if (out.length > MAX_SKILLS_PER_PLAN) {
      throw new ApiError(
        'E_BAD_REQUEST',
        `Source contains more than ${MAX_SKILLS_PER_PLAN} skills. Narrow the selection with #subdir.`,
        SKILL_REFUSAL_REASONS.tooLarge,
      );
    }
  };

  // 1. Explicit skill directories (Anthropic `source: "./" + skills: [...]`)
  if (opts.explicitSkillDirs !== undefined && opts.explicitSkillDirs.length > 0) {
    for (const rawRel of opts.explicitSkillDirs) {
      const rel = normalizeRelSubdir(rawRel);
      if (rel === null) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Invalid skill path in marketplace entry.',
          SKILL_REFUSAL_REASONS.invalidSource,
        );
      }
      const dir = await resolveSafeChildDir(rootDir, rel);
      if (dir === null) continue;
      const skillMd = await lstatOrNull(join(dir, 'SKILL.md'));
      if (skillMd === null) continue;
      if (skillMd.isSymbolicLink()) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Skills cannot contain symbolic links.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      if (skillMd.isFile()) {
        pushCandidate({ dir, relDir: rel, fallbackName: basename(dir), isRootSkill: false });
      }
    }
    return out;
  }

  // 2. Single skill at root (`rootDir/SKILL.md`)
  const rootSkillMd = await lstatOrNull(join(rootDir, 'SKILL.md'));
  if (rootSkillMd !== null) {
    if (rootSkillMd.isSymbolicLink()) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Skills cannot contain symbolic links.',
        SKILL_REFUSAL_REASONS.symlinkBlocked,
      );
    }
    if (rootSkillMd.isFile()) {
      pushCandidate({
        dir: rootDir,
        relDir: '.',
        fallbackName: opts.fallbackName ?? basename(rootDir),
        isRootSkill: true,
      });
      return out;
    }
  }

  // 3. `rootDir/skills/<name>/SKILL.md`
  const skillsSub = join(rootDir, 'skills');
  const skillsSt = await lstatOrNull(skillsSub);
  if (skillsSt !== null) {
    if (skillsSt.isSymbolicLink()) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Skills cannot contain symbolic links.',
        SKILL_REFUSAL_REASONS.symlinkBlocked,
      );
    }
    if (skillsSt.isDirectory()) {
      const entries = (await readdir(skillsSub)).sort();
      for (const name of entries) {
        if (name === '.DS_Store' || name.startsWith('.') || !isSafeEntryName(name)) continue;
        const child = join(skillsSub, name);
        const childSt = await lstatOrNull(child);
        if (childSt === null) continue;
        if (childSt.isSymbolicLink()) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'Skills cannot contain symbolic links.',
            SKILL_REFUSAL_REASONS.symlinkBlocked,
          );
        }
        if (!childSt.isDirectory()) continue;
        const skillMd = await lstatOrNull(join(child, 'SKILL.md'));
        if (skillMd === null) continue;
        if (skillMd.isSymbolicLink()) {
          throw new ApiError(
            'E_BAD_REQUEST',
            'Skills cannot contain symbolic links.',
            SKILL_REFUSAL_REASONS.symlinkBlocked,
          );
        }
        if (skillMd.isFile()) {
          pushCandidate({ dir: child, relDir: `skills/${name}`, fallbackName: name, isRootSkill: false });
        }
      }
    }
  }

  // 4. Direct child directories `rootDir/<name>/SKILL.md`
  const rootEntries = (await readdir(rootDir)).sort();
  for (const name of rootEntries) {
    if (name.startsWith('.') || SKIPPED_ROOT_CHILD_DIRS.has(name) || !isSafeEntryName(name)) continue;
    const child = join(rootDir, name);
    const childSt = await lstatOrNull(child);
    if (childSt === null || childSt.isSymbolicLink() || !childSt.isDirectory()) continue;
    const skillMd = await lstatOrNull(join(child, 'SKILL.md'));
    if (skillMd === null) continue;
    if (skillMd.isSymbolicLink()) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Skills cannot contain symbolic links.',
        SKILL_REFUSAL_REASONS.symlinkBlocked,
      );
    }
    if (skillMd.isFile()) {
      pushCandidate({ dir: child, relDir: name, fallbackName: name, isRootSkill: false });
    }
  }

  return out;
}

export function isScriptFile(relPosixPath: string, mode?: number): boolean {
  const slash = relPosixPath.indexOf('/');
  const firstSegment = slash === -1 ? '' : relPosixPath.slice(0, slash).toLowerCase();
  if (firstSegment === 'scripts') return true;
  const base = slash === -1 ? relPosixPath : relPosixPath.slice(relPosixPath.lastIndexOf('/') + 1);
  const dot = base.lastIndexOf('.');
  if (dot > 0) {
    const ext = base.slice(dot).toLowerCase();
    if (SCRIPT_EXTENSIONS.has(ext)) return true;
  }
  if (mode !== undefined && (mode & 0o111) !== 0) return true;
  return false;
}

export interface ScannedSkill {
  name: string;
  description: string;
  argumentHint?: string;
  userInvocable: boolean;
  whenToUse?: string;
  files: SkillFileInfo[];
  hashes: Record<string, string>;
  totalBytes: number;
  hasScripts: boolean;
  scriptFiles: string[];
  sourceDir: string;
  relDir: string;
  ignoreRootGit: boolean;
  skipPluginDescriptors: boolean;
}

export interface ScanSkillOptions {
  /** Skip a top-level `.git` directory when the skill lives at the root of a git checkout. */
  ignoreRootGit?: boolean;
  /** Skip top-level plugin/hook/MCP descriptors (`hooks/`, `.mcp.json`, etc.) when skill is at source root. */
  skipPluginDescriptors?: boolean;
  /** Throw `invalid-skill` when the resolved skill name is reserved (built-in or bundled). Default `false`. */
  rejectReserved?: boolean;
  relDir?: string;
  platform?: NodeJS.Platform;
}

/**
 * Recursively scans a single skill directory with `lstat` on every entry.
 * Rejects symlinks, FIFOs/sockets/devices, unsafe filenames, and files exceeding size/count caps.
 */
export async function scanSkillDirectory(
  dir: string,
  fallbackName: string,
  opts: ScanSkillOptions = {},
): Promise<ScannedSkill> {
  const rootSt = await lstatOrNull(dir);
  if (rootSt === null || rootSt.isSymbolicLink() || !rootSt.isDirectory()) {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Skill directory is missing or is a symbolic link.',
      SKILL_REFUSAL_REASONS.symlinkBlocked,
    );
  }

  const files: SkillFileInfo[] = [];
  const hashes: Record<string, string> = {};
  const scriptFiles: string[] = [];
  const platform = opts.platform ?? process.platform;
  let totalBytes = 0;
  let skillMdText: string | null = null;

  const walk = async (currentDir: string, prefix: string, depth: number): Promise<void> => {
    if (depth > MAX_WALK_DEPTH) {
      throw new ApiError('E_BAD_REQUEST', 'Skill directory nesting is too deep.', SKILL_REFUSAL_REASONS.tooLarge);
    }
    const entries = (await readdir(currentDir)).sort();
    for (const entryName of entries) {
      if (entryName === '.DS_Store') continue;
      if (prefix === '' && entryName === '.git' && opts.ignoreRootGit === true) continue;
      if (prefix === '' && opts.skipPluginDescriptors === true && PLUGIN_DESCRIPTOR_TOP_LEVEL.has(entryName)) {
        continue;
      }
      if (!isSafeEntryName(entryName)) {
        throw new ApiError('E_BAD_REQUEST', 'Skill contains an unsafe file name.', SKILL_REFUSAL_REASONS.invalidSkill);
      }
      const fullPath = join(currentDir, entryName);
      const relPath = prefix === '' ? entryName : `${prefix}/${entryName}`;
      const st = await lstatOrNull(fullPath);
      if (st === null) {
        throw new ApiError('E_BAD_REQUEST', 'Skill file disappeared during scan.', SKILL_REFUSAL_REASONS.invalidSkill);
      }
      if (st.isSymbolicLink()) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Skills cannot contain symbolic links.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      if (st.isDirectory()) {
        await walk(fullPath, relPath, depth + 1);
        continue;
      }
      if (!st.isFile()) {
        throw new ApiError(
          'E_BAD_REQUEST',
          'Skills cannot contain special files.',
          SKILL_REFUSAL_REASONS.symlinkBlocked,
        );
      }
      if (files.length + 1 > MAX_SKILL_FILES) {
        throw new ApiError(
          'E_BAD_REQUEST',
          `Skill exceeds the maximum of ${MAX_SKILL_FILES} files.`,
          SKILL_REFUSAL_REASONS.tooLarge,
        );
      }
      if (st.size > MAX_FILE_BYTES) {
        throw new ApiError(
          'E_BAD_REQUEST',
          `File "${relPath}" exceeds the ${Math.round(MAX_FILE_BYTES / 1024)} KiB file size limit.`,
          SKILL_REFUSAL_REASONS.tooLarge,
        );
      }
      if (totalBytes + st.size > MAX_SKILL_BYTES) {
        throw new ApiError(
          'E_BAD_REQUEST',
          `Skill exceeds the ${Math.round(MAX_SKILL_BYTES / (1024 * 1024))} MiB total size limit.`,
          SKILL_REFUSAL_REASONS.tooLarge,
        );
      }
      const data = await readFile(fullPath);
      if (data.length > MAX_FILE_BYTES || totalBytes + data.length > MAX_SKILL_BYTES) {
        throw new ApiError('E_BAD_REQUEST', 'Skill exceeds size limits.', SKILL_REFUSAL_REASONS.tooLarge);
      }
      totalBytes += data.length;
      hashes[relPath] = sha256Hex(data);
      const script = isScriptFile(relPath, st.mode);
      const executable = platform !== 'win32' && (st.mode & 0o100) !== 0;
      if (script) scriptFiles.push(relPath);
      files.push({ path: relPath, bytes: data.length, isScript: script, executable });
      if (relPath === 'SKILL.md') {
        skillMdText = data.toString('utf8');
      }
    }
  };

  await walk(dir, '', 0);

  if (skillMdText === null || (skillMdText as string).trim() === '') {
    throw new ApiError(
      'E_BAD_REQUEST',
      'Skill is missing a non-empty SKILL.md file.',
      SKILL_REFUSAL_REASONS.invalidSkill,
    );
  }

  const fm = parseSkillFrontmatter(skillMdText);
  const resolvedName = normalizeSkillName(fm.name ?? fallbackName);
  if (resolvedName === null || (opts.rejectReserved === true && isReservedSkillName(resolvedName))) {
    throw new ApiError(
      'E_BAD_REQUEST',
      `Skill name "${fm.name ?? fallbackName}" is invalid or reserved.`,
      SKILL_REFUSAL_REASONS.invalidSkill,
    );
  }

  files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  scriptFiles.sort();

  return {
    name: resolvedName,
    description: fm.description,
    ...(fm.argumentHint === undefined ? {} : { argumentHint: fm.argumentHint }),
    userInvocable: fm.userInvocable,
    ...(fm.whenToUse === undefined ? {} : { whenToUse: fm.whenToUse }),
    files,
    hashes,
    totalBytes,
    hasScripts: scriptFiles.length > 0,
    scriptFiles,
    sourceDir: dir,
    relDir: opts.relDir ?? '.',
    ignoreRootGit: opts.ignoreRootGit === true,
    skipPluginDescriptors: opts.skipPluginDescriptors === true,
  };
}

/** Returns sorted relative POSIX paths whose `executable` flag is true. */
export function executablesFromFiles(files: readonly SkillFileInfo[]): string[] {
  return [...new Set(files.filter((file) => file.executable === true).map((file) => file.path))].sort();
}

/**
 * Computes relative POSIX path → SHA-256 hex digest and sorted POSIX owner-executable paths for an installed
 * skill directory. Returns `null` if the directory is missing, contains a symlink/special file, or exceeds caps.
 */
export async function snapshotInstalledSkillDir(
  dir: string,
  platform: NodeJS.Platform = process.platform,
): Promise<SkillDirSnapshot | null> {
  const rootSt = await lstatOrNull(dir);
  if (rootSt === null || rootSt.isSymbolicLink() || !rootSt.isDirectory()) return null;

  const hashes: Record<string, string> = {};
  const executables: string[] = [];
  let fileCount = 0;
  let totalBytes = 0;

  const walk = async (currentDir: string, prefix: string, depth: number): Promise<boolean> => {
    if (depth > MAX_WALK_DEPTH) return false;
    let entries: string[];
    try {
      entries = (await readdir(currentDir)).sort();
    } catch {
      return false;
    }
    for (const entryName of entries) {
      if (entryName === '.DS_Store') continue;
      if (!isSafeEntryName(entryName)) return false;
      const fullPath = join(currentDir, entryName);
      const relPath = prefix === '' ? entryName : `${prefix}/${entryName}`;
      const st = await lstatOrNull(fullPath);
      if (st === null || st.isSymbolicLink()) return false;
      if (st.isDirectory()) {
        if (!(await walk(fullPath, relPath, depth + 1))) return false;
        continue;
      }
      if (!st.isFile()) return false;
      fileCount += 1;
      if (fileCount > MAX_SKILL_FILES * 4 || st.size > MAX_FILE_BYTES * 4) return false;
      totalBytes += st.size;
      if (totalBytes > MAX_SKILL_BYTES * 4) return false;
      try {
        const data = await readFile(fullPath);
        hashes[relPath] = sha256Hex(data);
        if (platform !== 'win32' && (st.mode & 0o100) !== 0) {
          executables.push(relPath);
        }
      } catch {
        return false;
      }
    }
    return true;
  };

  if (!(await walk(dir, '', 0))) return null;
  executables.sort();
  return { hashes, executables };
}

/**
 * Computes relative POSIX path → SHA-256 hex digest for an installed skill directory.
 * Returns `null` if the directory is missing, contains a symlink/special file, or exceeds safety caps.
 */
export async function hashInstalledSkillDir(dir: string): Promise<Record<string, string> | null> {
  const snapshot = await snapshotInstalledSkillDir(dir);
  return snapshot === null ? null : snapshot.hashes;
}

export function hashesEqual(a: Readonly<Record<string, string>>, b: Readonly<Record<string, string>>): boolean {
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) return false;
  for (const key of keysA) {
    if (a[key] !== b[key]) return false;
  }
  return true;
}

/**
 * Compares an on-disk `SkillDirSnapshot` against an expected snapshot or provenance record.
 * Checks SHA-256 file hashes everywhere and, on POSIX when `b.executables` is present, requires identical
 * sorted executable path sets so execute-bit-only edits (`chmod`) are detected.
 */
export function snapshotsEqual(
  a: SkillDirSnapshot,
  b: { hashes: Readonly<Record<string, string>>; executables?: readonly string[] },
  platform: NodeJS.Platform = process.platform,
): boolean {
  if (!hashesEqual(a.hashes, b.hashes)) return false;
  if (platform === 'win32' || b.executables === undefined) return true;
  const execA = [...new Set(a.executables)].sort();
  const execB = [...new Set(b.executables)].sort();
  if (execA.length !== execB.length) return false;
  for (let i = 0; i < execA.length; i += 1) {
    if (execA[i] !== execB[i]) return false;
  }
  return true;
}

/**
 * Lists files inside an existing skill directory for the Detail Drawer (non-mutating, never follows symlinks).
 */
export async function listSkillDirFiles(
  dir: string,
  platform: NodeJS.Platform = process.platform,
): Promise<SkillFileInfo[]> {
  const rootSt = await lstatOrNull(dir);
  if (rootSt === null || !rootSt.isDirectory()) return [];

  const files: SkillFileInfo[] = [];

  const walk = async (currentDir: string, prefix: string, depth: number): Promise<void> => {
    if (depth > MAX_WALK_DEPTH || files.length >= MAX_SKILL_FILES) return;
    let entries: string[];
    try {
      entries = (await readdir(currentDir)).sort();
    } catch {
      return;
    }
    for (const entryName of entries) {
      if (files.length >= MAX_SKILL_FILES) return;
      if (entryName === '.DS_Store' || (prefix === '' && entryName === '.git')) continue;
      if (!isSafeEntryName(entryName)) continue;
      const fullPath = join(currentDir, entryName);
      const relPath = prefix === '' ? entryName : `${prefix}/${entryName}`;
      const st = await lstatOrNull(fullPath);
      if (st === null || st.isSymbolicLink()) continue;
      if (st.isDirectory()) {
        await walk(fullPath, relPath, depth + 1);
      } else if (st.isFile()) {
        const executable = platform !== 'win32' && (st.mode & 0o100) !== 0;
        files.push({ path: relPath, bytes: st.size, isScript: isScriptFile(relPath, st.mode), executable });
      }
    }
  };

  await walk(dir, '', 0);
  files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return files;
}

/**
 * Reads `SKILL.md` for detail preview, capped at `MAX_DETAIL_MARKDOWN_BYTES` (64 KiB).
 * Never follows a symbolic link for `SKILL.md`.
 */
export async function readSkillMarkdownPreview(
  skillDir: string,
  maxBytes: number = MAX_DETAIL_MARKDOWN_BYTES,
): Promise<{ markdown: string; truncated: boolean }> {
  const skillMdPath = join(skillDir, 'SKILL.md');
  const st = await lstatOrNull(skillMdPath);
  if (st === null || st.isSymbolicLink() || !st.isFile()) {
    throw ApiError.notFound('SKILL.md not found for this skill.');
  }
  const fh = await open(skillMdPath, 'r');
  try {
    const readLen = Math.min(st.size, maxBytes + 1);
    const buf = Buffer.alloc(readLen);
    const { bytesRead } = await fh.read(buf, 0, readLen, 0);
    if (bytesRead <= maxBytes) {
      return { markdown: buf.subarray(0, bytesRead).toString('utf8'), truncated: false };
    }
    // Trim cleanly on UTF-8 codepoint boundary so we never split a multi-byte char.
    let cut = maxBytes;
    while (cut > 0 && (buf[cut]! & 0xc0) === 0x80) cut -= 1;
    return { markdown: buf.subarray(0, cut).toString('utf8'), truncated: true };
  } finally {
    await fh.close();
  }
}
