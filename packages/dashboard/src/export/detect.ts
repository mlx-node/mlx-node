/**
 * What Export for debug finds in one text, as spans: the app's own secrets (needles) first, then the rules (token
 * shapes, secret-named fields, emails, credentials in urls, the home folder, the user and host names, private paths)
 * and the exact texts the agent's check named. Plain scans, no regular expressions.
 */

import { AUTH_SCHEMES, coreRange, FIELD_BREAKS, hasTokenPrefix, isWordChar, looksLikeToken } from './scrub.js';

/** Kinds a rule finds. */
export type RuleKind = 'token' | 'secret_field' | 'email' | 'url_credentials' | 'home' | 'user' | 'host' | 'path';
/** Kinds the agent's check names. */
export type AgentKind = 'name' | 'codename' | 'hostname' | 'code' | 'other';
/** `secret`: a key or token the app holds. Always redacted. */
export type FindingKind = 'secret' | RuleKind | AgentKind;

export const RULE_KINDS: readonly RuleKind[] = [
  'token',
  'secret_field',
  'email',
  'url_credentials',
  'home',
  'user',
  'host',
  'path',
];
export const AGENT_KINDS: readonly AgentKind[] = ['name', 'codename', 'hostname', 'code', 'other'];

export interface Span {
  start: number;
  end: number;
  kind: FindingKind;
  value: string;
  /** A token after an auth scheme (`Bearer x`) or with a known key prefix (`ghp_`, `sk-`). */
  credential?: boolean;
}

/** Where a credential sits: a secret field, a login in a link, an auth header, a known key prefix. */
export function isCredentialSpan(span: Span): boolean {
  return span.kind === 'secret_field' || span.kind === 'url_credentials' || span.credential === true;
}

/** What the rules look for besides the shapes: the home folder (each spelling), the user and host names. */
export interface RuleNames {
  homes: readonly string[];
  user: string | null;
  hosts: readonly string[];
}

/** Every place of each needle (longest first), never two overlapping. */
export function needleSpans(text: string, needles: readonly string[]): Span[] {
  const spans: Span[] = [];
  for (const needle of needles) {
    if (needle.length === 0) continue;
    let at = text.indexOf(needle);
    while (at !== -1) {
      spans.push({ start: at, end: at + needle.length, kind: 'secret', value: needle });
      at = text.indexOf(needle, at + needle.length);
    }
  }
  return disjoint(spans);
}

/** The spans left when an earlier (then longer) one wins every overlap. */
export function disjoint(spans: readonly Span[]): Span[] {
  const sorted = [...spans].sort((a, b) => a.start - b.start || b.end - a.end);
  const out: Span[] = [];
  let end = -1;
  for (const span of sorted) {
    if (span.start < end) continue;
    out.push(span);
    end = span.end;
  }
  return out;
}

function isAlnum(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
}

function isSpaceCode(code: number): boolean {
  return code <= 32 || code === 127;
}

/** A key named like a secret: `token`, `api_key`, `client-secret`, `password`, `Authorization`, `cookie`, … */
export function isSecretName(key: string): boolean {
  const [from, to] = coreRange(key);
  let lower = '';
  for (let i = from; i < to; i++) {
    const ch = key[i]!;
    if (ch !== '-' && ch !== '_') lower += ch.toLowerCase();
  }
  if (lower.length === 0) return false;
  return SECRET_NAME_ENDS.some((end) => lower.endsWith(end));
}

const SECRET_NAME_ENDS: readonly string[] = [
  'token',
  'secret',
  'password',
  'passwd',
  'apikey',
  'credential',
  'credentials',
  'authorization',
  'cookie',
  'privatekey',
  'secretkey',
  'accesskey',
  'sessionkey',
];

/** Values a secret-named field holds that are no secret: flags, an empty mark, a placeholder, an env reference. */
export function plainFieldValue(value: string): boolean {
  if (value.length < 4) return true;
  const lower = value.toLowerCase();
  if (['true', 'false', 'null', 'none', 'undefined', 'redacted', '[redacted]', '****'].includes(lower)) return true;
  if (value.startsWith('$') || value.startsWith('<') || value.startsWith('[')) return true;
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code !== 42 && code !== 46) return false;
  }
  return true;
}

/** Folders whose paths name people, volumes or projects. System paths (`/usr`, `/opt`, `/tmp`, `/var`) stay. */
const PRIVATE_ROOTS: readonly string[] = ['Users', 'Volumes', 'home', 'mnt', 'media', 'srv', 'workspace', 'Network'];
const SHARED_FOLDERS: readonly string[] = ['/Users/Shared'];

function privatePath(core: string, homes: readonly string[]): boolean {
  if (core.length < 3 || core[0] !== '/' || !isWordChar(core.charCodeAt(1))) return false;
  const slash = core.indexOf('/', 1);
  const root = slash === -1 ? core.slice(1) : core.slice(1, slash);
  if (!PRIVATE_ROOTS.includes(root) || slash === -1 || slash === core.length - 1) return false;
  if (SHARED_FOLDERS.some((shared) => core === shared || core.startsWith(`${shared}/`))) return false;
  return !homes.some((home) => core === home || core.startsWith(`${home}/`));
}

function isLocalChar(code: number): boolean {
  return isAlnum(code) || code === 46 || code === 95 || code === 37 || code === 43 || code === 45;
}

function isDomainChar(code: number): boolean {
  return isAlnum(code) || code === 46 || code === 45;
}

/** The email around the `@` at `at` of `word`: `[start, end)`, or null when the two sides do not read as one. */
function emailAround(word: string, at: number): [number, number] | null {
  let start = at;
  while (start > 0 && isLocalChar(word.charCodeAt(start - 1))) start--;
  let end = at + 1;
  while (end < word.length && isDomainChar(word.charCodeAt(end))) end++;
  while (end > at + 1 && (word[end - 1] === '.' || word[end - 1] === '-')) end--;
  if (start === at || word[start] === '.') return null;
  const domain = word.slice(at + 1, end);
  const dot = domain.lastIndexOf('.');
  if (dot < 1) return null;
  const tld = domain.slice(dot + 1);
  if (tld.length < 2) return null;
  for (let i = 0; i < tld.length; i++) {
    const code = tld.charCodeAt(i);
    if (!((code >= 65 && code <= 90) || (code >= 97 && code <= 122))) return null;
  }
  return [start, end];
}

/** A token with a known prefix (`ghp_`, `hf_`, `sk-`, …) and at least 16 letters and digits after it that mix. */
function prefixedToken(run: string): boolean {
  if (!hasTokenPrefix(run)) return false;
  let count = 0;
  let digit = false;
  let upper = false;
  let lower = false;
  for (let i = 0; i < run.length; i++) {
    const code = run.charCodeAt(i);
    if (!isAlnum(code)) continue;
    count++;
    digit ||= code >= 48 && code <= 57;
    upper ||= code >= 65 && code <= 90;
    lower ||= code >= 97 && code <= 122;
  }
  return count >= 18 && (digit || (upper && lower));
}

function isRunChar(code: number): boolean {
  return isAlnum(code) || code === 95 || code === 45;
}

function isHexCode(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 65 && code <= 70) || (code >= 97 && code <= 102);
}

/** Every place of `word` with no letter, digit or `_` right before or after it, ASCII case ignored. */
export function wordSpans(text: string, word: string, kind: FindingKind): Span[] {
  const spans: Span[] = [];
  if (word.length === 0 || text.length < word.length) return spans;
  const lowerText = text.toLowerCase();
  const lowerWord = word.toLowerCase();
  if (lowerText.length !== text.length || lowerWord.length !== word.length) return spans;
  let at = lowerText.indexOf(lowerWord);
  while (at !== -1) {
    const before = at === 0 ? -1 : text.charCodeAt(at - 1);
    const after = at + word.length >= text.length ? -1 : text.charCodeAt(at + word.length);
    if (!isWordChar(before) && !isWordChar(after)) {
      spans.push({ start: at, end: at + word.length, kind, value: word });
      at = lowerText.indexOf(lowerWord, at + word.length);
    } else {
      at = lowerText.indexOf(lowerWord, at + 1);
    }
  }
  return spans;
}

/** Every place of each home folder that ends there or goes on with a separator. */
function homeSpans(text: string, homes: readonly string[]): Span[] {
  const spans: Span[] = [];
  for (const home of homes) {
    let at = text.indexOf(home);
    while (at !== -1) {
      const next = text[at + home.length];
      if (next === undefined || next === '/' || next === '\\' || !isWordChar(next.charCodeAt(0))) {
        if (next !== '-' && next !== '.') spans.push({ start: at, end: at + home.length, kind: 'home', value: home });
      }
      at = text.indexOf(home, at + home.length);
    }
  }
  return spans;
}

export interface RuleOptions {
  /** Token shapes and secret-named fields. Off for an id field (`toolCallId`), whose value is the app's own id. */
  shapes: boolean;
}

/** The rules' spans in `text`; they may overlap. */
export function ruleSpans(text: string, names: RuleNames, options: RuleOptions): Span[] {
  const spans: Span[] = [...homeSpans(text, names.homes)];
  if (names.user !== null) spans.push(...wordSpans(text, names.user, 'user'));
  // The short host name is inside the full one: one finding per place.
  spans.push(...disjoint(names.hosts.flatMap((host) => wordSpans(text, host, 'host'))));
  let next: 'token' | 'secret_field' | null = null;
  let i = 0;
  while (i < text.length) {
    while (i < text.length && isSpaceCode(text.charCodeAt(i))) i++;
    if (i >= text.length) break;
    const start = i;
    while (i < text.length && !isSpaceCode(text.charCodeAt(i))) i++;
    const word = text.slice(start, i);
    const [cs, ce] = coreRange(word);
    const core = word.slice(cs, ce);
    const base = start + cs;
    if (next !== null) {
      if (AUTH_SCHEMES.includes(core.toLowerCase())) {
        next = 'token';
        continue;
      }
      if (options.shapes && !plainFieldValue(core)) {
        spans.push({ start: base, end: base + core.length, kind: next, value: core, credential: true });
      }
      next = null;
      continue;
    }
    if (core.length === 0) continue;
    if (AUTH_SCHEMES.includes(core.toLowerCase())) {
      next = 'token';
      continue;
    }
    next = wordRules(core, base, names, options, spans);
  }
  return spans;
}

/** The rules of one word; returns what the next word is when this one ends in an open secret field. */
function wordRules(
  core: string,
  base: number,
  names: RuleNames,
  options: RuleOptions,
  spans: Span[],
): 'secret_field' | null {
  const scheme = core.indexOf('://');
  let credentials = false;
  if (scheme > 0) {
    const at = core.indexOf('@', scheme + 3);
    const slash = core.indexOf('/', scheme + 3);
    if (at > scheme + 3 && (slash === -1 || at < slash)) {
      credentials = true;
      spans.push({
        start: base + scheme + 3,
        end: base + at,
        kind: 'url_credentials',
        value: core.slice(scheme + 3, at),
      });
    }
  }
  if (!credentials) {
    let at = core.indexOf('@');
    while (at !== -1) {
      const email = at > 0 ? emailAround(core, at) : null;
      if (email !== null) {
        spans.push({
          start: base + email[0],
          end: base + email[1],
          kind: 'email',
          value: core.slice(email[0], email[1]),
        });
        at = core.indexOf('@', email[1]);
      } else {
        at = core.indexOf('@', at + 1);
      }
    }
  }
  if (privatePath(core, names.homes)) spans.push({ start: base, end: base + core.length, kind: 'path', value: core });
  if (!options.shapes) return null;
  let r = 0;
  while (r < core.length) {
    while (r < core.length && !isRunChar(core.charCodeAt(r))) r++;
    // `%2F` of an encoded path (a Work session's folder name) is a separator, not the start of a run.
    if (r >= 1 && core[r - 1] === '%' && isHexCode(core.charCodeAt(r)) && isHexCode(core.charCodeAt(r + 1))) r += 2;
    const from = r;
    while (r < core.length && isRunChar(core.charCodeAt(r))) r++;
    if (r > from) {
      const run = core.slice(from, r);
      const prefixed = prefixedToken(run);
      if (prefixed || looksLikeToken(run)) {
        spans.push({
          start: base + from,
          end: base + r,
          kind: 'token',
          value: run,
          ...(prefixed ? { credential: true } : {}),
        });
      }
    }
  }
  return fieldRules(core, base, spans);
}

/** `a=1&token=x`, `{"api_key":"k"}`: the value of every field named like a secret. */
function fieldRules(core: string, base: number, spans: Span[]): 'secret_field' | null {
  let open = false;
  let start = 0;
  for (let i = 0; i <= core.length; i++) {
    if (i < core.length && !FIELD_BREAKS.includes(core[i]!)) continue;
    const field = core.slice(start, i);
    let sep = -1;
    for (let j = 1; j < field.length; j++) {
      if (field[j] === '=' || field[j] === ':') {
        sep = j;
        break;
      }
    }
    open = false;
    if (sep !== -1 && field[sep + 1] !== '/' && isSecretName(field.slice(0, sep))) {
      const rest = field.slice(sep + 1);
      const [vs, ve] = coreRange(rest);
      const value = rest.slice(vs, ve);
      if (value.length === 0) open = i === core.length;
      else if (!plainFieldValue(value)) {
        const at = base + start + sep + 1 + vs;
        spans.push({ start: at, end: at + value.length, kind: 'secret_field', value });
      }
    }
    start = i + 1;
  }
  return open ? 'secret_field' : null;
}

/** Every place of each exact text the agent's check named. */
export function extraSpans(text: string, extras: readonly { text: string; kind: AgentKind }[]): Span[] {
  const spans: Span[] = [];
  for (const extra of extras) {
    if (extra.text.length === 0) continue;
    let at = text.indexOf(extra.text);
    while (at !== -1) {
      spans.push({ start: at, end: at + extra.text.length, kind: extra.kind, value: extra.text });
      at = text.indexOf(extra.text, at + extra.text.length);
    }
  }
  return spans;
}
