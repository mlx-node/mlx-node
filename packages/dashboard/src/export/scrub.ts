/**
 * Redaction helpers shared by Export for debug: the app's secret needles, the home folder (`~`), the user name
 * (`<user>`) and the host name (`<host>`), and the word rules for secrets the app holds no needle for.
 */

import { hostname, userInfo } from 'node:os';

import { needleList, REDACTED, redactText } from '../chat/redact.js';

/** The names a scrub replaces: the home folder, the user name and the host name. */
export interface ScrubSystem {
  home: string;
  user: string | null;
  host: string | null;
}

/** This computer's names, with `home` as the home folder. */
export function hostNames(home: string): ScrubSystem {
  let user: string | null = null;
  try {
    user = userInfo().username;
  } catch {
    user = null;
  }
  let host: string | null = null;
  try {
    host = hostname();
  } catch {
    host = null;
  }
  return { home, user, host };
}

/** What one scrub replaces, in this order: needles, home, host name, user name. */
export interface Scrub {
  needles: readonly string[];
  homes: readonly string[];
  host: readonly string[];
  user: string | null;
}

export function scrubOf(system: ScrubSystem, needles: readonly string[]): Scrub {
  const homes: string[] = [];
  const home = trimEndSeparators(system.home);
  if (home.length > 1) {
    homes.push(home);
    const slashed = swapBackslashes(home);
    if (slashed !== home) homes.push(slashed);
  }
  const host: string[] = [];
  if (system.host !== null && system.host.length >= 2) {
    host.push(system.host);
    const dot = system.host.indexOf('.');
    if (dot >= 2) host.push(system.host.slice(0, dot));
  }
  return {
    needles: needleList(needles),
    homes,
    host,
    user: system.user !== null && system.user.length >= 2 ? system.user : null,
  };
}

function trimEndSeparators(path: string): string {
  let end = path.length;
  while (end > 1 && (path[end - 1] === '/' || path[end - 1] === '\\')) end -= 1;
  return path.slice(0, end);
}

function swapBackslashes(text: string): string {
  return text.split('\\').join('/');
}

function replaceAll(text: string, find: string, put: string): string {
  return find.length === 0 ? text : text.split(find).join(put);
}

export function isWordChar(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 65 && code <= 90) || (code >= 97 && code <= 122) || code === 95;
}

/** Every `word` in `text` with no letter, digit or `_` right before or after it, ASCII case ignored. */
export function replaceWord(text: string, word: string, put: string): string {
  if (word.length === 0 || text.length < word.length) return text;
  const lowerText = text.toLowerCase();
  const lowerWord = word.toLowerCase();
  if (lowerText.length !== text.length || lowerWord.length !== word.length) return text;
  let out = '';
  let from = 0;
  let at = lowerText.indexOf(lowerWord);
  while (at !== -1) {
    const before = at === 0 ? -1 : text.charCodeAt(at - 1);
    const after = at + word.length >= text.length ? -1 : text.charCodeAt(at + word.length);
    if (!isWordChar(before) && !isWordChar(after)) {
      out += text.slice(from, at) + put;
      from = at + word.length;
      at = lowerText.indexOf(lowerWord, from);
    } else {
      at = lowerText.indexOf(lowerWord, at + 1);
    }
  }
  return out + text.slice(from);
}

export function scrubText(text: string, scrub: Scrub): string {
  let out = redactText(text, scrub.needles);
  for (const home of scrub.homes) out = replaceAll(out, home, '~');
  for (const host of scrub.host) out = replaceWord(out, host, '<host>');
  if (scrub.user !== null) out = replaceWord(out, scrub.user, '<user>');
  return out;
}

/** Up to this many plain words between two path words are taken as one path with spaces in it. */
const PATH_GAP_WORDS = 4;

function hasSeparator(word: string): boolean {
  return word.includes('/') || word.includes('\\');
}

/** A word that starts a path: `/`, `\\`, `~`, `.`, a drive (`C:`) or a scheme (`https:`). */
function startsPath(word: string): boolean {
  const c = word[0];
  if (c === '/' || c === '\\' || c === '~' || c === '.') return true;
  const colon = word.indexOf(':');
  return colon > 0 && colon < 12 && (word[colon + 1] === '/' || word[colon + 1] === '\\');
}

/**
 * Every word that holds a `/` or a `\\` (a path or a url) becomes `<path>`. A path with spaces in it reads as a path
 * word, plain words, then a word with a separator that starts no path of its own: that run is one `<path>`.
 */
export function cutPaths(text: string): string {
  const words: string[] = [];
  let lastPath = -1;
  let word = '';
  const flush = (): void => {
    if (word.length === 0) return;
    if (hasSeparator(word)) {
      if (!startsPath(word) && lastPath !== -1 && words.length - lastPath - 1 <= PATH_GAP_WORDS) {
        words.length = lastPath + 1;
      } else {
        words.push('<path>');
        lastPath = words.length - 1;
      }
    } else {
      words.push(word);
    }
    word = '';
  };
  for (const ch of text) {
    const code = ch.charCodeAt(0);
    if (code <= 32 || code === 127) flush();
    else word += ch;
  }
  flush();
  return words.join(' ');
}

/** Prefixes of well-known token formats: GitHub, Hugging Face, OpenAI-style, xAI, GitLab, Slack, AWS, Google, npm, PyPI. */
const TOKEN_PREFIXES: readonly string[] = [
  'ghp_',
  'gho_',
  'ghu_',
  'ghs_',
  'ghr_',
  'github_pat_',
  'hf_',
  'sk-',
  'sk_',
  'xai-',
  'glpat-',
  'xoxb-',
  'xoxp-',
  'xapp-',
  'AKIA',
  'ASIA',
  'AIza',
  'ya29.',
  'npm_',
  'pypi-',
];
/** A key whose name ends in one of these holds a secret value (`api_key=…`, `"token": …`, `Authorization: …`). */
const SECRET_KEY_ENDS: readonly string[] = [
  'token',
  'secret',
  'password',
  'passwd',
  'apikey',
  'api_key',
  'api-key',
  'key',
  'credential',
  'credentials',
  'authorization',
  'cookie',
];
export const AUTH_SCHEMES: readonly string[] = ['bearer', 'basic'];
const WRAP_CHARS = '"\'`([{<';
const TAIL_CHARS = '"\'`)]}>,;.';

/** Where `word` is left once its quotes, brackets and trailing punctuation are taken off. */
export function coreRange(word: string): [number, number] {
  let start = 0;
  let end = word.length;
  while (start < end && WRAP_CHARS.includes(word[start]!)) start++;
  while (end > start && TAIL_CHARS.includes(word[end - 1]!)) end--;
  return [start, end];
}

export function stripWrap(word: string): string {
  const [start, end] = coreRange(word);
  return word.slice(start, end);
}

function isSecretKey(key: string): boolean {
  const lower = stripWrap(key).toLowerCase();
  return lower.length > 0 && SECRET_KEY_ENDS.some((end) => lower.endsWith(end));
}

/** A run of 20+ ASCII letters and digits that mixes both, or of 28+ letters in both cases: a token, a hash, a key. */
export function looksLikeToken(word: string): boolean {
  let run = 0;
  let digit = false;
  let upper = false;
  let lower = false;
  const done = (): boolean => run >= 20 && ((digit && (upper || lower)) || (run >= 28 && upper && lower));
  for (let i = 0; i <= word.length; i++) {
    const c = i < word.length ? word.charCodeAt(i) : -1;
    const isDigit = c >= 48 && c <= 57;
    const isUpper = c >= 65 && c <= 90;
    const isLower = c >= 97 && c <= 122;
    if (isDigit || isUpper || isLower) {
      run++;
      digit ||= isDigit;
      upper ||= isUpper;
      lower ||= isLower;
      continue;
    }
    if (done()) return true;
    run = 0;
    digit = upper = lower = false;
  }
  return false;
}

export function hasTokenPrefix(core: string): boolean {
  return TOKEN_PREFIXES.some((prefix) => core.length >= prefix.length + 8 && core.startsWith(prefix));
}

/**
 * Free text the app did not write (an agent's log message, a start failure, a config key): secrets the app holds no
 * needle for go too. A word with an `@` (an email, `user:password@host`) becomes `<email>`; a token-shaped word, the
 * value after `Bearer`/`Basic`, and the value of a key named like a secret become `[redacted]`.
 */
export function cutSecrets(text: string): string {
  const out: string[] = [];
  let redactNext = false;
  for (const word of text.split(' ')) {
    if (word.length === 0) continue;
    const core = stripWrap(word);
    if (AUTH_SCHEMES.includes(core.toLowerCase())) {
      out.push(word);
      redactNext = true;
      continue;
    }
    if (redactNext) {
      out.push(REDACTED);
      redactNext = false;
      continue;
    }
    const at = word.indexOf('@');
    if (at > 0 && at < word.length - 1) {
      out.push('<email>');
      continue;
    }
    if (hasTokenPrefix(core) || looksLikeToken(word)) {
      out.push(REDACTED);
      continue;
    }
    const fields = cutFields(word);
    out.push(fields.text);
    redactNext = fields.open;
  }
  return out.join(' ');
}

/** Characters between the fields of one word: `{"a":1,"token":"x"}`, `a=1&token=x`, `[k=v;token=x]`. */
export const FIELD_BREAKS = ',{}[];&';

/**
 * Every field of a word, not only the first: a field whose key is named like a secret keeps its key and loses its
 * value. `open`: the word ends in such a key with no value (`"token":`), so the next word is the value.
 */
function cutFields(word: string): { text: string; open: boolean } {
  let text = '';
  let open = false;
  let start = 0;
  for (let i = 0; i <= word.length; i++) {
    if (i < word.length && !FIELD_BREAKS.includes(word[i]!)) continue;
    const field = word.slice(start, i);
    let sep = -1;
    for (let j = 1; j < field.length; j++) {
      if (field[j] === '=' || field[j] === ':') {
        sep = j;
        break;
      }
    }
    open = false;
    if (sep !== -1 && isSecretKey(field.slice(0, sep))) {
      if (stripWrap(field.slice(sep + 1)).length === 0) {
        text += field;
        open = i === word.length;
      } else {
        text += `${field.slice(0, sep + 1)}${REDACTED}`;
      }
    } else {
      text += field;
    }
    if (i < word.length) text += word[i];
    start = i + 1;
  }
  return { text, open };
}
