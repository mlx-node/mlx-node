/**
 * The wire between `mlx_logins` and the Portato host that answers it: one connection per tool call to a local socket
 * (a Unix domain socket in a 0700 folder, a named pipe on Windows), one JSON line each way. The request names the
 * session's key and one tool with its arguments, which are ids and a site only; the reply is the tool's answer, which
 * holds book ids, titles, usernames, a host, `ok` or a reason, and the names of the parts filled, never a value. Both
 * sides read every line with exactly its keys. The only import is a type: both sides use this file.
 */

import type { FilledPart } from '../../onepassword/peek-types.js';

/** A request line is at most this many bytes, newline included; a longer one ends the connection. */
export const LOGINS_REQUEST_MAX = 4 * 1024;
/** A reply line is at most this many bytes, newline included; a longer list is cut from its end to fit. */
export const LOGINS_REPLY_MAX = 16 * 1024;
/** The host gives a request this long to arrive whole. */
export const REQUEST_ARRIVE_MS = 5_000;
/** The host's whole budget for one `list_logins`. */
export const LIST_BUDGET_MS = 10_000;
/** The host's whole budget for one `fill_login`: the card waits at most 4 minutes, 1Password at most 2, then the frame. */
export const FILL_BUDGET_MS = 7 * 60_000;
/** The client gives up a little after the host would. */
export const CLIENT_WAIT_MS = FILL_BUDGET_MS + 30_000;
/** A session key: 32 random bytes as 64 lowercase hex characters. */
export const KEY_HEX_CHARS = 64;
/** A site as the model wrote it: a host or an origin. */
export const SITE_MAX_CHARS = 300;
/** The model's reason for a fill, quoted on the card. */
export const REASON_MAX_CHARS = 200;
/** A title or username, as the Password book keeps it. */
export const LOGIN_TEXT_MAX = 256;
/** The host a fill names. */
export const LOGIN_SITE_MAX = 255;

export type LoginsRequest =
  | { tool: 'list_logins'; site: string }
  | { tool: 'fill_login'; id: string; reason: string | null };

export type LoginReason =
  | 'login_not_for_this_site'
  | 'not_https'
  | 'denied'
  | 'not_answered'
  | 'agents_off'
  | 'not_in_book'
  | 'no_sign_in_page'
  | 'onepassword_refused'
  | 'not_in_1password'
  | 'page_changed'
  | 'password_in_address'
  | 'busy'
  | 'timed_out'
  | 'too_many_asks'
  | 'passkey_not_supported'
  | 'agent_tab_not_supported'
  | 'unavailable';

export const LOGIN_REASONS: readonly LoginReason[] = [
  'login_not_for_this_site',
  'not_https',
  'denied',
  'not_answered',
  'agents_off',
  'not_in_book',
  'no_sign_in_page',
  'onepassword_refused',
  'not_in_1password',
  'page_changed',
  'password_in_address',
  'busy',
  'timed_out',
  'too_many_asks',
  'passkey_not_supported',
  'agent_tab_not_supported',
  'unavailable',
];

export type ListLoginsResult = Array<{ id: string; title: string; username: string | null }>;
export type LoginsFailure = { ok: false; reason: LoginReason };
export type FillLoginResult = { ok: true; filled: FilledPart[]; site: string; title: string } | LoginsFailure;
/** What `list_logins` answers: the logins, or why it could not look. */
export type ListLoginsAnswer = ListLoginsResult | LoginsFailure;
export type LoginsAnswer = ListLoginsAnswer | FillLoginResult;

export interface LoginsAsk {
  v: 1;
  key: string;
  request: LoginsRequest;
}

export function loginsFailure(reason: LoginReason): LoginsFailure {
  return { ok: false, reason };
}

type Fields = Record<string, unknown>;

function plain(value: unknown): Fields | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null ? (value as Fields) : null;
}

function exactKeys(value: Fields, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((k) => Object.hasOwn(value, k));
}

function isText(value: unknown, min: number, max: number): value is string {
  return typeof value === 'string' && value.length >= min && value.length <= max;
}

export function isKeyText(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== KEY_HEX_CHARS) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
  }
  return true;
}

/** A Password book id: `pb_` and 8 lowercase hex digits. */
export function isLoginId(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== 11 || !value.startsWith('pb_')) return false;
  for (let i = 3; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
  }
  return true;
}

export function isLoginReason(value: unknown): value is LoginReason {
  return typeof value === 'string' && (LOGIN_REASONS as readonly string[]).includes(value);
}

/** The request line a client writes. */
export function askLine(key: string, request: LoginsRequest): string {
  const ask: LoginsAsk = { v: 1, key, request };
  return `${JSON.stringify(ask)}\n`;
}

/** A request line as the host takes it: its key and one tool with exactly its arguments; null for anything else. */
export function parseLoginsAsk(line: string): { key: string; request: LoginsRequest } | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return null;
  }
  const ask = plain(parsed);
  if (ask === null || !exactKeys(ask, ['v', 'key', 'request']) || ask.v !== 1 || !isKeyText(ask.key)) return null;
  const r = plain(ask.request);
  if (r === null) return null;
  if (r.tool === 'list_logins' && exactKeys(r, ['tool', 'site'])) {
    if (!isText(r.site, 1, SITE_MAX_CHARS) || r.site.trim() !== r.site) return null;
    return { key: ask.key, request: { tool: 'list_logins', site: r.site } };
  }
  if (r.tool === 'fill_login' && exactKeys(r, ['tool', 'id', 'reason'])) {
    if (!isLoginId(r.id)) return null;
    if (r.reason !== null && !isText(r.reason, 1, REASON_MAX_CHARS)) return null;
    return { key: ask.key, request: { tool: 'fill_login', id: r.id, reason: r.reason } };
  }
  return null;
}

/** The answer with only the keys its shape has: whatever else an object carries never reaches the line. */
function only(answer: LoginsAnswer): LoginsAnswer {
  if (Array.isArray(answer)) return answer.map(({ id, title, username }) => ({ id, title, username }));
  if (!answer.ok) return { ok: false, reason: answer.reason };
  return { ok: true, filled: [...answer.filled], site: answer.site, title: answer.title };
}

function line(answer: LoginsAnswer): string {
  return `${JSON.stringify({ answer })}\n`;
}

/**
 * The reply line the host writes, with only the keys of the answer's shape. A list too long for
 * {@link LOGINS_REPLY_MAX} loses entries from its end; any other answer that does not fit becomes `unavailable`.
 */
export function replyLine(answer: LoginsAnswer): string {
  const kept = only(answer);
  let text = line(kept);
  if (Buffer.byteLength(text) <= LOGINS_REPLY_MAX) return text;
  if (Array.isArray(kept)) {
    for (let n = kept.length - 1; n >= 0; n--) {
      text = line(kept.slice(0, n));
      if (Buffer.byteLength(text) <= LOGINS_REPLY_MAX) return text;
    }
  }
  return line(loginsFailure('unavailable'));
}

const FILLED_PARTS: readonly FilledPart[] = ['username', 'password', 'one-time code'];

function readFailure(value: Fields): LoginsFailure | null {
  if (!exactKeys(value, ['ok', 'reason']) || value.ok !== false || !isLoginReason(value.reason)) return null;
  return { ok: false, reason: value.reason };
}

function readList(value: unknown[]): ListLoginsResult | null {
  const out: ListLoginsResult = [];
  for (const entry of value) {
    const e = plain(entry);
    if (e === null || !exactKeys(e, ['id', 'title', 'username'])) return null;
    if (!isLoginId(e.id) || out.some((kept) => kept.id === e.id) || !isText(e.title, 0, LOGIN_TEXT_MAX)) return null;
    if (e.username !== null && !isText(e.username, 0, LOGIN_TEXT_MAX)) return null;
    out.push({ id: e.id, title: e.title, username: e.username });
  }
  return out;
}

function readFilled(value: unknown): FilledPart[] | null {
  if (!Array.isArray(value) || value.length < 1 || value.length > FILLED_PARTS.length) return null;
  const parts: FilledPart[] = [];
  for (const part of value) {
    const known = FILLED_PARTS.find((p) => p === part);
    if (known === undefined || parts.includes(known)) return null;
    parts.push(known);
  }
  return parts;
}

/** The answer of a reply line for the tool asked, or null for anything else. */
export function readReplyLine(text: string, tool: LoginsRequest['tool']): LoginsAnswer | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return null;
  }
  const reply = plain(parsed);
  if (reply === null || !exactKeys(reply, ['answer'])) return null;
  if (tool === 'list_logins' && Array.isArray(reply.answer)) return readList(reply.answer);
  const answer = plain(reply.answer);
  if (answer === null) return null;
  if (answer.ok === false) return readFailure(answer);
  if (tool !== 'fill_login' || answer.ok !== true || !exactKeys(answer, ['ok', 'filled', 'site', 'title'])) return null;
  const filled = readFilled(answer.filled);
  if (filled === null || !isText(answer.site, 1, LOGIN_SITE_MAX) || !isText(answer.title, 0, LOGIN_TEXT_MAX)) {
    return null;
  }
  return { ok: true, filled, site: answer.site, title: answer.title };
}
