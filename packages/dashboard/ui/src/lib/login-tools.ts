/**
 * The agent's sign-in as the page reads it: the card's words, and the line each `mlx_logins` call leaves in the
 * thread. A call reaches `mlx_logins` in two shapes (through `use_tool`, or by its own name); both are read here. A
 * result is the one JSON line the server writes (`chat/logins/result-text.ts`), read with exactly its keys. Nothing here
 * holds a value: a result names the parts filled, never their text.
 */

import { CHAT, fill } from './chat-strings';
import type { LoginEnd, LoginInteraction } from './chat-types';
import { INTEGRATIONS } from './integrations-strings';
import type { TranscriptEntry } from './types';

export const LIST_LOGINS_TOOL = 'mlx_logins__list_logins';
export const FILL_LOGIN_TOOL = 'mlx_logins__fill_login';
const TOOLS: readonly string[] = [LIST_LOGINS_TOOL, FILL_LOGIN_TOOL];

/** A copy of the server's reasons (`chat/logins/broker-wire.ts`), pinned equal in the test. */
export type LoginReason =
  | 'login_not_for_this_site'
  | 'not_https'
  | 'denied'
  | 'not_answered'
  | 'agents_off'
  | 'not_in_book'
  | 'no_sign_in_page'
  | 'agent_tab_not_supported'
  | 'onepassword_refused'
  | 'not_in_1password'
  | 'page_changed'
  | 'password_in_address'
  | 'busy'
  | 'timed_out'
  | 'too_many_asks'
  | 'passkey_not_supported'
  | 'unavailable';

export type LoginFilledPart = 'username' | 'password' | 'one-time code';

const L = CHAT.login;
const REASONS: Readonly<Record<LoginReason, string>> = L.reasons;
const PARTS: readonly LoginFilledPart[] = ['username', 'password', 'one-time code'];

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

export type LoginCall = { kind: 'list'; site: string } | { kind: 'fill'; id: string };

export type LoginResult =
  | { kind: 'list'; count: number }
  | { kind: 'filled'; filled: LoginFilledPart[]; site: string; title: string }
  | { kind: 'failed'; reason: LoginReason };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseJson(text: string | undefined): unknown {
  if (text === undefined) return undefined;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

function exactKeys(value: Record<string, unknown>, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

/** A tool input: an object, or a JSON text of one the model wrote in its place. */
function inputFields(input: unknown): Record<string, unknown> | null {
  if (isRecord(input)) return input;
  if (typeof input !== 'string') return null;
  const parsed = parseJson(input);
  return isRecord(parsed) ? parsed : null;
}

function callOf(tool: string, raw: unknown): LoginCall | null {
  const input = inputFields(raw);
  if (input === null) return null;
  if (tool === LIST_LOGINS_TOOL) {
    return typeof input.site === 'string' && input.site.trim() !== ''
      ? { kind: 'list', site: input.site.trim() }
      : null;
  }
  return typeof input.id === 'string' && input.id.trim() !== '' ? { kind: 'fill', id: input.id.trim() } : null;
}

/** A sign-in call of either shape, or null (another tool, or an input that does not fit). */
export function parseLoginCall(name: string, input: string | undefined): LoginCall | null {
  const raw = parseJson(input);
  if (!isRecord(raw)) return null;
  if (name === 'use_tool') {
    if (raw.variant !== undefined && raw.variant !== 'UseTool') return null;
    const tool = raw.tool_name;
    return typeof tool === 'string' && TOOLS.includes(tool) ? callOf(tool, raw.tool_input) : null;
  }
  if (!TOOLS.includes(name)) return null;
  if (raw.variant !== undefined || raw.tool_name !== undefined || raw.tool_input !== undefined) {
    if (raw.variant !== undefined && raw.variant !== 'MCPTool') return null;
    if (raw.tool_name !== name) return null;
    return callOf(name, raw.tool_input);
  }
  return callOf(name, raw);
}

function isReason(value: unknown): value is LoginReason {
  return typeof value === 'string' && Object.hasOwn(REASONS, value);
}

function readFilled(value: unknown): LoginFilledPart[] | null {
  if (!Array.isArray(value) || value.length < 1 || value.length > PARTS.length) return null;
  const parts: LoginFilledPart[] = [];
  for (const part of value) {
    const known = PARTS.find((one) => one === part);
    if (known === undefined || parts.includes(known)) return null;
    parts.push(known);
  }
  return parts;
}

/** The result line of a call: a list's length, the parts filled, or the reason; null for any other text. */
export function parseLoginResult(call: LoginCall, text: string): LoginResult | null {
  const parsed = parseJson(text);
  if (call.kind === 'list' && Array.isArray(parsed)) return { kind: 'list', count: parsed.length };
  if (!isRecord(parsed)) return null;
  if (parsed.ok === false) {
    return exactKeys(parsed, ['ok', 'reason']) && isReason(parsed.reason)
      ? { kind: 'failed', reason: parsed.reason }
      : null;
  }
  if (call.kind !== 'fill' || parsed.ok !== true || !exactKeys(parsed, ['ok', 'filled', 'site', 'title'])) return null;
  const filled = readFilled(parsed.filled);
  if (filled === null || typeof parsed.site !== 'string' || typeof parsed.title !== 'string') return null;
  return { kind: 'filled', filled, site: parsed.site, title: parsed.title };
}

export interface LoginEntry {
  call: LoginCall;
  /** Null while there is no output, or when the output does not read as this call's result. */
  result: LoginResult | null;
}

const cache = new WeakMap<ToolEntry, LoginEntry | null>();

/** Cheap first look, so the turn loop does not parse every tool input on each stream event. */
function maybeLogin(entry: ToolEntry): boolean {
  if (TOOLS.includes(entry.name)) return true;
  return entry.name === 'use_tool' && entry.input !== undefined && entry.input.includes('mlx_logins__');
}

/** The call and its result for a tool entry, or null when it is not a sign-in call. Entries are immutable, so cached. */
export function loginCallOf(entry: ToolEntry): LoginEntry | null {
  if (!maybeLogin(entry)) return null;
  const known = cache.get(entry);
  if (known !== undefined) return known;
  const call = parseLoginCall(entry.name, entry.input);
  const value: LoginEntry | null =
    call === null ? null : { call, result: entry.output === undefined ? null : parseLoginResult(call, entry.output) };
  cache.set(entry, value);
  return value;
}

// ── thread lines ───────────────────────────────────────────────────────────────────────────────────────────────

export interface LoginLine {
  /** `list` or `fill`: the row's mark. */
  kind: LoginCall['kind'];
  text: string;
  status: 'running' | 'done' | 'failed';
  /** 1Password refused the fill with its SDK switch off: the row offers the guide. */
  linkOff?: true;
}

export interface LoginThread {
  lines: Map<ToolEntry, LoginLine>;
  /** Code steps whose seconds the line of the fill before them shows: they draw no row of their own. */
  merged: Set<ToolEntry>;
}

function settled(entry: ToolEntry): boolean {
  return entry.status === 'completed' || entry.status === 'failed';
}

function endOf(entry: ToolEntry): number {
  return entry.endTs ?? entry.ts;
}

/** How far a sign-in end may lie outside its call's own times and still be that call's: the clocks of two processes. */
const END_SLACK_MS = 1_000;

/**
 * Whether a {@link LoginEnd} names the fill `entry` of login `id`: the same login, ended inside the call's times. The
 * model's result is `onepassword_refused` either way; only the page learns the switch was off.
 */
function linkOffEnd(entry: ToolEntry, id: string, ends: readonly LoginEnd[]): boolean {
  const from = entry.ts - END_SLACK_MS;
  const to = endOf(entry) + END_SLACK_MS;
  return ends.some((end) => end.cause === 'link-off' && end.login === id && end.at >= from && end.at <= to);
}

function failedLine(kind: LoginCall['kind'], reason: LoginReason): LoginLine {
  return { kind, text: reason === 'denied' ? L.denied : fill(L.failed, { reason: REASONS[reason] }), status: 'failed' };
}

function listLine(call: Extract<LoginCall, { kind: 'list' }>, result: LoginResult | null, done: boolean): LoginLine {
  if (!done) return { kind: 'list', text: fill(L.looking, { site: call.site }), status: 'running' };
  if (result === null || result.kind === 'filled') return failedLine('list', 'unavailable');
  if (result.kind === 'failed') return failedLine('list', result.reason);
  const words = result.count === 0 ? L.foundNone : result.count === 1 ? L.foundOne : L.found;
  return { kind: 'list', text: fill(words, { n: result.count, site: call.site }), status: 'done' };
}

function isCodeStep(result: LoginResult | null): result is Extract<LoginResult, { kind: 'filled' }> {
  return result?.kind === 'filled' && result.filled.includes('one-time code') && !result.filled.includes('password');
}

/**
 * The line of every sign-in call of a turn, in its order. A fill's one-time code step, after a password fill of the
 * same login in the same turn, joins that line as "· code filled {s} s later" and draws no row of its own. A fill
 * refused with 1Password's SDK switch off (`ends`) names the switch.
 */
export function loginThread(entries: readonly TranscriptEntry[], ends: readonly LoginEnd[] = []): LoginThread {
  const lines = new Map<ToolEntry, LoginLine>();
  const merged = new Set<ToolEntry>();
  /** The password fill each login id had last, while its line has no code part yet. */
  const open = new Map<string, ToolEntry>();
  for (const entry of entries) {
    if (entry.kind !== 'tool') continue;
    const login = loginCallOf(entry);
    if (login === null) continue;
    const done = settled(entry);
    const { call, result } = login;
    if (call.kind === 'list') {
      lines.set(entry, listLine(call, result, done));
      continue;
    }
    if (!done) {
      lines.set(entry, { kind: 'fill', text: L.asking, status: 'running' });
      continue;
    }
    if (result === null || result.kind === 'list') {
      lines.set(entry, failedLine('fill', 'unavailable'));
      continue;
    }
    if (result.kind === 'failed') {
      const off = result.reason === 'onepassword_refused' && linkOffEnd(entry, call.id, ends);
      lines.set(
        entry,
        off
          ? { kind: 'fill', text: INTEGRATIONS.onePassword.linkOff, status: 'failed', linkOff: true }
          : failedLine('fill', result.reason),
      );
      continue;
    }
    const before = open.get(call.id);
    if (isCodeStep(result) && before !== undefined) {
      const line = lines.get(before)!;
      const s = Math.max(0, Math.round((endOf(entry) - endOf(before)) / 1000));
      lines.set(before, { ...line, text: `${line.text}${fill(L.codeLater, { s })}` });
      open.delete(call.id);
      merged.add(entry);
      continue;
    }
    const values = { site: result.site, title: result.title };
    if (isCodeStep(result)) {
      lines.set(entry, { kind: 'fill', text: fill(L.codeFilled, values), status: 'done' });
      continue;
    }
    lines.set(entry, { kind: 'fill', text: fill(L.signedIn, values), status: 'done' });
    open.set(call.id, entry);
  }
  return { lines, merged };
}

// ── the card ───────────────────────────────────────────────────────────────────────────────────────────────────

/** "Email, password, one-time code": what a fill writes, the username named an email when it has an `@`. */
export function loginPartsText(username: string | null, methods: LoginInteraction['methods']): string {
  const parts: string[] = [];
  if (username !== null && username !== '') parts.push(username.includes('@') ? L.parts.email : L.parts.username);
  if (methods.includes('password')) parts.push(L.parts.password);
  if (methods.includes('otp')) parts.push(L.parts.code);
  const text = parts.join(', ');
  return text === '' ? '' : text.charAt(0).toUpperCase() + text.slice(1);
}

export interface LoginCardModel {
  title: string;
  meta: string;
  quote: string | null;
  crossSite: string | null;
  letter: string;
  itemTitle: string;
  /** "{username} · {vault}", or the vault alone. */
  itemLine: string;
  parts: string;
  note: string;
  /** The window controls another computer: the card says where to answer, and offers no button. */
  remote: string | null;
}

function letterOf(title: string): string {
  for (const ch of title) if (ch.trim() !== '') return ch.toUpperCase();
  return '?';
}

/** The card's words. `remoteHost`: the name of the computer this window controls; undefined when it controls none. */
export function loginCardModel(interaction: LoginInteraction, remoteHost?: string | null): LoginCardModel {
  const { site, tab, quote, crossSite, title, username, vault, methods } = interaction;
  return {
    title: fill(L.title, { site }),
    meta: tab === null || tab.trim() === '' ? L.metaNoTab : fill(L.meta, { tab }),
    quote: quote === null || quote.trim() === '' ? null : fill(L.quote, { quote }),
    crossSite: crossSite === null ? null : fill(L.crossSite, { site, main: crossSite }),
    letter: letterOf(title),
    itemTitle: title,
    itemLine: username === null || username === '' ? vault : `${username} · ${vault}`,
    parts: loginPartsText(username, methods),
    note: L.note,
    remote:
      remoteHost === undefined
        ? null
        : fill(L.remote, { device: remoteHost === null || remoteHost.trim() === '' ? L.remoteDevice : remoteHost }),
  };
}

/** The asks route of a card. */
export function loginAnswerPath(conversationId: string, interactionId: string): string {
  return `/onepassword/asks/${encodeURIComponent(conversationId)}/${encodeURIComponent(interactionId)}`;
}
