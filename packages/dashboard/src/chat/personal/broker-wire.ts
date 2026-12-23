/**
 * The wire between `mlx_personal` and the Portato host: one connection per tool call to a local socket (a Unix domain
 * socket in a 0700 folder, a named pipe on Windows), one JSON line each way. The request names the session's key, one
 * tool and its arguments; the reply is the text of the result. What the key may call and what it reaches is decided by
 * the host alone.
 */

import type { PersonalArgs } from './args.js';

/** A request line is at most this many bytes, newline included; a longer one ends the connection. */
export const PERSONAL_REQUEST_MAX = 64 * 1024;
/** A reply line is at most this many bytes, newline included. */
export const PERSONAL_REPLY_MAX = 128 * 1024;
/** The most bytes of one result: the agent cuts a longer one off in the middle. */
export const RESULT_MAX_BYTES = 16_000;
/** The host gives a request this long to arrive whole. */
export const REQUEST_ARRIVE_MS = 5_000;
/** The host's whole budget for one call: every tool works on the app's own records. */
export const HOST_BUDGET_MS = 10_000;
/** The client gives up a little after the host would. */
export const CLIENT_WAIT_MS = 15_000;
/** A session key: 32 random bytes as 64 lowercase hex characters. */
export const KEY_HEX_CHARS = 64;

const TOOL_NAME_MAX = 64;
const ARGS_MAX = 24;

export interface PersonalAsk {
  key: string;
  tool: string;
  args: PersonalArgs;
}

type Fields = Record<string, unknown>;

function plain(value: unknown): Fields | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? (value as Fields) : null;
}

function exactKeys(value: Fields, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

function parsed(line: string): Fields | null {
  try {
    return plain(JSON.parse(line));
  } catch {
    return null;
  }
}

export function isKeyText(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== KEY_HEX_CHARS) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
  }
  return true;
}

/** The request line a client writes. */
export function askLine(ask: PersonalAsk): string {
  return `${JSON.stringify({ v: 1, key: ask.key, tool: ask.tool, args: ask.args })}\n`;
}

/** A request line as the host takes it: exactly its keys, and arguments that are strings and finite numbers. */
export function parseAsk(line: string): PersonalAsk | null {
  const ask = parsed(line);
  if (ask === null || !exactKeys(ask, ['v', 'key', 'tool', 'args']) || ask.v !== 1 || !isKeyText(ask.key)) return null;
  if (typeof ask.tool !== 'string' || ask.tool === '' || ask.tool.length > TOOL_NAME_MAX) return null;
  const raw = plain(ask.args);
  if (raw === null) return null;
  const entries = Object.entries(raw);
  if (entries.length > ARGS_MAX) return null;
  const args: PersonalArgs = {};
  for (const [name, value] of entries) {
    if (typeof value !== 'string' && !(typeof value === 'number' && Number.isFinite(value))) return null;
    args[name] = value;
  }
  return { key: ask.key, tool: ask.tool, args };
}

export function replyLine(text: string): string {
  return `${JSON.stringify({ text })}\n`;
}

/** The result text of a reply line, or null for anything else. */
export function readReplyLine(line: string): string | null {
  const reply = parsed(line);
  return reply !== null && exactKeys(reply, ['text']) && typeof reply.text === 'string' ? reply.text : null;
}
