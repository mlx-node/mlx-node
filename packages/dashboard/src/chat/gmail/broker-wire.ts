/**
 * The wire between `mlx_gmail` and the Portato host that reads mail for it: one connection per tool call to a local
 * socket (a Unix domain socket in a 0700 folder, a named pipe on Windows), one JSON line each way. The request names
 * the session's key and one of the two read operations; the reply is the tool's result text. There is no operation
 * that sends, drafts or changes anything in Gmail, and no reply ever holds a Google token. No imports: both sides
 * use it.
 */

/** A request line is at most this many bytes, newline included; a longer one ends the connection. */
export const REQUEST_MAX_BYTES = 64 * 1024;
/** A reply line is at most this many bytes: the thread text is capped at 24,000 characters well inside it. */
export const REPLY_MAX_BYTES = 512 * 1024;
/** The host gives a request this long to arrive whole. */
export const REQUEST_ARRIVE_MS = 5_000;
/** The host's whole budget for one read, Google calls included. */
export const HOST_READ_MS = 60_000;
/** The client gives up a little after the host would. */
export const CLIENT_WAIT_MS = 75_000;
/** A session key: 32 random bytes as 64 lowercase hex characters. */
export const KEY_HEX_CHARS = 64;

export type BrokerRequest =
  | { tool: 'gmail_search'; query: string; max: number }
  | { tool: 'gmail_read'; threadId: string };

export interface BrokerAsk {
  v: 1;
  key: string;
  request: BrokerRequest;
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
export function askLine(key: string, request: BrokerRequest): string {
  const ask: BrokerAsk = { v: 1, key, request };
  return `${JSON.stringify(ask)}\n`;
}

/** The reply line the host writes: the tool's result text. */
export function replyLine(text: string): string {
  return `${JSON.stringify({ text })}\n`;
}

/** The result text of a reply line, or null for anything else. */
export function readReplyLine(line: string): string | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const text = (parsed as Record<string, unknown>).text;
  return typeof text === 'string' ? text : null;
}
