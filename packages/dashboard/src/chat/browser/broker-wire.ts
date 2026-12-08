/**
 * The wire between `mlx_browser` and the Portato host that drives the agent tab for it: one connection per tool call
 * to a local socket (a Unix domain socket in a 0700 folder, a named pipe on Windows), one JSON line each way. The
 * request names the session's key and one canonical call (`args.ts`); the reply is the tool's result text and, for a
 * screenshot, one JPEG. The only import is a type, which the build removes: both sides use this file.
 */

import type { BrowserCall } from './args.js';

export type { BrowserCall, BrowserKey } from './args.js';

/** A request line is at most this many bytes, newline included; a longer one ends the connection. */
export const REQUEST_MAX_BYTES = 64 * 1024;
/** A reply line is at most this many bytes: a 1 MiB JPEG is 1.4 MB as base64. */
export const REPLY_MAX_BYTES = 2 * 1024 * 1024;
/** The host gives a request this long to arrive whole. */
export const REQUEST_ARRIVE_MS = 5_000;
/** More than the broker's budget plus the 10 minute take-over wait. */
export const CLIENT_WAIT_MS = 12 * 60_000;
/** How long a client waits for the host to take back a grant. */
export const RETIRE_WAIT_MS = 5_000;
/** A session key: 32 random bytes as 64 lowercase hex characters. */
export const KEY_HEX_CHARS = 64;

export interface BrokerAsk {
  v: 1;
  key: string;
  request: BrowserCall;
}

/** A call the agent cancelled before the host read it: the host drops the grant that call would have used. */
export interface BrokerRetire {
  v: 1;
  key: string;
  retire: BrowserCall;
}

export interface BrokerImage {
  mimeType: 'image/jpeg';
  /** Base64. */
  data: string;
}

export interface BrokerReply {
  text: string;
  image: BrokerImage | null;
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
export function askLine(key: string, request: BrowserCall): string {
  const ask: BrokerAsk = { v: 1, key, request };
  return `${JSON.stringify(ask)}\n`;
}

/** The line a client writes for a call it will not send. */
export function retireLine(key: string, call: BrowserCall): string {
  const retire: BrokerRetire = { v: 1, key, retire: call };
  return `${JSON.stringify(retire)}\n`;
}

/** The reply line the host writes. */
export function replyLine(reply: BrokerReply): string {
  return `${JSON.stringify({ text: reply.text, image: reply.image })}\n`;
}

function isBase64(text: string): boolean {
  if (text === '' || text.length % 4 !== 0) return false;
  let pad = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c === 61) {
      pad += 1;
      continue;
    }
    if (pad > 0) return false;
    const ok = (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c === 43 || c === 47;
    if (!ok) return false;
  }
  return pad <= 2;
}

function hasExactKeys(value: object, keys: readonly string[]): boolean {
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

/** A reply line's text and image, or null for anything else. */
export function readReplyLine(line: string): BrokerReply | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  if (!hasExactKeys(parsed, ['text', 'image'])) return null;
  const { text, image } = parsed as Record<string, unknown>;
  if (typeof text !== 'string') return null;
  if (image === null) return { text, image: null };
  if (typeof image !== 'object' || Array.isArray(image) || !hasExactKeys(image as object, ['mimeType', 'data'])) {
    return null;
  }
  const { mimeType, data } = image as Record<string, unknown>;
  if (mimeType !== 'image/jpeg' || typeof data !== 'string' || !isBase64(data)) return null;
  return { text, image: { mimeType, data } };
}
