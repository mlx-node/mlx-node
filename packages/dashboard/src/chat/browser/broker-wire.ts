/**
 * The wire between `mlx_browser` and the Portato host that drives the agent tab for it: a local socket (a Unix domain
 * socket in a 0700 folder, a named pipe on Windows), one JSON line out per connection. A `tools/call` frame is booked
 * the moment it arrives (`reserve`: the session's key, a booking id, the tool call id the agent's permission request
 * named, and one canonical call, `args.ts`); in its turn it runs by that booking id (`run`), and the reply line is the
 * tool's result text and, for a screenshot, one JPEG; a booked call the agent cancelled before its turn, or whose run
 * got no reply line, is dropped by its booking id (`drop`); a call the agent cancelled before its booking was sent
 * books nothing: it spends its grant by its tool call id (`retire`). The only import is a type, which the build
 * removes: both sides use this file.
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
/** How long a client waits for the host to take a booking or a drop. */
export const BOOK_WAIT_MS = 5_000;
/** A session key: 32 random bytes as 64 lowercase hex characters. */
export const KEY_HEX_CHARS = 64;
/** A booking id: 16 random bytes as 32 lowercase hex characters, one per `tools/call` frame. */
export const BOOKING_HEX_CHARS = 32;
/** The longest tool call id a grant or a booking takes. */
export const TOOL_CALL_ID_MAX_CHARS = 1024;

/**
 * Sent when a `tools/call` frame arrives, before the call waits its turn: the host binds to `reserve` the grant its
 * permission request minted (`toolCallId`, the frame's `_meta["x.ai/toolCallId"]`), when that grant is for this exact
 * call. Under a key it knows the host answers nothing; it closes the connection.
 */
export interface BrokerReserve {
  v: 1;
  key: string;
  reserve: string;
  toolCallId: string;
  request: BrowserCall;
}

/** The booked call, in its turn: the reply line answers it. */
export interface BrokerAsk {
  v: 1;
  key: string;
  run: string;
}

/**
 * A booked call the agent cancelled before its turn, or whose run got no reply line: the host drops the booking, when
 * it still holds it, and answers nothing.
 */
export interface BrokerDrop {
  v: 1;
  key: string;
  drop: string;
}

/**
 * Sent in place of the booking of a call the agent cancelled before it was booked: the host spends the grant minted
 * under `retire` (a tool call id) and books nothing, so no Stop counts the call. It answers nothing.
 */
export interface BrokerRetire {
  v: 1;
  key: string;
  retire: string;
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

function isHex(value: unknown, chars: number): value is string {
  if (typeof value !== 'string' || value.length !== chars) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
  }
  return true;
}

export function isKeyText(value: unknown): value is string {
  return isHex(value, KEY_HEX_CHARS);
}

export function isBookingId(value: unknown): value is string {
  return isHex(value, BOOKING_HEX_CHARS);
}

/** A tool call id as the agent names one: text of 1 to {@link TOOL_CALL_ID_MAX_CHARS} characters. */
export function isToolCallId(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= TOOL_CALL_ID_MAX_CHARS;
}

/** The line a client writes when a call's frame arrives. */
export function reserveLine(key: string, id: string, toolCallId: string, request: BrowserCall): string {
  const reserve: BrokerReserve = { v: 1, key, reserve: id, toolCallId, request };
  return `${JSON.stringify(reserve)}\n`;
}

/** The line a client writes to run the call booked as `id`. */
export function askLine(key: string, id: string): string {
  const ask: BrokerAsk = { v: 1, key, run: id };
  return `${JSON.stringify(ask)}\n`;
}

/** The line a client writes for a booked call it will not run. */
export function dropLine(key: string, id: string): string {
  const drop: BrokerDrop = { v: 1, key, drop: id };
  return `${JSON.stringify(drop)}\n`;
}

/** The line a client writes for a call it cancelled before its booking was sent. */
export function retireLine(key: string, toolCallId: string): string {
  const retire: BrokerRetire = { v: 1, key, retire: toolCallId };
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
