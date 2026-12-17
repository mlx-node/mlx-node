/** Reads the bodies of the push routes: JSON of at most 8 KiB with `v: 1` and exactly the named fields. */

import type { PushEnvironment } from './address';

export const MAX_BODY_BYTES = 8 * 1024;
/** Keeps the whole APNs payload under Apple's 4,096 bytes. */
export const MAX_SEALED_CHARS = 3000;

/** 24 bytes in base64url. */
const TAG_CHARS = 32;
/** Apple says that the length of a token can change, so this only bounds it: 32 to 256 bytes. */
const MIN_TOKEN_CHARS = 64;
const MAX_TOKEN_CHARS = 512;

const HEX = '0123456789abcdef';
const BASE64URL = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';

export interface RegisterBody {
  token: string;
  environment: PushEnvironment;
}

export interface SendBody {
  address: string;
  op: 'show' | 'clear';
  urgent: boolean;
  tag: string;
  sealed: string;
}

/** The parsed JSON, or undefined when it is too long or not JSON. It stops reading at the limit. */
export async function readJson(body: ReadableStream<Uint8Array> | null): Promise<unknown> {
  if (body === null) return undefined;
  const reader = body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let size = 0;
  let text = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > MAX_BODY_BYTES) {
        reader.cancel().catch(() => {});
        return undefined;
      }
      text += decoder.decode(value, { stream: true });
    }
    return JSON.parse(text + decoder.decode());
  } catch {
    return undefined;
  }
}

function fieldsOf(value: unknown, names: readonly string[]): Record<string, unknown> | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const fields = value as Record<string, unknown>;
  if (fields.v !== 1 || Object.keys(fields).length !== names.length + 1) return null;
  return names.every((name) => Object.hasOwn(fields, name)) ? fields : null;
}

function isText(value: unknown, alphabet: string, min: number, max: number): value is string {
  if (typeof value !== 'string' || value.length < min || value.length > max) return false;
  for (const char of value) if (!alphabet.includes(char)) return false;
  return true;
}

export function readRegister(value: unknown): RegisterBody | null {
  const fields = fieldsOf(value, ['token', 'environment']);
  if (fields === null) return null;
  const { environment } = fields;
  const token = typeof fields.token === 'string' ? fields.token.toLowerCase() : null;
  if (!isText(token, HEX, MIN_TOKEN_CHARS, MAX_TOKEN_CHARS) || token.length % 2 !== 0) return null;
  if (environment !== 'production' && environment !== 'sandbox') return null;
  return { token, environment };
}

export function readUnregister(value: unknown): string | null {
  const fields = fieldsOf(value, ['address']);
  return typeof fields?.address === 'string' ? fields.address : null;
}

export function readSend(value: unknown): SendBody | null {
  const fields = fieldsOf(value, ['address', 'op', 'urgent', 'tag', 'sealed']);
  if (fields === null) return null;
  const { address, op, urgent, tag, sealed } = fields;
  if (typeof address !== 'string' || typeof urgent !== 'boolean') return null;
  if (op !== 'show' && op !== 'clear') return null;
  if (!isText(tag, BASE64URL, TAG_CHARS, TAG_CHARS) || !isText(sealed, BASE64URL, 1, MAX_SEALED_CHARS)) return null;
  return { address, op, urgent, tag, sealed };
}
