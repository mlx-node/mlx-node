/**
 * The HTTP layer of the link lookups and of the reads for Personal. Every request goes to `https://api.github.com`
 * only, with the token in its `Authorization` header and nowhere else; a redirect is followed by hand, for a GET, at
 * most twice, and only to api.github.com. One deadline covers connect, headers and body of every hop.
 */

import { redactDeep } from '../chat/redact.js';

/** `fetch`'s shape; the app's own, or one passed in. */
export type GhFetch = (url: string, init: RequestInit) => Promise<Response>;

export const API_HOST = 'api.github.com';
export const GRAPHQL_URL = 'https://api.github.com/graphql';
export const REDIRECTS_MAX = 2;
/** GraphQL answers are not compressed, and 12 bodies of 65,536 characters fit. */
export const BODY_MAX = 4 * 1024 * 1024;
export const USER_AGENT = 'mlx-node';
const API_VERSION = '2022-11-28';
const SECONDS_DIGITS_MAX = 12;

/**
 * An answer GitHub gave, its body read as JSON (null when it does not read), or `ok: false` for the network, a
 * timeout, a body past {@link BODY_MAX}, or a redirect not followed.
 */
export type ApiReply = { ok: true; status: number; headers: Headers; body: unknown } | { ok: false };

export interface ApiRequest {
  method: 'GET' | 'POST';
  /** JSON text, POST only. */
  body?: string;
  token: string;
  timeoutMs: number;
  /** Aborting ends the request: it answers `ok: false`. */
  signal?: AbortSignal;
}

/** `https://api.github.com/…` on the default port, with no user or password. */
export function isApiUrl(url: URL): boolean {
  return (
    url.protocol === 'https:' &&
    url.hostname === API_HOST &&
    url.port === '' &&
    url.username === '' &&
    url.password === ''
  );
}

function isRedirect(status: number): boolean {
  return status === 301 || status === 302 || status === 303 || status === 307 || status === 308;
}

function headersFor(request: ApiRequest): Record<string, string> {
  const headers: Record<string, string> = {
    authorization: `Bearer ${request.token}`,
    accept: 'application/vnd.github+json',
    'user-agent': USER_AGENT,
    'x-github-api-version': API_VERSION,
  };
  if (request.method === 'POST') headers['content-type'] = 'application/json';
  return headers;
}

async function discard(response: Response): Promise<void> {
  try {
    await response.body?.cancel();
  } catch {
    // Nothing is read from it.
  }
}

/** The body as text, or null past `max` bytes or when the stream fails (a deadline included). */
async function readCapped(response: Response, max: number): Promise<string | null> {
  const stream = response.body;
  if (stream === null) return '';
  const reader = stream.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > max) {
        await reader.cancel().catch(() => undefined);
        return null;
      }
      chunks.push(value);
    }
  } catch {
    return null;
  }
  const bytes = new Uint8Array(size);
  let at = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, at);
    at += chunk.byteLength;
  }
  return new TextDecoder().decode(bytes);
}

/** One request, never throwing: the answer's status, headers and JSON body (null when it does not read). */
export async function apiCall(fetchFn: GhFetch, url: URL, request: ApiRequest): Promise<ApiReply> {
  const deadline = AbortSignal.timeout(request.timeoutMs);
  const signal = request.signal === undefined ? deadline : AbortSignal.any([request.signal, deadline]);
  let current = url;
  for (let hop = 0; ; hop += 1) {
    if (!isApiUrl(current)) return { ok: false };
    let response: Response;
    try {
      response = await fetchFn(current.href, {
        method: request.method,
        headers: headersFor(request),
        body: request.body,
        redirect: 'manual',
        signal,
      });
    } catch {
      return { ok: false };
    }
    if (isRedirect(response.status)) {
      await discard(response);
      const location = response.headers.get('location');
      if (request.method !== 'GET' || location === null || hop >= REDIRECTS_MAX) return { ok: false };
      try {
        current = new URL(location, current);
      } catch {
        return { ok: false };
      }
      continue;
    }
    const text = await readCapped(response, BODY_MAX);
    if (text === null) return { ok: false };
    let body: unknown = null;
    try {
      // Repository text can hold the token; it is removed before any field is cut to length.
      body = redactDeep(JSON.parse(text), request.token === '' ? [] : [request.token]);
    } catch {
      body = null;
    }
    return { ok: true, status: response.status, headers: response.headers, body };
  }
}

function wholeSeconds(value: string | null): number | null {
  if (value === null || value.length < 1 || value.length > SECONDS_DIGITS_MAX) return null;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x30 || code > 0x39) return null;
  }
  return Number(value);
}

/**
 * When a refused request may be sent again, in epoch ms: `retry-after` (a secondary limit), else `x-ratelimit-reset`
 * once `x-ratelimit-remaining` is 0. Null for any other refusal (no right, SAML SSO).
 */
export function resetAtOf(headers: Headers, now: number): number | null {
  const after = wholeSeconds(headers.get('retry-after'));
  if (after !== null) return now + after * 1000;
  if (headers.get('x-ratelimit-remaining') !== '0') return null;
  const reset = wholeSeconds(headers.get('x-ratelimit-reset'));
  return reset === null ? null : reset * 1000;
}
