/**
 * Outbound HTTPS to Google for Gmail: `gmail.googleapis.com` (the `mlx_gmail` tools, the profile, Send) and
 * `oauth2.googleapis.com` (token and revoke). A request goes only to the origin it was built on, and that origin is
 * one of these two hosts over `https` on the default port (or a loopback `http` origin a test passed in). No redirect
 * is followed, the body read stops at its cap, and every failure is a code: no error text, header or body of Google
 * is ever passed on.
 */

export const GMAIL_ORIGIN = 'https://gmail.googleapis.com';
export const OAUTH_ORIGIN = 'https://oauth2.googleapis.com';
const GOOGLE_HOSTS: readonly string[] = ['gmail.googleapis.com', 'oauth2.googleapis.com'];

export const REQUEST_TIMEOUT_MS = 20_000;
export const MAX_RESPONSE_BYTES = 16 * 1024 * 1024;
/** A 429 is retried once only when Google asks for a wait this short or shorter. */
export const MAX_RETRY_WAIT_MS = 10_000;
const USER_AGENT = 'mlx-node';

/** `http://127.0.0.1:<port>`, `http://localhost:<port>` or `http://[::1]:<port>`, with nothing after the origin. */
export function isLoopbackHttpOrigin(text: string): boolean {
  let url: URL;
  try {
    url = new URL(text);
  } catch {
    return false;
  }
  if (url.protocol !== 'http:' || url.username !== '' || url.password !== '') return false;
  if (url.hostname !== '127.0.0.1' && url.hostname !== 'localhost' && url.hostname !== '[::1]') return false;
  if (url.search !== '' || url.hash !== '' || url.pathname !== '/') return false;
  return text === url.origin || text === `${url.origin}/`;
}

/** The final URL is on `base`'s origin, and that origin is a Google API host over https or a loopback test origin. */
export function targetAllowed(url: URL, base: string): boolean {
  let baseUrl: URL;
  try {
    baseUrl = new URL(base);
  } catch {
    return false;
  }
  if (url.origin !== baseUrl.origin || url.username !== '' || url.password !== '') return false;
  if (url.protocol === 'https:') return url.port === '' && GOOGLE_HOSTS.includes(url.hostname);
  return isLoopbackHttpOrigin(base);
}

export interface GoogleRequest {
  fetch: typeof fetch;
  baseUrl: string;
  method: 'GET' | 'POST';
  path: string;
  query?: ReadonlyArray<readonly [string, string]>;
  /** A bearer access token; absent for the token and revoke calls. */
  token?: string;
  body?: { json: unknown } | { form: ReadonlyArray<readonly [string, string]> };
  timeoutMs?: number;
  /** Ends the request at once when it aborts (the app quits, a sign-in is cancelled): it then fails as `offline`. */
  signal?: AbortSignal;
  /** Waits for a `Retry-After`; tests pass a fake. */
  sleep?: (ms: number) => Promise<void>;
}

export type GoogleReply =
  | { kind: 'response'; status: number; json: unknown }
  | { kind: 'failed'; code: 'timeout' | 'offline' | 'too-large' | 'bad-target' };

async function readCapped(response: Response, limit: number): Promise<Buffer | null> {
  const body = response.body;
  if (body === null) return Buffer.alloc(0);
  const reader = body.getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > limit) {
      await reader.cancel().catch(() => {});
      return null;
    }
    parts.push(value);
  }
  return Buffer.concat(parts, size);
}

/** Seconds of a `Retry-After` header as milliseconds; a date or anything else is null. */
export function retryAfterMs(value: string | null): number | null {
  if (value === null) return null;
  const text = value.trim();
  if (text === '' || text.length > 6) return null;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 48 || c > 57) return null;
  }
  return Number(text) * 1000;
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function once(request: GoogleRequest): Promise<GoogleReply & { retryAfter?: number | null }> {
  let url: URL;
  try {
    url = new URL(request.path, request.baseUrl);
    for (const [name, value] of request.query ?? []) url.searchParams.append(name, value);
  } catch {
    return { kind: 'failed', code: 'bad-target' };
  }
  if (!targetAllowed(url, request.baseUrl)) return { kind: 'failed', code: 'bad-target' };
  const headers: Record<string, string> = { Accept: 'application/json', 'User-Agent': USER_AGENT };
  if (request.token !== undefined) headers.Authorization = `Bearer ${request.token}`;
  let body: string | undefined;
  if (request.body !== undefined && 'json' in request.body) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(request.body.json);
  } else if (request.body !== undefined) {
    headers['Content-Type'] = 'application/x-www-form-urlencoded';
    body = new URLSearchParams(request.body.form.map(([k, v]) => [k, v])).toString();
  }
  if (request.signal?.aborted === true) return { kind: 'failed', code: 'offline' };
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, request.timeoutMs ?? REQUEST_TIMEOUT_MS);
  const stop = (): void => controller.abort();
  request.signal?.addEventListener('abort', stop, { once: true });
  try {
    let response: Response;
    try {
      response = await request.fetch(url, {
        method: request.method,
        headers,
        body,
        redirect: 'manual',
        signal: controller.signal,
      });
    } catch {
      return { kind: 'failed', code: timedOut ? 'timeout' : 'offline' };
    }
    if (response.type === 'opaqueredirect' || (response.status >= 300 && response.status < 400)) {
      controller.abort();
      return { kind: 'failed', code: 'bad-target' };
    }
    let data: Buffer | null;
    try {
      data = await readCapped(response, MAX_RESPONSE_BYTES);
    } catch {
      return { kind: 'failed', code: timedOut ? 'timeout' : 'offline' };
    }
    if (data === null) {
      controller.abort();
      return { kind: 'failed', code: 'too-large' };
    }
    let json: unknown;
    try {
      json = data.length === 0 ? undefined : JSON.parse(data.toString('utf8'));
    } catch {
      json = undefined;
    }
    return {
      kind: 'response',
      status: response.status,
      json,
      retryAfter: retryAfterMs(response.headers.get('retry-after')),
    };
  } finally {
    clearTimeout(timer);
    request.signal?.removeEventListener('abort', stop);
  }
}

/** One request to Google. A 429 is tried once more after the wait Google gives, when that wait is short. Never throws. */
export async function googleRequest(request: GoogleRequest): Promise<GoogleReply> {
  const first = await once(request);
  if (first.kind !== 'response' || first.status !== 429) return strip(first);
  const wait = first.retryAfter ?? 1000;
  if (wait > MAX_RETRY_WAIT_MS || request.signal?.aborted === true) return strip(first);
  await (request.sleep ?? defaultSleep)(wait);
  return strip(await once(request));
}

function strip(reply: GoogleReply & { retryAfter?: number | null }): GoogleReply {
  return reply.kind === 'response' ? { kind: 'response', status: reply.status, json: reply.json } : reply;
}

export function record(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

export function list(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

export function text(value: unknown): string {
  return typeof value === 'string' ? value : '';
}
