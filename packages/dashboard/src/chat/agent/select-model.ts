/**
 * The app's own calls to the local engine, over `node:http` to 127.0.0.1 only, with the token in the `x-api-key`
 * header and nowhere else:
 * - the model select call before a prompt goes to the agent: `POST /v1/messages/count_tokens` names the model, and the
 *   engine binds every later request (the agent's title helper included) to it. The engine sends the response headers
 *   only after the load, so the call has no header timeout of its own (`fetch` gives up after 300 s without headers);
 * - `POST /v1/models/unload`, and `POST /v1/models/refresh` after the models folder changed;
 * - `POST /v1/memory/standby`, after the Engine page's Standby switch;
 * - `POST /v1/debug/perf-metrics`, toggling opt-in per-session profiling;
 * - `POST /v1/messages` of Export for debug's model check, and of Personal's own questions (its notes, the hand-over
 *   note): one non-streamed answer, with no tools;
 * - `POST /v1/messages` of the UI pass (`chat/ui/pass.ts`): one streamed answer on the conversation's model, no
 *   thinking, no tools, after the turn;
 * - the calls of voice input (`api/handlers/dictation.ts`), through {@link askEngine}.
 */

import { request } from 'node:http';

/** A load longer than this fails the turn. */
export const MODEL_SELECT_MAX_MS = 1_800_000;
/** The unload call answers at once or with 409; this only bounds a hung engine. */
export const UNLOAD_MAX_MS = 60_000;
const UNLOAD_BODY_MAX = 64 * 1024;
/** The refresh answers after the engine read its models folder, which can be on a slow disk. */
export const REFRESH_MAX_MS = 60_000;
const REFRESH_BODY_MAX = 1024;
/** The engine answers before it loads anything; this only bounds a hung engine. */
export const STANDBY_MAX_MS = 5_000;
const STANDBY_BODY_MAX = 1024;
/** The per-session perf-metrics toggle answers at once; this only bounds a hung engine. */
export const PERF_METRICS_MAX_MS = 5_000;
const PERF_METRICS_BODY_MAX = 1024;

/** What an engine call needs: the address, the token and the names the engine serves. */
export interface SelectTarget {
  url: string;
  token: string;
  models: ReadonlyArray<{ name: string }>;
}

/**
 * - `selected`: the model is in memory (200), loaded with no token counter (501), or swapped out by another
 *   conversation's select before the count ran (400): after this call loaded it, or when it was in memory and the count
 *   waited behind that select's load. After a 400 the agent's own request loads it. Calling again on a 400 loads it
 *   again and swaps the other conversation's model out under it, so two conversations on two models would fail each
 *   other.
 * - `unknown`: the engine does not serve the name (404), or the name is not in the endpoint file (no request).
 * - `auth`: the engine refused the token (401, 403).
 * - `failed`: the load failed (429, 500, any other status), or the ceiling was reached.
 * - `socket`: no answer (connection refused or dropped), or the address is not loopback (no request).
 * - `aborted`: the caller aborted; the socket is closed.
 */
export type SelectAnswer = 'selected' | 'unknown' | 'auth' | 'failed' | 'socket' | 'aborted';

export function answerOfStatus(status: number): SelectAnswer {
  if (status === 200 || status === 501 || status === 400) return 'selected';
  if (status === 404) return 'unknown';
  if (status === 401 || status === 403) return 'auth';
  return 'failed';
}

/** `path` on a loopback http engine URL, or null for any other URL. */
export function engineUrl(base: string, path: string): URL | null {
  let url: URL;
  try {
    url = new URL(base);
  } catch {
    return null;
  }
  if (url.protocol !== 'http:' || url.hostname !== '127.0.0.1') return null;
  if (url.username !== '' || url.password !== '') return null;
  let prefix = url.pathname;
  while (prefix.endsWith('/')) prefix = prefix.slice(0, -1);
  url.pathname = `${prefix}${path}`;
  url.search = '';
  url.hash = '';
  return url;
}

export function selectUrl(base: string): URL | null {
  return engineUrl(base, '/v1/messages/count_tokens');
}

/** The engine keeps it with the request: `ChatHostState.requests[].session`, `CLIENT_SESSION_HEADER` of the server. */
const SESSION_HEADER = 'x-grok-session-id';

/** `whole`: the engine sent all of the body, and `body` holds all of it. */
type CallResult = { status: number; body: string; whole: boolean } | 'socket' | 'timeout' | 'aborted';

interface CallOptions {
  /** Default POST. */
  method?: 'GET' | 'POST';
  /** Of the payload; default JSON. */
  type?: string;
  /** Absent: the call lasts until the engine answers, the socket drops or `signal` aborts. */
  maxMs?: number;
  signal?: AbortSignal;
  bodyMax: number;
  session?: string;
}

/** One call. Resolves; never rejects. Reads at most `bodyMax` bytes of the answer. */
function call(url: URL, token: string, payload: string | Buffer | null, options: CallOptions): Promise<CallResult> {
  if (options.signal?.aborted === true) return Promise.resolve('aborted');
  return new Promise<CallResult>((resolve) => {
    let done = false;
    const headers: Record<string, string | number> = { 'x-api-key': token };
    if (payload !== null) {
      headers['content-type'] = options.type ?? 'application/json';
      headers['content-length'] = Buffer.byteLength(payload);
    }
    if (options.session !== undefined) headers[SESSION_HEADER] = options.session;
    const req = request(url, { method: options.method ?? 'POST', agent: false, headers });
    const finish = (result: CallResult): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      options.signal?.removeEventListener('abort', onAbort);
      req.destroy();
      resolve(result);
    };
    const onAbort = (): void => finish('aborted');
    const timer = options.maxMs === undefined ? undefined : setTimeout(() => finish('timeout'), options.maxMs);
    options.signal?.addEventListener('abort', onAbort, { once: true });
    req.on('response', (res) => {
      const status = res.statusCode ?? 0;
      const chunks: Buffer[] = [];
      let size = 0;
      res.on('data', (chunk: Buffer) => {
        size += chunk.length;
        if (size <= options.bodyMax) chunks.push(chunk);
      });
      res.on('error', () => {});
      const end = (): void =>
        finish({
          status,
          body: Buffer.concat(chunks).toString('utf8'),
          whole: res.complete && size <= options.bodyMax,
        });
      res.on('end', end);
      res.on('close', end);
    });
    req.on('error', () => finish('socket'));
    req.end(payload ?? undefined);
  });
}

/** One select call. Resolves; never rejects. `maxMs` bounds the whole call; `signal` closes the socket at once. */
export async function selectModel(
  target: SelectTarget,
  modelId: string,
  options: { maxMs: number; signal?: AbortSignal },
): Promise<SelectAnswer> {
  if (!target.models.some((m) => m.name === modelId)) return 'unknown';
  const url = selectUrl(target.url);
  if (url === null) return 'socket';
  const body = JSON.stringify({ model: modelId, messages: [{ role: 'user', content: '.' }] });
  const result = await call(url, target.token, body, { ...options, bodyMax: 0 });
  if (result === 'timeout') return 'failed';
  if (result === 'socket' || result === 'aborted') return result;
  return answerOfStatus(result.status);
}

/** The unload call: the names the engine unloaded, or why it did not. */
export type UnloadAnswer = { unloaded: string[] } | 'busy' | 'auth' | 'failed' | 'socket';

export async function unloadModels(target: SelectTarget, options: { maxMs: number }): Promise<UnloadAnswer> {
  const url = engineUrl(target.url, '/v1/models/unload');
  if (url === null) return 'socket';
  const result = await call(url, target.token, null, { maxMs: options.maxMs, bodyMax: UNLOAD_BODY_MAX });
  if (result === 'socket' || result === 'aborted') return 'socket';
  if (result === 'timeout') return 'failed';
  if (result.status === 409) return 'busy';
  if (result.status === 401 || result.status === 403) return 'auth';
  if (result.status !== 200) return 'failed';
  let parsed: unknown;
  try {
    parsed = JSON.parse(result.body);
  } catch {
    return 'failed';
  }
  const names = typeof parsed === 'object' && parsed !== null ? (parsed as { unloaded?: unknown }).unloaded : null;
  if (!Array.isArray(names)) return 'failed';
  const known = new Set(target.models.map((m) => m.name));
  return { unloaded: names.filter((n): n is string => typeof n === 'string' && known.has(n)) };
}

/** The refresh call: how many models the engine serves now, or why its list is what it was. */
export type RefreshAnswer = { models: number } | 'auth' | 'failed' | 'socket';

/** The engine reads its models folder again. With the answer, its endpoint file holds the new list too. */
export async function refreshModels(
  target: Pick<SelectTarget, 'url' | 'token'>,
  options: { maxMs: number },
): Promise<RefreshAnswer> {
  const url = engineUrl(target.url, '/v1/models/refresh');
  if (url === null) return 'socket';
  const result = await call(url, target.token, null, { maxMs: options.maxMs, bodyMax: REFRESH_BODY_MAX });
  if (result === 'socket' || result === 'aborted') return 'socket';
  if (result === 'timeout') return 'failed';
  if (result.status === 401 || result.status === 403) return 'auth';
  if (result.status !== 200) return 'failed';
  let parsed: unknown;
  try {
    parsed = JSON.parse(result.body);
  } catch {
    return 'failed';
  }
  const models = typeof parsed === 'object' && parsed !== null ? (parsed as { models?: unknown }).models : null;
  return typeof models === 'number' ? { models } : 'failed';
}

/** Tells the running engine that Standby is on or off. Whether it took it; never rejects. */
export async function setStandby(
  target: Pick<SelectTarget, 'url' | 'token'>,
  on: boolean,
  options: { maxMs: number },
): Promise<boolean> {
  const url = engineUrl(target.url, '/v1/memory/standby');
  if (url === null) return false;
  const result = await call(url, target.token, JSON.stringify({ on }), { ...options, bodyMax: STANDBY_BODY_MAX });
  return typeof result === 'object' && result.status === 200;
}

export type PerfMetricsAnswer = 'ok' | 'unsupported' | 'auth' | 'failed' | 'socket' | 'aborted';

/** `POST /v1/debug/perf-metrics` with `{ sessionIds, enabled }`. Resolves; never rejects. */
export async function setPerfMetrics(
  target: Pick<SelectTarget, 'url' | 'token'>,
  sessionIds: readonly string[],
  enabled: boolean,
  options: { maxMs: number; signal?: AbortSignal },
): Promise<PerfMetricsAnswer> {
  const url = engineUrl(target.url, '/v1/debug/perf-metrics');
  if (url === null) return 'socket';
  const body = JSON.stringify({ sessionIds: [...sessionIds], enabled });
  const result = await call(url, target.token, body, { ...options, bodyMax: PERF_METRICS_BODY_MAX });
  if (result === 'socket' || result === 'aborted') return result;
  if (result === 'timeout') return 'failed';
  if (result.status === 200) return 'ok';
  if (result.status === 404) return 'unsupported';
  if (result.status === 401 || result.status === 403) return 'auth';
  return 'failed';
}

const MESSAGE_BODY_MAX = 256 * 1024;

/** One non-streamed answer: its text and why it stopped, or why there is none. */
export type MessageAnswer =
  | { text: string; stopReason: string | null }
  | 'auth'
  | 'busy'
  | 'failed'
  | 'socket'
  | 'timeout'
  | 'aborted';

/** An answer with a status the caller may act on: 400 is a text that does not fit. */
export interface MessageRefusal {
  status: number;
}

/** `POST /v1/messages` with `payload` (the caller's JSON body). Resolves; never rejects. */
export async function createMessage(
  target: Pick<SelectTarget, 'url' | 'token'>,
  payload: string,
  options: { maxMs: number; signal?: AbortSignal },
): Promise<MessageAnswer> {
  const answer = await sendMessage(target, payload, options);
  return typeof answer === 'object' && 'status' in answer ? 'failed' : answer;
}

/**
 * {@link createMessage} for a caller that tells its own requests from others: `session` (letters, digits and `-`)
 * names this one in the engine's list, and any other refusal comes with its status.
 */
export async function sendMessage(
  target: Pick<SelectTarget, 'url' | 'token'>,
  payload: string,
  options: { maxMs: number; signal?: AbortSignal; session?: string },
): Promise<MessageAnswer | MessageRefusal> {
  const url = engineUrl(target.url, '/v1/messages');
  if (url === null) return 'socket';
  const result = await call(url, target.token, payload, { ...options, bodyMax: MESSAGE_BODY_MAX });
  if (typeof result === 'string') return result;
  if (result.status === 401 || result.status === 403) return 'auth';
  if (result.status === 409 || result.status === 429 || result.status === 503) return 'busy';
  if (result.status !== 200) return { status: result.status };
  let parsed: unknown;
  try {
    parsed = JSON.parse(result.body);
  } catch {
    return 'failed';
  }
  if (typeof parsed !== 'object' || parsed === null) return 'failed';
  const { content, stop_reason: stop } = parsed as { content?: unknown; stop_reason?: unknown };
  if (!Array.isArray(content)) return 'failed';
  let text = '';
  for (const block of content) {
    if (typeof block !== 'object' || block === null) continue;
    const b = block as { type?: unknown; text?: unknown };
    if (b.type === 'text' && typeof b.text === 'string') text += b.text;
  }
  return { text, stopReason: typeof stop === 'string' ? stop : null };
}

/** Above any transcript or text answer. */
const ASK_BODY_MAX = 16 * 1024 * 1024;

/** The engine's answer of any status, with the JSON object of its body, or null when it is none. */
export interface EngineReply {
  status: number;
  json: Record<string, unknown> | null;
}

/**
 * One call with no time limit: the engine sends its headers only after the model load and the whole answer, and a slow
 * one is healthy. GET without `payload`, else POST. `socket` also for an answer that broke off. Resolves; never rejects.
 */
export async function askEngine(
  target: Pick<SelectTarget, 'url' | 'token'>,
  path: string,
  options: { payload?: { type: string; bytes: string | Buffer }; signal?: AbortSignal } = {},
): Promise<EngineReply | 'socket' | 'aborted'> {
  const url = engineUrl(target.url, path);
  if (url === null) return 'socket';
  const { payload, signal } = options;
  const result = await call(url, target.token, payload?.bytes ?? null, {
    method: payload === undefined ? 'GET' : 'POST',
    type: payload?.type,
    signal,
    bodyMax: ASK_BODY_MAX,
  });
  if (result === 'timeout' || result === 'socket') return 'socket';
  if (result === 'aborted') return result;
  if (result.status === 200 && !result.whole) return 'socket';
  let json: unknown = null;
  try {
    json = JSON.parse(result.body);
  } catch {
    // The status alone.
  }
  const isObject = typeof json === 'object' && json !== null && !Array.isArray(json);
  return { status: result.status, json: isObject ? (json as Record<string, unknown>) : null };
}
