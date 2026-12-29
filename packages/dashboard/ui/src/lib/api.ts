/**
 * Typed client for the dashboard API, spoken over a MessagePort.
 *
 * There is no HTTP here and no origin to be same as: the page is served from
 * `app://` and reaches the runtime through a port the desktop app's preload hands
 * over. Paths keep the `/api` shape (`getJson('/models')` → `/api/models`) because
 * the route table is addressed that way on both sides — it is an address, not a
 * URL.
 *
 * The port is INJECTED (see {@link connectDashboardApi}) rather than picked off a
 * global: the preload hop delivers it as `window.postMessage(…, [port])`, whoever
 * receives that message decides what to do with it, and an injected port is the
 * only version of this that can be tested.
 */

import type { DownloadEvent } from '../../../src/download.js';
import { createRpcClient, type RpcClient, type RpcClientOptions } from '../../../src/rpc/client.js';
import type { RpcPort } from '../../../src/rpc/port.js';
import { FILLING } from '../../../src/trace-totals/reason.js';
import type { ChatHostEvent, ConversationEvent } from './chat-types';
import { bumpConnectionGeneration, markTransportDown } from './connection';
import type { ImagesEvent } from './images/types';
import { cacheEpoch, clearCache } from './json-cache';
import type { LiveEvent, SystemOneJobSnapshot } from './types';

/**
 * Error thrown for any failed API call.
 *
 * `code` is the stable discriminator the runtime raised; `status` is derived from
 * it and kept because pages and hooks already branch on it. Both come off the
 * wire — nothing here re-derives a status from a guess.
 */
export class DashboardApiError extends Error {
  readonly status: number;
  readonly code: string;
  /** A finer cause some routes send (a `ChatFailureCode`, `slash-text`, `needs-cleanup` of a refused Update plan, …). */
  readonly reason: string | undefined;

  constructor(status: number, code: string, message: string, reason?: string) {
    super(message);
    this.name = 'DashboardApiError';
    this.status = status;
    this.code = code;
    this.reason = reason;
  }
}

export type HttpMutation = 'POST' | 'PUT' | 'PATCH' | 'DELETE';

/** Prefix a caller path with `/api`, tolerating an already-qualified path. */
function apiPath(path: string): string {
  if (path === '/api' || path.startsWith('/api/')) return path;
  return `/api${path.startsWith('/') ? '' : '/'}${path}`;
}

let client: RpcClient | null = null;
/** Identity guard for down reports from clients retired by a reconnect. */
let rpcGeneration = 0;

/**
 * Attach the API to a port. Call once, before rendering anything that fetches.
 * Replacing an existing connection closes the old one, so a reconnect cannot
 * leave the previous client's subscriptions registered on the runtime.
 */
export function connectDashboardApi(port: RpcPort, opts: RpcClientOptions = {}): void {
  const generation = ++rpcGeneration;
  const previous = client;
  client = null;
  previous?.close();
  // Cached bodies describe the runtime on the other end of the OLD port. A
  // reconnect is a different runtime — a respawned sidecar, or a fresh stub in
  // a test — so anything held from before it is not stale, it is about
  // something else entirely.
  clearCache();
  // `clearCache` only reaches future mounts. This is what tells the hooks
  // already on screen that they are bound to a runtime that no longer exists.
  bumpConnectionGeneration();
  client = createRpcClient(port, {
    ...opts,
    onDown(reason): void {
      if (generation === rpcGeneration) {
        markTransportDown();
        opts.onDown?.(reason);
      }
    },
  });
}

/**
 * Drop the connection. In-flight calls drain to an acknowledged cancellation
 * or their real result before the retired port closes.
 */
export function disconnectDashboardApi(): void {
  client?.close();
  clearCache();
  client = null;
  markTransportDown();
}

function requireClient(): RpcClient {
  if (client === null) {
    throw new DashboardApiError(503, 'E_UNAVAILABLE', 'The dashboard is not connected to its runtime yet');
  }
  return client;
}

async function callApi<T>(
  method: string,
  path: string,
  body?: unknown,
  options: { timeoutMs?: number; signal?: AbortSignal } = {},
): Promise<T> {
  const response = await requireClient().call(
    {
      method,
      path: apiPath(path),
      ...(body === undefined ? {} : { body }),
    },
    {
      ...(options.timeoutMs === undefined ? {} : { timeoutMs: options.timeoutMs }),
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    },
  );
  if (!response.ok) throw new DashboardApiError(response.status, response.code, response.message, response.reason);
  return response.body as T;
}

/** One GET in flight, which later identical GETs on the same connection share. */
interface SharedGet {
  /** Order of start, from {@link getMark}. */
  seq: number;
  /** The client that sent it: a reconnect never joins a request of the old connection. */
  owner: RpcClient;
  /** The {@link cacheEpoch} at its start: a GET started after a clear never joins one from before it. */
  epoch: number;
  body: Promise<unknown>;
}

/**
 * Identical GETs in flight, by `/api` path. The runtime interleaves its handlers, so N copies of one slow listing each
 * take N times as long, and enough of them cross the call deadline and fail.
 */
const inFlight = new Map<string, SharedGet>();
let lastGetSeq = 0;

/** The order mark of the latest GET started. A GET asked for with `after: mark` joins only one started later. */
export function getMark(): number {
  return lastGetSeq;
}

/** Stop sharing every GET now in flight: a GET that starts after this sends its own request. */
export function endSharedGets(): void {
  inFlight.clear();
}

export interface GetOptions {
  /** Join only a request started after this {@link getMark}. Default 0: any request in flight. */
  after?: number;
  /** The call's deadline, for a route that may wait longer than the client's. */
  timeoutMs?: number;
  /** Cancels this call via RPC cancellation when aborted. Bypasses in-flight sharing. */
  signal?: AbortSignal;
}

export interface MutateOptions {
  /** The call's deadline, for a route that may wait longer than the client's. */
  timeoutMs?: number;
  /** Cancels this call via RPC cancellation when aborted. */
  signal?: AbortSignal;
  /** The call changes nothing that a page shows: cached GET bodies and shared GETs stay. */
  keepsCache?: boolean;
}

/** The runtime holds such a call for 25 s before it answers {@link FILLING}, so asking again is no busy loop. */
async function getWhenFilled<T>(owner: RpcClient, path: string, timeoutMs: number | undefined): Promise<T> {
  for (;;) {
    try {
      return await callApi<T>('GET', path, undefined, { timeoutMs });
    } catch (err) {
      if (!(err instanceof DashboardApiError) || err.reason !== FILLING || client !== owner) throw err;
    }
  }
}

/**
 * GET a JSON resource, typed as `T`. A request for the same path already in flight on this connection, started after
 * the last mutation and after `options.after`, is shared: every sharer gets its body or its error. A finished
 * request is never reused.
 */
export function getJson<T>(path: string, options: GetOptions = {}): Promise<T> {
  const owner = client;
  if (owner === null || options.signal !== undefined) {
    return callApi<T>('GET', path, undefined, { timeoutMs: options.timeoutMs, signal: options.signal });
  }
  const key = apiPath(path);
  const epoch = cacheEpoch();
  const shared = inFlight.get(key);
  if (shared !== undefined && shared.owner === owner && shared.epoch === epoch && shared.seq > (options.after ?? 0)) {
    return shared.body as Promise<T>;
  }
  const body = getWhenFilled<T>(owner, path, options.timeoutMs);
  const entry: SharedGet = { seq: ++lastGetSeq, owner, epoch, body };
  inFlight.set(key, entry);
  const release = (): void => {
    if (inFlight.get(key) === entry) inFlight.delete(key);
  };
  body.then(release, release);
  return body;
}

/**
 * Send a mutating request (POST/PUT/PATCH/DELETE) with an optional JSON body,
 * typed as `T`.
 *
 * Drops every cached GET body, on failure as well as success: a write that
 * reports an error may still have acted (a delete that removed the files and
 * then failed to verify), and serving a body that a partly-applied write
 * invalidated is worse than one extra round-trip. GETs in flight stop being shared when it starts and when it ends.
 */
export async function mutate<T>(
  method: HttpMutation,
  path: string,
  body?: unknown,
  options: MutateOptions = {},
): Promise<T> {
  const call = (): Promise<T> =>
    callApi<T>(method, path, body, { timeoutMs: options.timeoutMs, signal: options.signal });
  if (options.keepsCache === true) return call();
  endSharedGets();
  try {
    return await call();
  } finally {
    clearCache();
  }
}

/** Handle to a live subscription; call `close()` to stop delivery. */
export interface Subscription {
  close(): void;
}

/**
 * Subscribe to one download job's progress events.
 *
 * Unlike the SSE stream this replaces, there are no frame names to register and
 * no reconnect: the port either carries events or is gone, and a gone port stops
 * delivering rather than silently retrying forever behind a stale progress bar.
 */
export function subscribeDownload(id: string, onEvent: (event: DownloadEvent) => void): Subscription {
  const unsubscribe = requireClient().subscribe(id, onEvent);
  return { close: unsubscribe };
}

/**
 * Watch the runtime's live channel: engine snapshots and "new data was ingested" events.
 * One call opens one watch on the current connection; a reconnect does not carry it over.
 */
export function subscribeLive(onEvent: (event: LiveEvent) => void): Subscription {
  const unsubscribe = requireClient().watchLive(onEvent);
  return { close: unsubscribe };
}

/**
 * Watch the Chat host state. One call opens one stream on the current connection; a reconnect does not carry it
 * over (the stores in `chat-store.ts` re-attach).
 */
export function subscribeChatHost(onEvent: (event: ChatHostEvent) => void): Subscription {
  const unsubscribe = requireClient().watchChat({ scope: 'host' }, (event) => onEvent(event as ChatHostEvent));
  return { close: unsubscribe };
}

/**
 * Watch one conversation: a `sync` first, then numbered events, with the generated UI's trees (`ui: 1`) unless `views`
 * is false. Same lifetime rule as {@link subscribeChatHost}.
 */
export function subscribeConversation(
  id: string,
  onEvent: (event: ConversationEvent) => void,
  { views = true }: { views?: boolean } = {},
): Subscription {
  const scope = { scope: 'conversation', conversationId: id } as const;
  const unsubscribe = requireClient().watchChat(views ? { ...scope, ui: 1 } : scope, (event) =>
    onEvent(event as ConversationEvent),
  );
  return { close: unsubscribe };
}

/**
 * Watch the Images page's runs and pictures; the current ones come at once. Same lifetime rule as
 * {@link subscribeChatHost}.
 */
export function subscribeImages(listener: (event: ImagesEvent) => void): () => void {
  return requireClient().subscribeImages(listener);
}

function isTerminalSystemOneStatus(status: SystemOneJobSnapshot['status']): boolean {
  return status === 'done' || status === 'error' || status === 'cancelled';
}

/** Subscribe to live snapshots for one System One job; calls `onEnd` once a terminal state arrives. */
export function subscribeSystemOne(
  jobId: string,
  onEvent: (snap: SystemOneJobSnapshot) => void,
  onEnd?: () => void,
): Subscription {
  let closed = false;
  let ended = false;
  let unsubscribe: (() => void) | null = null;
  const finish = (): void => {
    if (ended) return;
    ended = true;
    onEnd?.();
  };
  unsubscribe = requireClient().watchSystemOne(jobId, (snap) => {
    if (closed) return;
    onEvent(snap);
    if (isTerminalSystemOneStatus(snap.status)) {
      closed = true;
      unsubscribe?.();
      finish();
    }
  });
  if (closed) {
    unsubscribe();
  }
  return {
    close(): void {
      if (closed) return;
      closed = true;
      unsubscribe?.();
    },
  };
}
