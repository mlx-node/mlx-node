/**
 * The client side of the relay, and the one choice of path every dial to a paired Mac makes: direct when the Mac
 * is on this network, else through the Mac's relay when it has one.
 */

import net from 'node:net';
import type { Duplex } from 'node:stream';

import type { RemoteWebSocket, WsOptions } from '../ws.js';
import type { RelayEndpoint } from './address.js';
import { connectRelaySocket, RelayConnectError, type RelaySocketConnector } from './connect.js';
import { MuxSession } from './mux.js';
import {
  CLOSE_HOST_OFFLINE,
  decodeFrames,
  encodeFrame,
  FrameWriter,
  RELAY_ACCESS_KEY_HEADER,
  RELAY_CONNECT_PATH,
} from './protocol.js';

export type RemotePath = 'direct' | 'relay';

export const DIRECT_PROBE_MS = 1_500;
export const PATH_CACHE_MS = 60_000;
export const RELAY_IDLE_MS = 60_000;

export const RELAY_HOST_OFFLINE_TEXT = 'The other device is not connected to Cloudflare right now.';

export interface DialRoute {
  /** Keys the path cache; null for a Mac not paired yet. */
  hostId: string | null;
  /** Empty when the Mac has no direct address (paired only through its relay). */
  host: string;
  port: number;
  relay: RelayEndpoint | null;
}

/**
 * Makes a byte stream fit for use (PQ TLS and its pin check) within `timeoutMs`. On failure it destroys the stream
 * and throws.
 */
export type SecureStream<T> = (stream: Duplex, path: RemotePath, timeoutMs: number) => Promise<T>;

export interface RelayStreamOpener {
  openStream(endpoint: RelayEndpoint, timeoutMs: number, signal?: AbortSignal): Promise<Duplex>;
}

export interface RemoteDialer {
  /**
   * A secured connection to the Mac. Direct goes first while the Mac is near, or no recent dial picked the relay; a
   * direct try (TCP and TLS together at most {@link DIRECT_PROBE_MS}) that fails at any step (TCP, TLS, PQ, pin)
   * moves on to the relay within the same deadline. A path is cached only once `secure` has passed on it.
   */
  connect<T>(route: DialRoute, timeoutMs: number, secure: SecureStream<T>, signal?: AbortSignal): Promise<T>;
  /** Drops the cached path, so the next dial chooses again. */
  forget(hostId: string | null): void;
  /** The path of the last good dial to this Mac; null before one, and for a Mac without a relay. */
  pathOf(hostId: string): RemotePath | null;
  close(): void;
}

export type DirectConnector = (host: string, port: number, timeoutMs: number, signal?: AbortSignal) => Promise<Duplex>;

export interface RemoteDialerOptions {
  /** Bonjour sees this Mac right now. */
  isNearby: (hostId: string) => boolean;
  relay: RelayStreamOpener & { close(): void };
  connectDirect?: DirectConnector;
  directProbeMs?: number;
  pathCacheMs?: number;
  now?: () => number;
  onPathChange?: (hostId: string, path: RemotePath | null) => void;
}

function abortError(): Error {
  return new Error('Connection aborted');
}

export const connectDirectTcp: DirectConnector = (host, port, timeoutMs, signal) =>
  new Promise<Duplex>((resolve, reject) => {
    if (signal?.aborted === true) {
      reject(abortError());
      return;
    }
    const bare = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
    const socket = net.connect({ host: bare, port, noDelay: true });
    let timer: ReturnType<typeof setTimeout> | null = null;
    const finish = (err: Error | null): void => {
      if (timer !== null) clearTimeout(timer);
      timer = null;
      socket.off('connect', onConnect);
      socket.off('error', onError);
      signal?.removeEventListener('abort', onAbort);
      if (err === null) {
        resolve(socket);
        return;
      }
      socket.once('error', () => {});
      socket.destroy();
      reject(err);
    };
    const onConnect = (): void => finish(null);
    const onError = (err: Error): void => finish(err);
    const onAbort = (): void => finish(abortError());
    if (timeoutMs > 0) {
      timer = setTimeout(
        () => finish(new Error(`Direct connection timed out after ${String(timeoutMs)} ms`)),
        timeoutMs,
      );
      timer.unref();
    }
    socket.once('connect', onConnect);
    socket.once('error', onError);
    signal?.addEventListener('abort', onAbort, { once: true });
  });

export function createRemoteDialer(opts: RemoteDialerOptions): RemoteDialer {
  const connectDirect = opts.connectDirect ?? connectDirectTcp;
  const directProbeMs = opts.directProbeMs ?? DIRECT_PROBE_MS;
  const pathCacheMs = opts.pathCacheMs ?? PATH_CACHE_MS;
  const now = opts.now ?? Date.now;
  const cache = new Map<string, { path: RemotePath; until: number }>();
  const lastPath = new Map<string, RemotePath>();

  const setLast = (hostId: string | null, path: RemotePath | null): void => {
    if (hostId === null) return;
    const before = lastPath.get(hostId) ?? null;
    if (path === null) lastPath.delete(hostId);
    else lastPath.set(hostId, path);
    if (before !== path) opts.onPathChange?.(hostId, path);
  };

  const remember = (hostId: string | null, path: RemotePath): void => {
    if (hostId !== null) cache.set(hostId, { path, until: now() + pathCacheMs });
    setLast(hostId, path);
  };

  const forget = (hostId: string | null): void => {
    if (hostId === null) return;
    cache.delete(hostId);
    setLast(hostId, null);
  };

  const cachedPath = (hostId: string | null): RemotePath | null => {
    if (hostId === null) return null;
    const entry = cache.get(hostId);
    if (entry === undefined) return null;
    if (now() >= entry.until) {
      cache.delete(hostId);
      return null;
    }
    return entry.path;
  };

  return {
    async connect<T>(route: DialRoute, timeoutMs: number, secure: SecureStream<T>, signal?: AbortSignal): Promise<T> {
      const startedAt = now();
      const remaining = (): number => (timeoutMs > 0 ? Math.max(1, timeoutMs - (now() - startedAt)) : 0);
      const hasDirect = route.host.length > 0 && Number.isInteger(route.port) && route.port >= 1 && route.port <= 65535;
      if (route.relay === null) {
        if (!hasDirect) throw new Error('The other device has no address to connect to.');
        forget(route.hostId);
        const socket = await connectDirect(route.host, route.port, timeoutMs, signal);
        return await secure(socket, 'direct', remaining());
      }

      const nearby = route.hostId !== null && opts.isNearby(route.hostId);
      if (hasDirect && (nearby || cachedPath(route.hostId) !== 'relay')) {
        // The direct try is a probe even while Bonjour sees the Mac: a firewall that drops packets to its port must
        // still leave the relay its time.
        const directEndsAt = now() + (timeoutMs > 0 ? Math.min(directProbeMs, remaining()) : directProbeMs);
        const probe = (): number => Math.max(1, directEndsAt - now());
        try {
          const socket = await connectDirect(route.host, route.port, probe(), signal);
          const secured = await secure(socket, 'direct', probe());
          remember(route.hostId, 'direct');
          return secured;
        } catch (err) {
          if (signal?.aborted === true) throw err;
        }
      }

      try {
        const socket = await opts.relay.openStream(route.relay, remaining(), signal);
        const secured = await secure(socket, 'relay', remaining());
        remember(route.hostId, 'relay');
        return secured;
      } catch (err) {
        forget(route.hostId);
        throw err;
      }
    },

    forget,

    pathOf(hostId: string): RemotePath | null {
      return lastPath.get(hostId) ?? null;
    },

    close(): void {
      cache.clear();
      lastPath.clear();
      opts.relay.close();
    },
  };
}

interface ClientSession {
  ws: RemoteWebSocket;
  mux: MuxSession;
}

interface SessionEntry {
  ready: Promise<ClientSession> | null;
  session: ClientSession | null;
  idleTimer: ReturnType<typeof setTimeout> | null;
}

export interface RelayDialerOptions {
  allowInsecure: () => boolean;
  connectSocket?: RelaySocketConnector;
  idleMs?: number;
  wsOptions?: WsOptions;
}

/** One lazy relay connection per relay address, closed after {@link RELAY_IDLE_MS} without streams. */
export class RelayDialer implements RelayStreamOpener {
  private readonly _connectSocket: RelaySocketConnector;
  private readonly _allowInsecure: () => boolean;
  private readonly _idleMs: number;
  private readonly _wsOptions: WsOptions | undefined;
  private readonly _sessions = new Map<string, SessionEntry>();
  private _closed = false;

  constructor(opts: RelayDialerOptions) {
    this._connectSocket = opts.connectSocket ?? connectRelaySocket;
    this._allowInsecure = opts.allowInsecure;
    this._idleMs = opts.idleMs ?? RELAY_IDLE_MS;
    this._wsOptions = opts.wsOptions;
  }

  get sessionCount(): number {
    return this._sessions.size;
  }

  async openStream(endpoint: RelayEndpoint, timeoutMs: number, signal?: AbortSignal): Promise<Duplex> {
    if (this._closed) throw new Error('Relay dialer is closed');
    if (signal?.aborted === true) throw abortError();
    const key = `${endpoint.url}#${endpoint.accessKey}`;
    let entry = this._sessions.get(key);
    if (entry === undefined) {
      entry = this._start(key, endpoint, timeoutMs);
      this._sessions.set(key, entry);
    }
    const session = await raceAbort(entry.ready!, signal);
    if (session.mux.destroyed) throw new RelayConnectError('network', 'Relay connection closed');
    return session.mux.openStream();
  }

  close(): void {
    this._closed = true;
    for (const entry of Array.from(this._sessions.values())) {
      if (entry.idleTimer !== null) clearTimeout(entry.idleTimer);
      entry.session?.ws.terminate();
    }
    this._sessions.clear();
  }

  private _start(key: string, endpoint: RelayEndpoint, timeoutMs: number): SessionEntry {
    const entry: SessionEntry = { ready: null, session: null, idleTimer: null };
    const drop = (): void => {
      if (entry.idleTimer !== null) clearTimeout(entry.idleTimer);
      entry.idleTimer = null;
      if (this._sessions.get(key) === entry) this._sessions.delete(key);
    };
    entry.ready = this._connectSocket({
      url: endpoint.url,
      path: RELAY_CONNECT_PATH,
      headers: { [RELAY_ACCESS_KEY_HEADER]: endpoint.accessKey },
      allowInsecure: this._allowInsecure(),
      timeoutMs,
      ...(this._wsOptions !== undefined ? { wsOptions: this._wsOptions } : {}),
    }).then(
      (ws) => {
        if (this._closed || this._sessions.get(key) !== entry) {
          ws.terminate();
          throw new RelayConnectError('network', 'Relay connection closed');
        }
        const writer = new FrameWriter({ send: (message) => ws.send(message) });
        const onStreamCount = (count: number): void => {
          if (count > 0) {
            if (entry.idleTimer !== null) clearTimeout(entry.idleTimer);
            entry.idleTimer = null;
            return;
          }
          if (entry.idleTimer !== null) return;
          entry.idleTimer = setTimeout(() => {
            entry.idleTimer = null;
            writer.flush();
            ws.close(1000, 'idle');
          }, this._idleMs);
          entry.idleTimer.unref();
        };
        const mux = new MuxSession({
          role: 'client',
          sendFrame: (type, stream, payload) => writer.push(encodeFrame('client', type, 0, stream, payload)),
          onStreamCountChange: onStreamCount,
        });
        onStreamCount(0);
        ws.on('message', (data, isBinary) => {
          if (!isBinary || typeof data === 'string') {
            ws.terminate();
            return;
          }
          let frames;
          try {
            frames = decodeFrames('client', data);
          } catch {
            ws.terminate();
            return;
          }
          for (const frame of frames) mux.handleFrame(frame.type, frame.stream, frame.payload);
        });
        ws.on('error', () => {});
        ws.once('close', (code, reason) => {
          drop();
          writer.close();
          mux.destroy(
            code === CLOSE_HOST_OFFLINE
              ? new RelayConnectError('offline', RELAY_HOST_OFFLINE_TEXT)
              : new RelayConnectError('network', reason.length > 0 ? reason : 'Relay connection closed'),
          );
        });
        const session = { ws, mux };
        entry.session = session;
        ws.start();
        return session;
      },
      (err: unknown) => {
        drop();
        throw err;
      },
    );
    return entry;
  }
}

function raceAbort<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (signal === undefined) return promise;
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(abortError());
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (err: unknown) => {
        signal.removeEventListener('abort', onAbort);
        reject(err instanceof Error ? err : new Error(String(err)));
      },
    );
  });
}
