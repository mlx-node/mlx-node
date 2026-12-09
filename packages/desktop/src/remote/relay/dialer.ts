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
/** How long a shared relay connection may take to open, whatever deadline its first caller had. */
export const RELAY_UPGRADE_TIMEOUT_MS = 10_000;
/**
 * How long a dial may take to get through the relay (its upgrade, then TLS through it), or the caller's time left
 * when that is shorter; with no deadline, also the direct try after a slow probe and a failed relay. Once TLS is up
 * the stream has no timer.
 */
export const RELAY_SETUP_TIMEOUT_MS = 15_000;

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
   * A secured connection to the Mac. Direct goes first while the Mac is near, when no recent dial picked the relay,
   * or when the last direct try is {@link PATH_CACHE_MS} old; a direct try (TCP and TLS together at most
   * {@link DIRECT_PROBE_MS}) that fails at any step (TCP, TLS, PQ, pin) moves on to the relay within the same
   * deadline. A path is cached only once `secure` has passed on it. Outcomes count in the order their dials started,
   * except that a relay reached with no direct try never replaces a direct path or outranks another dial, and a dial
   * that gave up at its own abort or deadline outranks none.
   */
  connect<T>(route: DialRoute, timeoutMs: number, secure: SecureStream<T>, signal?: AbortSignal): Promise<T>;
  /** Drops the cached path, so the next dial chooses again; dials already under way do not bring it back. */
  forget(hostId: string | null): void;
  /**
   * The path of the good dial that counts last for this Mac (see `connect`); null before one, after a failed dial, and
   * for a Mac without a relay.
   */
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
  const directTriedAt = new Map<string, number>();
  let dials = 0;
  /** The start order of the latest dial whose outcome outranks the dials that started before it. */
  const outcomeDial = new Map<string, number>();

  const outranked = (hostId: string, dial: number): boolean => (outcomeDial.get(hostId) ?? 0) > dial;

  const claim = (hostId: string, dial: number): boolean => {
    if (outranked(hostId, dial)) return false;
    outcomeDial.set(hostId, dial);
    return true;
  };

  const setLast = (hostId: string, path: RemotePath | null): void => {
    const before = lastPath.get(hostId) ?? null;
    if (path === null) lastPath.delete(hostId);
    else lastPath.set(hostId, path);
    if (before !== path) opts.onPathChange?.(hostId, path);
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

  /** `skippedDirect`: reached through the relay with no direct try, which says nothing about the direct path. */
  const remember = (hostId: string | null, path: RemotePath, dial: number, skippedDirect = false): void => {
    if (hostId === null) return;
    if (skippedDirect) {
      if (outranked(hostId, dial) || cachedPath(hostId) === 'direct') return;
    } else if (!claim(hostId, dial)) return;
    cache.set(hostId, { path, until: now() + pathCacheMs });
    setLast(hostId, path);
  };

  /** `gaveUp`: the dial's own abort or deadline ended it, which says nothing about the paths. */
  const clear = (hostId: string | null, dial: number, gaveUp = false): void => {
    if (hostId === null || (gaveUp ? outranked(hostId, dial) : !claim(hostId, dial))) return;
    cache.delete(hostId);
    directTriedAt.delete(hostId);
    setLast(hostId, null);
  };

  /**
   * A cached relay skips direct only until the last direct try is a cache length old, or after now when the clock
   * stepped back; relay successes do not count.
   */
  const directDue = (hostId: string | null): boolean => {
    if (cachedPath(hostId) !== 'relay') return true;
    const triedAt = hostId === null ? undefined : directTriedAt.get(hostId);
    return triedAt === undefined || now() < triedAt || now() - triedAt >= pathCacheMs;
  };

  return {
    async connect<T>(route: DialRoute, timeoutMs: number, secure: SecureStream<T>, signal?: AbortSignal): Promise<T> {
      dials += 1;
      const dial = dials;
      const startedAt = now();
      const remaining = (): number => (timeoutMs > 0 ? Math.max(1, timeoutMs - (now() - startedAt)) : 0);
      const hasDirect = route.host.length > 0 && Number.isInteger(route.port) && route.port >= 1 && route.port <= 65535;
      if (route.relay === null) {
        if (!hasDirect) throw new Error('The other device has no address to connect to.');
        clear(route.hostId, dial);
        const socket = await connectDirect(route.host, route.port, timeoutMs, signal);
        return await secure(socket, 'direct', remaining());
      }

      let cut = false;
      /** Direct TCP then TLS within the deadline; a `capMs` timer ends the try sooner and sets `cut`. */
      const tryDirect = async (capMs: number): Promise<T> => {
        if (route.hostId !== null) directTriedAt.set(route.hostId, now());
        const cap = new AbortController();
        let stream: Duplex | null = null;
        const timer =
          capMs > 0
            ? setTimeout(() => {
                cut = true;
                cap.abort();
                stream?.destroy();
              }, capMs)
            : null;
        timer?.unref();
        try {
          const stop = signal === undefined ? cap.signal : AbortSignal.any([signal, cap.signal]);
          stream = await connectDirect(route.host, route.port, remaining(), stop);
          if (cap.signal.aborted) {
            stream.destroy();
            throw new Error('Direct connection timed out');
          }
          return await secure(stream, 'direct', remaining());
        } finally {
          if (timer !== null) clearTimeout(timer);
        }
      };

      const probeCap = (): number => (timeoutMs > 0 ? Math.min(directProbeMs, remaining()) : directProbeMs);
      let directFailed = false;
      const nearby = route.hostId !== null && opts.isNearby(route.hostId);
      const probed = hasDirect && (nearby || directDue(route.hostId));
      if (probed) {
        // The direct try is a probe even while Bonjour sees the Mac: a firewall that drops packets to its port must
        // still leave the relay its time.
        try {
          const secured = await tryDirect(probeCap());
          remember(route.hostId, 'direct', dial);
          return secured;
        } catch (err) {
          if (signal?.aborted === true) throw err;
          directFailed = !cut;
        }
      }

      const relayStartedAt = now();
      const relayRemaining = (): number => {
        const setupLeft = Math.max(1, RELAY_SETUP_TIMEOUT_MS - (now() - relayStartedAt));
        return timeoutMs > 0 ? Math.min(remaining(), setupLeft) : setupLeft;
      };
      try {
        const socket = await opts.relay.openStream(route.relay, relayRemaining(), signal);
        const secured = await secure(socket, 'relay', relayRemaining());
        remember(route.hostId, 'relay', dial, hasDirect && !probed);
        return secured;
      } catch (err) {
        const gaveUp = (): boolean => signal?.aborted === true || (timeoutMs > 0 && now() - startedAt >= timeoutMs);
        // A direct path that was only slow, or skipped for a cached relay, still beats a relay that is down.
        if (hasDirect && !directFailed && !gaveUp()) {
          try {
            // A try skipped for the cached relay is still a probe, and with no deadline a cut one gets the relay's setup
            // time: a dropped address, or a Mac that takes TCP but never answers TLS, would hang.
            const secured = await tryDirect(cut ? (timeoutMs > 0 ? 0 : RELAY_SETUP_TIMEOUT_MS) : probeCap());
            remember(route.hostId, 'direct', dial);
            return secured;
          } catch {
            // The relay's error is the one to show.
          }
        }
        clear(route.hostId, dial, gaveUp());
        throw err;
      }
    },

    forget(hostId: string | null): void {
      dials += 1;
      clear(hostId, dials);
    },

    pathOf(hostId: string): RemotePath | null {
      return lastPath.get(hostId) ?? null;
    },

    close(): void {
      cache.clear();
      lastPath.clear();
      directTriedAt.clear();
      outcomeDial.clear();
      opts.relay.close();
    },
  };
}

interface ClientSession {
  ws: RemoteWebSocket;
  mux: MuxSession;
  /** The error the socket's close ends its streams with. */
  closed: Promise<Error>;
}

interface SessionEntry {
  ready: Promise<ClientSession> | null;
  session: ClientSession | null;
  idleTimer: ReturnType<typeof setTimeout> | null;
  /** Ends the upgrade while it is still under way, for every waiter. */
  cancel: ((err: Error) => void) | null;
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
    // A closing socket drops what is sent on it: a stream there would stall.
    if (entry !== undefined && entry.session !== null && entry.session.ws.readyState !== 'open') {
      this._sessions.delete(key);
      entry = undefined;
    }
    if (entry === undefined) {
      entry = this._start(key, endpoint);
      this._sessions.set(key, entry);
    }
    const session = await raceDeadline(entry.ready!, timeoutMs, signal);
    if (session.ws.readyState === 'open') return session.mux.openStream();
    // It began to close as it started (a close sent with the upgrade answer): what is sent on it is dropped.
    if (this._sessions.get(key) === entry) this._sessions.delete(key);
    session.ws.terminate();
    throw await session.closed;
  }

  close(): void {
    this._closed = true;
    for (const entry of Array.from(this._sessions.values())) {
      if (entry.idleTimer !== null) clearTimeout(entry.idleTimer);
      entry.cancel?.(new RelayConnectError('network', 'Relay dialer is closed'));
      entry.session?.ws.terminate();
    }
    this._sessions.clear();
  }

  private _start(key: string, endpoint: RelayEndpoint): SessionEntry {
    const entry: SessionEntry = { ready: null, session: null, idleTimer: null, cancel: null };
    const drop = (): void => {
      if (entry.idleTimer !== null) clearTimeout(entry.idleTimer);
      entry.idleTimer = null;
      if (this._sessions.get(key) === entry) this._sessions.delete(key);
    };
    const upgrade = new AbortController();
    entry.ready = new Promise<ClientSession>((resolve, reject) => {
      const deadline = setTimeout(() => {
        entry.cancel?.(
          new RelayConnectError('network', `The relay did not answer within ${String(RELAY_UPGRADE_TIMEOUT_MS)} ms`),
        );
      }, RELAY_UPGRADE_TIMEOUT_MS);
      deadline.unref();
      entry.cancel = (err) => {
        entry.cancel = null;
        clearTimeout(deadline);
        upgrade.abort();
        drop();
        reject(err);
      };
      this._connectSocket({
        url: endpoint.url,
        path: RELAY_CONNECT_PATH,
        headers: { [RELAY_ACCESS_KEY_HEADER]: endpoint.accessKey },
        allowInsecure: this._allowInsecure(),
        timeoutMs: RELAY_UPGRADE_TIMEOUT_MS,
        signal: upgrade.signal,
        ...(this._wsOptions !== undefined ? { wsOptions: this._wsOptions } : {}),
      }).then(
        (ws) => {
          if (entry.cancel === null) {
            ws.terminate();
            return;
          }
          entry.cancel = null;
          clearTimeout(deadline);
          resolve(this._open(entry, ws, drop));
        },
        (err: unknown) => entry.cancel?.(err instanceof Error ? err : new Error(String(err))),
      );
    });
    return entry;
  }

  private _open(entry: SessionEntry, ws: RemoteWebSocket, drop: () => void): ClientSession {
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
        drop();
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
    let onClosed: (err: Error) => void = () => {};
    const closed = new Promise<Error>((resolve) => {
      onClosed = resolve;
    });
    const onClose = (code: number, reason: string): void => {
      const err =
        code === CLOSE_HOST_OFFLINE
          ? new RelayConnectError('offline', RELAY_HOST_OFFLINE_TEXT)
          : new RelayConnectError('network', reason.length > 0 ? reason : 'Relay connection closed');
      drop();
      writer.close();
      mux.destroy(err);
      onClosed(err);
    };
    ws.on('error', () => {});
    // A socket that closed before it got here emits no close.
    if (ws.readyState === 'closed') onClose(1006, '');
    else ws.once('close', onClose);
    const session = { ws, mux, closed };
    entry.session = session;
    ws.start();
    return session;
  }
}

/** `promise`, unless this caller's own deadline or signal ends its wait first; the promise itself runs on. */
function raceDeadline<T>(promise: Promise<T>, timeoutMs: number, signal: AbortSignal | undefined): Promise<T> {
  if (signal === undefined && timeoutMs <= 0) return promise;
  return new Promise<T>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const done = (): void => {
      if (timer !== null) clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
    };
    const onAbort = (): void => {
      done();
      reject(abortError());
    };
    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        done();
        reject(new RelayConnectError('network', `Relay connection timed out after ${String(timeoutMs)} ms`));
      }, timeoutMs);
      timer.unref();
    }
    signal?.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        done();
        resolve(value);
      },
      (err: unknown) => {
        done();
        reject(err instanceof Error ? err : new Error(String(err)));
      },
    );
  });
}
