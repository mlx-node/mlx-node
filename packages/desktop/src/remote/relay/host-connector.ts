/**
 * The host Mac's one outbound WebSocket to its relay. Each client connection the relay announces (CONN_OPEN) gets
 * its own mux session, and each stream a client opens is handed to the gateway as if it had come in over TCP.
 */

import type { Duplex } from 'node:stream';

import type { RemoteWebSocket, WsOptions } from '../ws.js';
import { connectRelaySocket, RelayConnectError, type RelaySocketConnector } from './connect.js';
import { MuxSession } from './mux.js';
import {
  CLOSE_HOST_REPLACED,
  decodeConnOpen,
  decodeFrames,
  encodeFrame,
  FRAME_CONN_CLOSE,
  FRAME_CONN_OPEN,
  FrameWriter,
  RELAY_HOST_PATH,
} from './protocol.js';

export const RELAY_BACKOFF_BASE_MS = 1_000;
export const RELAY_BACKOFF_MAX_MS = 30_000;
/** After a daily-limit answer the relay is tried again this often (the limit resets at 00:00 UTC). */
export const RELAY_LIMIT_RETRY_MS = 15 * 60_000;
const CONNECT_TIMEOUT_MS = 15_000;
const MAX_CONNECTIONS = 64;

export type RelayHostStatus = 'connecting' | 'connected' | 'reconnecting' | 'unauthorized' | 'limit' | 'stopped';

export interface RelayConnectionMeta {
  /** How the Approve dialog, the notification and the pair-request limits name the peer. */
  peerLabel: string;
}

export interface RelayHostConnectorOptions {
  url: string;
  hostKey: string;
  allowInsecure: boolean;
  acceptConnection: (stream: Duplex, meta: RelayConnectionMeta) => void;
  onStatus?: (status: RelayHostStatus, detail: string | null) => void;
  connectSocket?: RelaySocketConnector;
  backoffBaseMs?: number;
  backoffMaxMs?: number;
  limitRetryMs?: number;
  random?: () => number;
  wsOptions?: WsOptions;
}

export interface RelayHostConnector {
  start(): void;
  stop(): void;
  getStatus(): RelayHostStatus;
  /** Client connections open through the relay right now. */
  connectionCount(): number;
}

export function relayPeerLabel(ip: string): string {
  return `${ip} through Cloudflare`;
}

export function createRelayHostConnector(opts: RelayHostConnectorOptions): RelayHostConnector {
  const connectSocket = opts.connectSocket ?? connectRelaySocket;
  const backoffBaseMs = opts.backoffBaseMs ?? RELAY_BACKOFF_BASE_MS;
  const backoffMaxMs = opts.backoffMaxMs ?? RELAY_BACKOFF_MAX_MS;
  const limitRetryMs = opts.limitRetryMs ?? RELAY_LIMIT_RETRY_MS;
  const random = opts.random ?? Math.random;

  let status: RelayHostStatus = 'stopped';
  let detail: string | null = null;
  let running = false;
  let attempt = 0;
  let generation = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let ws: RemoteWebSocket | null = null;
  let writer: FrameWriter | null = null;
  const sessions = new Map<number, MuxSession>();

  const setStatus = (next: RelayHostStatus, text: string | null): void => {
    if (status === next && detail === text) return;
    status = next;
    detail = text;
    try {
      opts.onStatus?.(next, text);
    } catch {
      // A status observer must not break the connector.
    }
  };

  const dropSessions = (reason: string): void => {
    const error = new Error(reason);
    for (const session of sessions.values()) session.destroy(error);
    sessions.clear();
  };

  const backoffDelay = (): number => {
    const exp = Math.min(attempt, 16);
    attempt += 1;
    const base = Math.min(backoffMaxMs, backoffBaseMs * 2 ** exp);
    return Math.round(base / 2 + (base / 2) * random());
  };

  const schedule = (delayMs: number): void => {
    if (!running) return;
    if (timer !== null) clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      void connect();
    }, delayMs);
    timer.unref?.();
  };

  const sendFrame = (conn: number, type: number, stream: number, payload?: Buffer): void => {
    writer?.push(encodeFrame('host', type, conn, stream, payload));
  };

  const openSession = (conn: number, ip: string): void => {
    sessions.get(conn)?.destroy(new Error('Relay connection replaced'));
    if (sessions.size >= MAX_CONNECTIONS) {
      sessions.delete(conn);
      sendFrame(conn, FRAME_CONN_CLOSE, 0);
      return;
    }
    const peerLabel = relayPeerLabel(ip);
    const session = new MuxSession({
      role: 'host',
      sendFrame: (type, stream, payload) => sendFrame(conn, type, stream, payload),
      onStream: (stream) => {
        try {
          opts.acceptConnection(stream, { peerLabel });
        } catch {
          stream.destroy();
        }
      },
    });
    sessions.set(conn, session);
  };

  const onMessage = (socket: RemoteWebSocket, data: string | Buffer, isBinary: boolean): void => {
    if (!isBinary || typeof data === 'string') {
      socket.terminate();
      return;
    }
    let frames;
    try {
      frames = decodeFrames('host', data);
    } catch {
      socket.terminate();
      return;
    }
    for (const frame of frames) {
      if (frame.type === FRAME_CONN_OPEN) {
        const meta = decodeConnOpen(frame.payload);
        openSession(frame.conn, meta?.ip ?? 'unknown');
        continue;
      }
      const session = sessions.get(frame.conn);
      if (frame.type === FRAME_CONN_CLOSE) {
        session?.destroy(new Error('The client left the relay'));
        sessions.delete(frame.conn);
        continue;
      }
      if (session === undefined) {
        sendFrame(frame.conn, FRAME_CONN_CLOSE, 0);
        continue;
      }
      session.handleFrame(frame.type, frame.stream, frame.payload);
    }
  };

  const connect = async (): Promise<void> => {
    if (!running) return;
    const gen = ++generation;
    if (status !== 'reconnecting' && status !== 'limit' && status !== 'unauthorized') setStatus('connecting', null);
    let socket: RemoteWebSocket;
    try {
      socket = await connectSocket({
        url: opts.url,
        path: RELAY_HOST_PATH,
        headers: { Authorization: `Bearer ${opts.hostKey}` },
        allowInsecure: opts.allowInsecure,
        timeoutMs: CONNECT_TIMEOUT_MS,
        ...(opts.wsOptions !== undefined ? { wsOptions: opts.wsOptions } : {}),
      });
    } catch (err) {
      if (!running || gen !== generation) return;
      const failure = err instanceof RelayConnectError ? err : new RelayConnectError('network', String(err));
      if (failure.kind === 'limit') {
        setStatus('limit', failure.message);
        schedule(limitRetryMs);
      } else if (failure.kind === 'unauthorized') {
        setStatus('unauthorized', failure.message);
        schedule(backoffMaxMs);
      } else {
        setStatus('reconnecting', failure.message);
        schedule(backoffDelay());
      }
      return;
    }
    if (!running || gen !== generation) {
      socket.terminate();
      return;
    }
    attempt = 0;
    ws = socket;
    const frameWriter = new FrameWriter({ send: (message) => socket.send(message) });
    writer = frameWriter;
    socket.on('message', (data, isBinary) => onMessage(socket, data, isBinary));
    socket.on('error', () => {});
    socket.once('close', (code, reason) => {
      frameWriter.close();
      if (ws !== socket) return;
      ws = null;
      writer = null;
      dropSessions('The relay connection closed');
      if (!running) return;
      const text = code === CLOSE_HOST_REPLACED ? 'Another connection replaced this one.' : reason || null;
      setStatus('reconnecting', text);
      schedule(backoffDelay());
    });
    socket.start();
    setStatus('connected', null);
  };

  return {
    start(): void {
      if (running) return;
      running = true;
      attempt = 0;
      void connect();
    },

    stop(): void {
      if (!running && status === 'stopped') return;
      running = false;
      generation += 1;
      if (timer !== null) clearTimeout(timer);
      timer = null;
      const socket = ws;
      ws = null;
      writer?.close();
      writer = null;
      dropSessions('Relay stopped');
      if (socket !== null && socket.readyState === 'open') socket.close(1000, 'stopped');
      else socket?.terminate();
      setStatus('stopped', null);
    },

    getStatus(): RelayHostStatus {
      return status;
    },

    connectionCount(): number {
      return sessions.size;
    },
  };
}
