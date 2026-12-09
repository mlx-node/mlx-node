/**
 * The WebSocket to a relay, for the host leg (`/v1/host`) and the client leg (`/v1/connect`). The relay's own TLS
 * is checked against the system's certificate authorities; Portato's PQ TLS runs inside the streams on top.
 */

import { connectWebSocket, WebSocketUpgradeError, type RemoteWebSocket, type WsOptions } from '../ws.js';
import { parseRelayUrl } from './address.js';
import {
  MAX_HOST_LEG_MESSAGE_BYTES,
  MAX_MESSAGE_BYTES,
  RELAY_HOST_PATH,
  RELAY_PROTOCOL_HEADER,
  RELAY_PROTOCOL_VERSION,
} from './protocol.js';

/** workers.dev turns away requests that carry a library's default User-Agent (Cloudflare error 1010). */
export const RELAY_USER_AGENT = 'Portato (+https://portato.si)';

export const RELAY_DAILY_LIMIT_TEXT = 'daily-limit';

export type RelayConnectErrorKind = 'unauthorized' | 'limit' | 'offline' | 'protocol' | 'network';

export class RelayConnectError extends Error {
  readonly kind: RelayConnectErrorKind;
  readonly statusCode: number | null;

  constructor(kind: RelayConnectErrorKind, message: string, statusCode: number | null = null) {
    super(message);
    this.name = 'RelayConnectError';
    this.kind = kind;
    this.statusCode = statusCode;
  }
}

export interface RelaySocketOptions {
  url: string;
  path: string;
  headers: Record<string, string>;
  allowInsecure: boolean;
  timeoutMs: number;
  signal?: AbortSignal;
  wsOptions?: WsOptions;
}

/**
 * The socket reads nothing until `ws.start()`: the relay can send a CONN_OPEN in the same read as its 101 answer,
 * and a frame emitted before the caller's handlers are on is lost.
 */
export type RelaySocketConnector = (opts: RelaySocketOptions) => Promise<RemoteWebSocket>;

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Maps a failed relay upgrade to what it means for the user. */
export function classifyRelayError(err: unknown): RelayConnectError {
  if (err instanceof RelayConnectError) return err;
  if (err instanceof WebSocketUpgradeError) {
    const status = err.statusCode;
    if (status === 401 || status === 403) {
      return new RelayConnectError('unauthorized', 'Cloudflare turned down the relay key.', status);
    }
    if (status === 429 || err.bodyStart.includes('1027') || err.bodyStart.includes(RELAY_DAILY_LIMIT_TEXT)) {
      return new RelayConnectError('limit', "Cloudflare's free daily limit is used up.", status);
    }
    if (status === 404) {
      return new RelayConnectError('offline', 'The relay is not on Cloudflare (HTTP 404).', status);
    }
    return new RelayConnectError('protocol', `The relay answered HTTP ${String(status)}.`, status);
  }
  return new RelayConnectError('network', errorText(err));
}

export const connectRelaySocket: RelaySocketConnector = async (opts) => {
  const parts = parseRelayUrl(opts.url, opts.allowInsecure);
  if (parts === null) throw new RelayConnectError('protocol', 'Not a relay address.');
  let connected;
  try {
    connected = await connectWebSocket({
      host: parts.host,
      port: parts.port,
      path: opts.path,
      tls: parts.secure ? { servername: parts.host, ALPNProtocols: ['http/1.1'] } : false,
      headers: {
        'User-Agent': RELAY_USER_AGENT,
        [RELAY_PROTOCOL_HEADER]: RELAY_PROTOCOL_VERSION,
        ...opts.headers,
      },
      timeoutMs: opts.timeoutMs,
      ...(opts.signal !== undefined ? { signal: opts.signal } : {}),
      manualStart: true,
      wsOptions: {
        ...opts.wsOptions,
        maxPayloadBytes: opts.path === RELAY_HOST_PATH ? MAX_HOST_LEG_MESSAGE_BYTES : MAX_MESSAGE_BYTES,
      },
    });
  } catch (err) {
    throw classifyRelayError(err);
  }
  const version = connected.headers[RELAY_PROTOCOL_HEADER];
  if (version !== undefined && version !== RELAY_PROTOCOL_VERSION) {
    connected.ws.terminate();
    throw new RelayConnectError('protocol', 'The relay speaks another protocol version.');
  }
  return connected.ws;
};
