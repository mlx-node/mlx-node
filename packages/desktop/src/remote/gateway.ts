/**
 * Post-quantum TLS 1.3 (`X25519MLKEM768`) Remote Host Gateway and PQ-verified
 * client pairing helpers for Portato Remote Access.
 *
 * Host endpoints:
 * - `GET  /remote/info`  — public PQ-bound host identity & capabilities
 * - `POST /remote/pair`  — single-use PIN exchange for a scoped device token
 * - `DELETE /remote/pair` — authenticated: the device ends its own pairing (Forget on the device)
 * - `POST /remote/pair/app` — authenticated, a phone with Full control: a key for another app on it, models only
 * - `POST /remote/pair/request` — ask this Mac's user to approve pairing (shows the PIN on approve)
 * - `GET  /remote/pair/request?wait=<s>` — long-poll the request's status (secret in a header)
 * - `DELETE /remote/pair/request` — the client withdraws its request
 * - `GET  /remote/ping`  — authenticated health/scope/engine status check
 * - `PUT  /remote/push`  — authenticated, a phone with Full control: where it gets its pushes
 * - `DELETE /remote/push` — authenticated: no more pushes to this device
 * - `GET  /remote/engine/live` — authenticated read-only host engine live telemetry
 * - `GET  /remote/engine/series` — authenticated read-only host engine telemetry series
 * - `*    /remote/manage/*` — authenticated engine start/stop, model list, catalog and downloads of this host, for a
 *   device of either scope; the exact calls and what their answers may hold are in `manage.ts`
 * - `*    /v1/*`, `/health`, `/v1/health` — authenticated streaming HTTP/SSE
 *   proxy to the local inference sidecar (swapping auth to sidecar token)
 * - `WS   /remote/rpc`   — authenticated control-panel `RpcPort` bridge over
 *   RFC 6455 WebSocket (`mode === 'control'` AND `device.scope === 'control'`)
 *
 * Strictly native-addon-free, Electron-import-free, and uses only Node built-ins.
 */

import http, {
  type IncomingHttpHeaders,
  type IncomingMessage,
  type OutgoingHttpHeaders,
  type ServerResponse,
} from 'node:http';
import https from 'node:https';
import type net from 'node:net';
import type { Duplex } from 'node:stream';
import tls from 'node:tls';

import type {
  DeviceKind,
  HostSharingMode,
  PairRequestStatus,
  RemoteHostApiRequest,
  RemoteHostEngine,
  RemoteScope,
  RpcPort,
} from '@mlx-node/dashboard';

import { parseDeviceKindField } from './device-kind.js';
import { dialVerifiedPqTls, hostHeaderFor, type RemoteRoute } from './dial.js';
import {
  type HostControlOutcome,
  type HostEngineOff,
  isMutation,
  isRemoteHostEngine,
  MANAGE_PREFIX,
  manageFailure,
  manageRoute,
  manageTakesBody,
  MAX_MANAGE_BODY_BYTES,
  MAX_MANAGE_RESPONSE_BYTES,
  parseManageRequest,
  projectManageReply,
} from './manage.js';
import {
  computePairingPinProof,
  createPqTlsServerOptions,
  fingerprintsEqual,
  formatShortCode,
  normalizeShortCode,
  PQ_TLS_GROUP,
  verifyCertBinding,
  verifyPqServerSocket,
  type HostIdentity,
} from './pq-tls.js';
import { parsePushRegistration } from './push.js';
import { allowInsecureRelay, isRelayKey, parseRelayUrl, type RelayEndpoint } from './relay/address.js';
import type { RemotePath } from './relay/dialer.js';
import {
  isPairedApp,
  parsePeerHostId,
  type AuthenticatedDevice,
  type NewPairedDevice,
  type PairRequestClientView,
  type RemoteStore,
} from './store.js';
import { acceptWebSocketUpgrade, createWsRpcPort, rejectHttpUpgrade, type WsOptions } from './ws.js';

const MAX_PAIR_BODY_BYTES = 16 * 1024;
const MAX_CLIENT_INFO_BYTES = 64 * 1024;
const DEFAULT_CLIENT_MAX_RESPONSE_BYTES = 1024 * 1024;
const DEFAULT_CLIENT_TIMEOUT_MS = 10_000;
const SERVER_HEADERS_TIMEOUT_MS = 30_000;
const MAX_ENGINE_SERIES_BUCKETS = 2000;
const MAX_CONCURRENT_ENGINE_TELEMETRY = 8;
/** From the request's headers to its answer, a slow body included: one device never holds another's share. */
const MAX_MANAGE_CALLS_PER_DEVICE = 8;
/** Calls into the host's runtime at once, from every device. */
const MAX_CONCURRENT_MANAGE_CALLS = 24;
const MANAGE_BODY_TIMEOUT_MS = 5_000;
const MAX_PUSH_BODY_BYTES = 4 * 1024;
const PUSH_BODY_TIMEOUT_MS = 5_000;
const MAX_PAIR_APP_BODY_BYTES = 4 * 1024;
const PAIR_APP_BODY_TIMEOUT_MS = 5_000;
const INTEGER_QUERY_RE = /^-?\d+$/;

/** The request secret travels only in this header, never in a URL, so it never lands in a log. */
export const PAIR_REQUEST_SECRET_HEADER = 'x-portato-pair-request';
/** The client's current Name, UTF-8 percent-encoded, on every authenticated call. */
/** `deviceKind` in both pairing requests of a phone or a tablet. */
export const MOBILE_DEVICE_KIND = 'mobile';
export const DEVICE_NAME_HEADER = 'x-portato-device-name';
/** The client's own host id on every authenticated call. A label only: it never gives access. */
export const DEVICE_HOST_ID_HEADER = 'x-portato-device-host-id';
/** Answers before common idle cutoffs on the way; the client simply polls again. */
export const MAX_PAIR_REQUEST_WAIT_S = 25;
/** The client polls one at a time; two allow a retry overlap. Bounds sockets an unauthenticated caller holds. */
const MAX_WAITS_PER_PAIR_REQUEST = 2;
/** Store and timer clocks can differ by a millisecond; wake just after the expiry, not before it. */
const PAIR_REQUEST_DEADLINE_SLACK_MS = 5;
const MAX_PAIR_REQUEST_BODY_BYTES = 4 * 1024;
const PAIR_REQUEST_STATUSES: readonly PairRequestStatus[] = [
  'pending',
  'approved',
  'denied',
  'expired',
  'cancelled',
  'paired',
];

const HOP_BY_HOP_HEADERS = new Set([
  'connection',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'proxy-connection',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade',
  'http2-settings',
]);

// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

export interface InferenceTarget {
  url: string;
  authToken: string;
}

/** What this Mac tells a Portato host about itself, read when each request is sent. */
export interface DeviceLabels {
  name: string;
  hostId: string | null;
}

export interface RemoteHostInfoResponse {
  version: 1;
  hostId: string;
  name: string;
  certFingerprint256: string;
  identityPubKeyPem: string;
  certBindingSignature: string;
  shortCode: string;
  pqGroup: string;
  capabilities: RemoteScope[];
  pairingOpen: boolean;
}

export interface PairCompletionResult {
  deviceId: string;
  deviceToken: string;
  scope: RemoteScope;
  hostId: string;
  name: string;
  certFingerprint256: string;
  identityPubKeyPem: string;
  certBindingSignature: string;
  shortCode: string;
  pqGroup: string;
  /** The host's relay; null when it has none, absent when it cannot read it. */
  relay?: RelayEndpoint | null;
  /** Null from a host that does not send one (Portato 0.0.31). */
  deviceKind: DeviceKind | null;
  path: RemotePath;
}

export interface RemotePingResponse {
  ok: true;
  hostId: string;
  name: string;
  scope: RemoteScope;
  pqGroup: string;
  engineRunning: boolean;
  /** Absent from a host that does not say it (Portato 0.0.32 and older). */
  engine?: RemoteHostEngine;
  /**
   * The host's relay; null when it has none. Absent while it has one whose keys it cannot read now, so a client keeps
   * the relay it saved: a client paired only through the relay would have no way back to learn it again.
   */
  relay?: RelayEndpoint | null;
  /** Absent from a host that does not send one (Portato 0.0.31). */
  deviceKind?: DeviceKind;
  /** For a phone or a tablet only: whether this host has its push registration. */
  push?: boolean;
  /** For a phone or a tablet only: a registration here can have `tells`, and Personal's messages go there. */
  tells?: true;
  /** Whether this host sends view trees (its generated UI engine loads). Absent while the host does not know yet. */
  ui?: boolean;
}

export interface RemotePingResult extends RemotePingResponse {
  path: RemotePath;
}

export interface RemoteGatewayOptions {
  identity: HostIdentity;
  store: RemoteStore;
  getMode: () => HostSharingMode;
  getHostName: () => string;
  port: number;
  host?: string;
  getInferenceTarget: () => InferenceTarget | null;
  /** Why {@link getInferenceTarget} answers null, for a paired device. */
  getEngineState?: () => HostEngineOff;
  /**
   * Sends one allowed `/remote/manage/*` call to this host's own runtime. `stillAllowed` is asked right before the send,
   * which can wait for the runtime to come up.
   */
  callRuntime?: (request: RemoteHostApiRequest, stillAllowed: () => boolean) => Promise<HostControlOutcome>;
  openControlPort?: () => Promise<RpcPort | null>;
  getEngineLive?: () => Promise<unknown>;
  getEngineSeries?: (query: { from: number; to: number; bucketMs: number }) => Promise<unknown>;
  onConnectionsChange?: (connectedDeviceIds: ReadonlySet<string>, count: number) => void;
  wsOptions?: WsOptions;
  /** The relay paired devices are told about in pair and ping replies. */
  getRelay?: () => RelayEndpoint | null;
  /** What this host is, told to paired devices in pair and ping replies. */
  getDeviceKind?: () => DeviceKind;
  /** Whether this host sends view trees, told in ping replies; undefined while unknown. */
  getUi?: () => boolean | undefined;
}

export interface AcceptedConnectionMeta {
  /** How the Approve dialog, the notification and the per-address pair-request limits name the peer. */
  peerLabel: string;
}

const RELAY_HANDSHAKE_TIMEOUT_MS = 30_000;

export type GatewayBoundFamily = 'dual' | 'ipv4' | 'ipv6';

export interface RemoteGateway {
  start(): Promise<{ port: number }>;
  stop(): Promise<void>;
  disconnectDevice(deviceId: string): void;
  /** Ends the control sessions of computers: the host shares its engine only now, which does not limit a phone. */
  disconnectControlSessions(): void;
  getConnectedDeviceIds(): ReadonlySet<string>;
  getActiveConnectionCount(): number;
  getBoundPort(): number | null;
  getBoundFamily(): GatewayBoundFamily | null;
  /** Serves a byte stream that did not come in over the TCP listener (a stream through the relay). */
  acceptConnection(stream: Duplex, meta: AcceptedConnectionMeta): void;
}

export interface VerifiedPqTlsConnection {
  socket: tls.TLSSocket;
  protocol: string;
  pqGroup: string;
  fingerprint256: string;
  path: RemotePath;
}

export interface PqTlsSocketOptions {
  /** Empty when the host is known only by its relay. */
  host: string;
  port: number;
  expectedFingerprint256?: string;
  servername?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
  via?: RemoteRoute | null;
}

export interface PqTlsHttpRequestOptions {
  host: string;
  port: number;
  method: string;
  path: string;
  headers?: Record<string, string>;
  body?: string | Buffer;
  expectedFingerprint256?: string;
  servername?: string;
  timeoutMs?: number;
  maxResponseBytes?: number;
  signal?: AbortSignal;
  via?: RemoteRoute | null;
  /** Called once the host is verified and the request goes out: a failure after it leaves the outcome unknown. */
  onSend?: () => void;
}

export interface PqTlsHttpResponse {
  statusCode: number;
  headers: IncomingHttpHeaders;
  body: Buffer;
  pqGroup: string;
  fingerprint256: string;
  path: RemotePath;
}

export interface FetchRemoteHostInfoOptions {
  host: string;
  port: number;
  expectedFingerprint256?: string;
  timeoutMs?: number;
  via?: RemoteRoute | null;
}

export interface PairWithRemoteHostOptions {
  host: string;
  port: number;
  pin: string;
  deviceName: string;
  deviceHostId?: string;
  scope?: RemoteScope;
  expectedShortCode?: string;
  expectedHostId?: string;
  expectedFingerprint256?: string;
  timeoutMs?: number;
  /** The secret of the approved pair request the PIN was shown for. */
  requestSecret?: string;
  via?: RemoteRoute | null;
}

export interface RequestRemotePairingOptions {
  host: string;
  port: number;
  deviceName: string;
  deviceHostId?: string;
  requestSecret: string;
  expectedHostId?: string;
  timeoutMs?: number;
  /** Called with the verified certificate just before the request is sent, so a lost answer can still be withdrawn. */
  onSend?: (certFingerprint256: string) => void;
  via?: RemoteRoute | null;
}

/** A verified host that accepted the request. Carries no verification code: the user must type it. */
export interface RemotePairRequestAccepted {
  hostId: string;
  name: string;
  certFingerprint256: string;
  expiresAt: number;
}

export interface RemotePairRequestTarget {
  host: string;
  port: number;
  /** From the verified `/remote/info` the request was sent after. */
  certFingerprint256: string;
  requestSecret: string;
  timeoutMs?: number;
  signal?: AbortSignal;
  via?: RemoteRoute | null;
}

export interface RemotePairRequestStatusResponse {
  status: PairRequestStatus;
  pinExpiresAt: number | null;
}

export interface PingRemoteHostOptions {
  host: string;
  port: number;
  certFingerprint256: string;
  deviceToken: string;
  labels: DeviceLabels;
  timeoutMs?: number;
  via?: RemoteRoute | null;
}

export class RemoteGatewayHttpError extends Error {
  readonly statusCode: number;

  constructor(statusCode: number, message: string) {
    super(message);
    this.name = 'RemoteGatewayHttpError';
    this.statusCode = statusCode;
  }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isRemoteScopeValue(value: unknown): value is RemoteScope {
  return value === 'inference' || value === 'control';
}

function isPairRequestStatusValue(value: unknown): value is PairRequestStatus {
  return typeof value === 'string' && PAIR_REQUEST_STATUSES.includes(value as PairRequestStatus);
}

function isOpenPairRequestStatus(status: PairRequestStatus): boolean {
  return status === 'pending' || status === 'approved';
}

/** The peer address as a user reads it: IPv4-mapped IPv6 (`::ffff:192.168.1.20`) becomes plain IPv4. */
function formatPeerAddress(raw: string | undefined): string {
  if (typeof raw !== 'string' || raw.length === 0) return 'unknown';
  const mappedPrefix = '::ffff:';
  if (raw.toLowerCase().startsWith(mappedPrefix) && raw.includes('.')) {
    return raw.slice(mappedPrefix.length);
  }
  return raw;
}

function isAborted(signal: AbortSignal | undefined): boolean {
  return signal !== undefined && signal.aborted;
}

function pairRequestStatusBody(view: PairRequestClientView): Record<string, unknown> {
  return {
    status: view.status,
    ...(view.pinExpiresAt !== null ? { pinExpiresAt: view.pinExpiresAt } : {}),
  };
}

function sendJson(res: ServerResponse, statusCode: number, payload: unknown, extraHeaders?: OutgoingHttpHeaders): void {
  if (res.writableEnded || res.destroyed) return;
  const body = Buffer.from(JSON.stringify(payload), 'utf8');
  res.writeHead(statusCode, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': String(body.length),
    'cache-control': 'no-store',
    ...extraHeaders,
  });
  res.end(body);
}

function singleHeaderValue(value: string | string[] | undefined): string | null {
  if (typeof value === 'string') return value;
  if (Array.isArray(value) && value.length === 1) return value[0] ?? null;
  return null;
}

function extractDeviceToken(headers: IncomingHttpHeaders): string | null {
  const auth = singleHeaderValue(headers.authorization);
  if (auth !== null) {
    const match = /^Bearer\s+(.+)$/i.exec(auth.trim());
    if (match !== null) {
      const token = match[1]!.trim();
      if (token.length > 0) return token;
    }
  }
  const apiKey = singleHeaderValue(headers['x-api-key']);
  if (apiKey !== null) {
    const trimmed = apiKey.trim();
    if (trimmed.length > 0) return trimmed;
  }
  return null;
}

/** The bearer credential of a paired device plus the labels the host keeps up to date from it. */
export function deviceAuthHeaders(deviceToken: string, labels: DeviceLabels | null): Record<string, string> {
  const headers: Record<string, string> = { authorization: `Bearer ${deviceToken}` };
  if (labels !== null) {
    headers[DEVICE_NAME_HEADER] = encodeURIComponent(labels.name);
    if (labels.hostId !== null) headers[DEVICE_HOST_ID_HEADER] = labels.hostId;
  }
  return headers;
}

function percentDecodedHeader(value: string | string[] | undefined): string | null {
  const raw = singleHeaderValue(value);
  if (raw === null) return null;
  try {
    return decodeURIComponent(raw);
  } catch {
    return null;
  }
}

function parseConnectionHeaderTokens(headerValue: string | string[] | undefined): Set<string> {
  const tokens = new Set<string>();
  const combined = Array.isArray(headerValue) ? headerValue.join(',') : headerValue;
  if (typeof combined !== 'string') return tokens;
  for (const part of combined.split(',')) {
    const token = part.trim().toLowerCase();
    if (token.length > 0) tokens.add(token);
  }
  return tokens;
}

function buildProxyRequestHeaders(
  incomingHeaders: IncomingHttpHeaders,
  upstreamAuthToken: string,
): OutgoingHttpHeaders {
  const connectionListed = parseConnectionHeaderTokens(incomingHeaders.connection);
  const out: OutgoingHttpHeaders = {};

  for (const [rawName, value] of Object.entries(incomingHeaders)) {
    if (value === undefined) continue;
    const lower = rawName.toLowerCase();
    if (
      lower === 'host' ||
      lower === 'authorization' ||
      lower === 'x-api-key' ||
      lower === DEVICE_NAME_HEADER ||
      lower === DEVICE_HOST_ID_HEADER ||
      HOP_BY_HOP_HEADERS.has(lower) ||
      connectionListed.has(lower)
    ) {
      continue;
    }
    out[lower] = value;
  }

  if (upstreamAuthToken.length > 0) {
    out['x-api-key'] = upstreamAuthToken;
  }
  return out;
}

function buildProxyResponseHeaders(upstreamHeaders: IncomingHttpHeaders): OutgoingHttpHeaders {
  const connectionListed = parseConnectionHeaderTokens(upstreamHeaders.connection);
  const out: OutgoingHttpHeaders = {};

  for (const [rawName, value] of Object.entries(upstreamHeaders)) {
    if (value === undefined) continue;
    const lower = rawName.toLowerCase();
    if (HOP_BY_HOP_HEADERS.has(lower) || connectionListed.has(lower)) {
      continue;
    }
    out[lower] = value;
  }
  return out;
}

type ReadJsonBodyResult = { ok: true; data: unknown } | { ok: false; status: 400 | 408 | 413; error: string };

function readJsonBody(req: IncomingMessage, maxBytes: number, timeoutMs = 0): Promise<ReadJsonBodyResult> {
  return new Promise<ReadJsonBodyResult>((resolve) => {
    const declaredLength = singleHeaderValue(req.headers['content-length']);
    if (declaredLength !== null) {
      const parsedLength = Number(declaredLength);
      if (Number.isFinite(parsedLength) && parsedLength > maxBytes) {
        req.resume();
        resolve({ ok: false, status: 413, error: `Request body exceeds ${String(maxBytes)} byte limit.` });
        return;
      }
    }

    const chunks: Buffer[] = [];
    let totalBytes = 0;
    let settled = false;

    const timer =
      timeoutMs > 0
        ? setTimeout(() => {
            req.pause();
            finish({ ok: false, status: 408, error: 'The request body did not arrive in time.' });
          }, timeoutMs)
        : null;

    const finish = (result: ReadJsonBodyResult): void => {
      if (settled) return;
      settled = true;
      if (timer !== null) clearTimeout(timer);
      req.off('data', onData);
      req.off('end', onEnd);
      req.off('error', onError);
      req.off('aborted', onAborted);
      resolve(result);
    };

    const onData = (chunk: Buffer | string): void => {
      const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk;
      totalBytes += buf.length;
      if (totalBytes > maxBytes) {
        req.pause();
        finish({ ok: false, status: 413, error: `Request body exceeds ${String(maxBytes)} byte limit.` });
        return;
      }
      chunks.push(buf);
    };

    const onEnd = (): void => {
      const raw = Buffer.concat(chunks, totalBytes).toString('utf8');
      if (raw.trim().length === 0) {
        finish({ ok: false, status: 400, error: 'Request body must be a JSON object.' });
        return;
      }
      try {
        const parsed: unknown = JSON.parse(raw);
        finish({ ok: true, data: parsed });
      } catch {
        finish({ ok: false, status: 400, error: 'Request body is not valid JSON.' });
      }
    };

    const onError = (): void => {
      finish({ ok: false, status: 400, error: 'Failed to read request body.' });
    };

    const onAborted = (): void => {
      finish({ ok: false, status: 400, error: 'Request body stream was aborted.' });
    };

    req.on('data', onData);
    req.once('end', onEnd);
    req.once('error', onError);
    req.once('aborted', onAborted);
  });
}

/** A request with no body, as its headers declare it: the parser reads none without one of the two. */
function declaresBody(headers: IncomingHttpHeaders): boolean {
  const length = headers['content-length'];
  return headers['transfer-encoding'] !== undefined || (length !== undefined && length !== '0');
}

/** What the key of an app may ask the engine. It also exposes calls that unload the models of everybody. */
const APP_ENGINE_CALLS: ReadonlySet<string> = new Set(['GET /v1/models', 'GET /v1/health', 'POST /v1/messages']);

/** `/v1/models/refresh` is for this host's own app. */
function isInferenceProxyPath(pathname: string): boolean {
  if (pathname === '/v1/models/refresh') return false;
  return pathname === '/health' || pathname === '/v1/health' || pathname === '/v1' || pathname.startsWith('/v1/');
}

function parseStrictQueryInt(searchParams: URLSearchParams, name: string): number | null {
  const values = searchParams.getAll(name);
  if (values.length !== 1) return null;
  const raw = values[0]!;
  if (!INTEGER_QUERY_RE.test(raw)) return null;
  const parsed = Number(raw);
  if (!Number.isSafeInteger(parsed)) return null;
  return parsed;
}

function sanitizeEngineLivePayload(payload: Record<string, unknown>): Record<string, unknown> {
  const sanitized: Record<string, unknown> = {
    ...payload,
    supervisor: null,
  };
  if (Array.isArray(payload.processes)) {
    sanitized.processes = payload.processes.map((proc) => {
      if (!isRecord(proc)) return proc;
      if (!Array.isArray(proc.turns)) return { ...proc };
      return {
        ...proc,
        turns: proc.turns.map((turn) => (isRecord(turn) ? { ...turn, clientSession: null } : turn)),
      };
    });
  }
  return sanitized;
}

/** A relay reply field, or null when it is missing or not a relay this Mac may use. */
function parseRelayField(value: unknown): RelayEndpoint | null {
  if (!isRecord(value) || !isRelayKey(value.accessKey)) return null;
  const relay = parseRelayUrl(value.url, allowInsecureRelay());
  return relay === null ? null : { url: relay.url, accessKey: value.accessKey };
}

function parseErrorMessageFromBody(body: Buffer, fallback: string): string {
  if (body.length === 0) return fallback;
  try {
    const parsed: unknown = JSON.parse(body.toString('utf8'));
    if (isRecord(parsed)) {
      if (isRecord(parsed.error) && typeof parsed.error.message === 'string' && parsed.error.message.length > 0) {
        return parsed.error.message;
      }
      if (typeof parsed.error === 'string' && parsed.error.length > 0) {
        return parsed.error;
      }
      if (typeof parsed.message === 'string' && parsed.message.length > 0) {
        return parsed.message;
      }
    }
  } catch {
    // Non-JSON error body; fall through to fallback.
  }
  return fallback;
}

// ---------------------------------------------------------------------------
// Remote Host Gateway Server
// ---------------------------------------------------------------------------

interface ActiveControlSession {
  deviceId: string;
  mobile: boolean;
  terminate: () => void;
  closeControlDisabled: () => void;
}

interface PendingControlUpgrade {
  deviceId: string;
  mobile: boolean;
  abort: (statusCode: number, message: string) => void;
}

interface ActiveProxyCall {
  deviceId: string;
  abort: () => void;
}

export function createRemoteGateway(opts: RemoteGatewayOptions): RemoteGateway {
  const { identity, store, getMode, getHostName, getInferenceTarget } = opts;
  const listenHost = opts.host ?? '::';

  const activeSockets = new Set<net.Socket>();
  const peerLabels = new WeakMap<object, string>();
  const relayReplyField = (): { relay?: RelayEndpoint | null } => {
    const relay = opts.getRelay?.() ?? null;
    if (relay !== null) return { relay: { url: relay.url, accessKey: relay.accessKey } };
    return store.getCloudflareConfig() === null ? { relay: null } : {};
  };
  const deviceKindReplyField = (): { deviceKind?: DeviceKind } => {
    const deviceKind = opts.getDeviceKind?.();
    return deviceKind === undefined ? {} : { deviceKind };
  };
  const uiReplyField = (): { ui?: boolean } => {
    const ui = opts.getUi?.();
    return ui === undefined ? {} : { ui };
  };
  const activeSessions = new Set<ActiveControlSession>();
  const pendingUpgrades = new Set<PendingControlUpgrade>();
  const activeProxyCalls = new Set<ActiveProxyCall>();

  let boundPort: number | null = null;
  let boundFamily: GatewayBoundFamily | null = null;
  let started = false;
  let stopping = false;
  let activeEngineTelemetryCalls = 0;
  let activeManageCalls = 0;
  const manageCallsByDevice = new Map<string, number>();

  const engineReplyField = (): { engine?: RemoteHostEngine } => {
    if (opts.getEngineState === undefined) return {};
    return { engine: getInferenceTarget() !== null ? 'running' : opts.getEngineState() };
  };

  const notifyConnectionsChange = (): void => {
    if (opts.onConnectionsChange === undefined) return;
    const ids = new Set<string>();
    for (const session of activeSessions) {
      ids.add(session.deviceId);
    }
    try {
      opts.onConnectionsChange(ids, activeSessions.size);
    } catch {
      // Never let an observer error take down the gateway server.
    }
  };

  /** Engine only limits computers. A phone runs no agent, so an engine alone is of no use to it. */
  const mayControl = (device: AuthenticatedDevice): boolean => {
    const mode = getMode();
    return device.scope === 'control' && (mode === 'control' || (mode === 'inference' && device.mobile));
  };

  const capabilitiesForMode = (mode: HostSharingMode): RemoteScope[] => {
    if (mode === 'control') return ['inference', 'control'];
    if (mode === 'inference') return ['inference'];
    return [];
  };

  const authenticateRequest = (headers: IncomingHttpHeaders): { token: string; device: AuthenticatedDevice } | null => {
    const token = extractDeviceToken(headers);
    const device = token === null ? null : store.authenticateDevice(token);
    if (token === null || device === null) return null;
    store.updateDeviceLabels(device.id, {
      name: percentDecodedHeader(headers[DEVICE_NAME_HEADER]),
      peerHostId: singleHeaderValue(headers[DEVICE_HOST_ID_HEADER]),
    });
    return { token, device };
  };

  /** The phone with Full control that asks, or null once it is refused. */
  const admitPhone = (
    req: IncomingMessage,
    refuse: (status: number, type: string, message: string) => void,
    messages: { controlRequired: string; mobileOnly: string },
  ): AuthenticatedDevice | null => {
    if (getMode() === 'off') {
      refuse(403, 'sharing_disabled', 'Remote access is disabled on this host.');
      return null;
    }
    const device = authenticateRequest(req.headers)?.device ?? null;
    if (device === null) {
      refuse(401, 'unauthorized', 'Valid paired device token is required.');
      return null;
    }
    if (!mayControl(device)) {
      refuse(403, 'control_required', messages.controlRequired);
      return null;
    }
    if (!device.mobile) {
      refuse(403, 'mobile_only', messages.mobileOnly);
      return null;
    }
    return device;
  };

  const refuseApp = (req: IncomingMessage, res: ServerResponse): void => {
    const error = { type: 'models_only', message: 'This key is only for the models of this host.' };
    sendJson(res, 403, { error }, declaresBody(req.headers) ? { connection: 'close' } : undefined);
  };

  const disconnectDevice = (deviceId: string): void => {
    for (const pending of Array.from(pendingUpgrades)) {
      if (pending.deviceId === deviceId) pending.abort(401, 'Unauthorized');
    }
    for (const session of Array.from(activeSessions)) {
      if (session.deviceId === deviceId) session.terminate();
    }
    for (const call of Array.from(activeProxyCalls)) {
      if (call.deviceId === deviceId) call.abort();
    }
  };

  const handleInfoRequest = (req: IncomingMessage, res: ServerResponse): void => {
    if ((req.method ?? 'GET').toUpperCase() !== 'GET') {
      sendJson(res, 405, { error: { type: 'method_not_allowed', message: 'Method not allowed.' } });
      return;
    }
    const mode = getMode();
    const activePairing = store.getActivePairing();
    const payload: RemoteHostInfoResponse = {
      version: 1,
      hostId: identity.hostId,
      name: getHostName(),
      certFingerprint256: identity.certFingerprint256,
      identityPubKeyPem: identity.identityPubKeyPem,
      certBindingSignature: identity.certBindingSignature,
      shortCode: identity.shortCode,
      pqGroup: PQ_TLS_GROUP,
      capabilities: capabilitiesForMode(mode),
      pairingOpen: mode !== 'off' && activePairing !== null && activePairing.requestId === null,
    };
    sendJson(res, 200, payload);
  };

  const sendNewDevice = (res: ServerResponse, { device, deviceToken, replacedDeviceIds }: NewPairedDevice): void => {
    sendJson(res, 200, {
      deviceId: device.id,
      deviceToken,
      scope: device.scope,
      hostId: identity.hostId,
      name: getHostName(),
      certFingerprint256: identity.certFingerprint256,
      identityPubKeyPem: identity.identityPubKeyPem,
      certBindingSignature: identity.certBindingSignature,
      shortCode: identity.shortCode,
      ...relayReplyField(),
      ...deviceKindReplyField(),
    });
    for (const deviceId of replacedDeviceIds) disconnectDevice(deviceId);
  };

  const handlePairRequest = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    if ((req.method ?? 'GET').toUpperCase() !== 'POST') {
      sendJson(res, 405, { error: { type: 'method_not_allowed', message: 'Method not allowed.' } });
      return;
    }

    if (getMode() === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }

    const bodyResult = await readJsonBody(req, MAX_PAIR_BODY_BYTES);
    if (!bodyResult.ok) {
      sendJson(
        res,
        bodyResult.status,
        {
          error: {
            type: bodyResult.status === 413 ? 'payload_too_large' : 'invalid_request',
            message: bodyResult.error,
          },
        },
        bodyResult.status === 413 ? { connection: 'close' } : undefined,
      );
      return;
    }

    if (!isRecord(bodyResult.data)) {
      sendJson(res, 400, { error: { type: 'invalid_request', message: 'Request body must be a JSON object.' } });
      return;
    }

    const { pinProof, deviceName, deviceHostId, deviceKind, scope, requestSecret } = bodyResult.data;
    if (typeof pinProof !== 'string' || pinProof.trim().length === 0 || typeof deviceName !== 'string') {
      sendJson(res, 400, {
        error: { type: 'invalid_request', message: 'Fields "pinProof" and "deviceName" are required.' },
      });
      return;
    }
    if (scope !== undefined && !isRemoteScopeValue(scope)) {
      sendJson(res, 400, { error: { type: 'invalid_request', message: 'Invalid "scope" value.' } });
      return;
    }
    if (requestSecret !== undefined && typeof requestSecret !== 'string') {
      sendJson(res, 400, { error: { type: 'invalid_request', message: 'Invalid "requestSecret" value.' } });
      return;
    }

    const currentMode = getMode();
    if (currentMode === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }

    const maxAllowedScope: RemoteScope = currentMode === 'control' ? 'control' : 'inference';
    const consumed = await store.consumePairingPin({
      pinProof: pinProof.trim(),
      hostId: identity.hostId,
      certFingerprint256: identity.certFingerprint256,
      deviceName,
      deviceHostId,
      requestedScope: scope,
      mobile: deviceKind === MOBILE_DEVICE_KIND,
      maxAllowedScope,
      ...(requestSecret !== undefined ? { requestSecret } : {}),
    });

    if (!consumed.ok) {
      sendJson(res, consumed.status, {
        error: {
          type: consumed.status === 429 ? 'rate_limited' : 'pairing_failed',
          message: consumed.error,
        },
      });
      return;
    }

    sendNewDevice(res, consumed);
  };

  /** Ends the pairing of the token that asks, so a device can only remove itself and the apps on it. */
  const handleUnpairRequest = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    const token = extractDeviceToken(req.headers);
    const device = token === null ? null : store.authenticateDevice(token);
    if (device === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }
    // The tokens are dead before the write ends, so the connections end now, whatever the write does.
    const endedIds = store.idsEndedWith(device.id);
    const saved = store.revokeDevice(device.id);
    for (const deviceId of endedIds) disconnectDevice(deviceId);
    await saved;
    sendJson(res, 200, { ok: true });
  };

  /** Nobody at this computer approves the app: the phone that asks may do more here than the key it gets. */
  const handlePairAppRequest = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    // An unread body stays in the socket, where it would be read as the next request.
    const closing = declaresBody(req.headers) ? { connection: 'close' } : undefined;
    const refuse = (status: number, type: string, message: string): void => {
      sendJson(res, status, { error: { type, message } }, closing);
    };
    const admit = (): AuthenticatedDevice | null =>
      admitPhone(req, refuse, {
        controlRequired: 'Connecting an app needs Full control of this host.',
        mobileOnly: 'Only a phone or a tablet connects its apps to this host.',
      });

    if ((req.method ?? 'GET').toUpperCase() !== 'POST') {
      refuse(405, 'method_not_allowed', 'Method not allowed.');
      return;
    }
    if (admit() === null) return;

    const read = await readJsonBody(req, MAX_PAIR_APP_BODY_BYTES, PAIR_APP_BODY_TIMEOUT_MS);
    if (!read.ok) {
      refuse(read.status, read.status === 413 ? 'payload_too_large' : 'invalid_request', read.error);
      return;
    }
    const body = isRecord(read.data) ? read.data : {};
    if (typeof body.app === 'string' && !isPairedApp(body.app)) {
      refuse(400, 'unknown_app', 'This host does not know this app.');
      return;
    }
    const appHostId = parsePeerHostId(body.deviceHostId);
    if (!isPairedApp(body.app) || appHostId === null || Object.keys(body).length !== 2) {
      refuse(
        400,
        'invalid_request',
        'The request body must be exactly { "app", "deviceHostId" }, with an id of 32 hex characters.',
      );
      return;
    }
    // The body may have taken seconds: the phone can be removed, or sharing switched off, by now.
    const phone = admit();
    if (phone === null) return;
    const granted = await store.grantApp(phone.id, body.app, appHostId);
    if (!granted.ok) {
      refuse(granted.status, granted.status === 401 ? 'unauthorized' : 'invalid_request', granted.error);
      return;
    }
    sendNewDevice(res, granted);
  };

  const pairRequestWaits = new Map<string, number>();

  const handlePairRequestCreate = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    if (getMode() === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }

    const bodyResult = await readJsonBody(req, MAX_PAIR_REQUEST_BODY_BYTES);
    if (!bodyResult.ok) {
      sendJson(
        res,
        bodyResult.status,
        {
          error: {
            type: bodyResult.status === 413 ? 'payload_too_large' : 'invalid_request',
            message: bodyResult.error,
          },
        },
        bodyResult.status === 413 ? { connection: 'close' } : undefined,
      );
      return;
    }
    if (!isRecord(bodyResult.data)) {
      sendJson(res, 400, { error: { type: 'invalid_request', message: 'Request body must be a JSON object.' } });
      return;
    }
    const { requestSecret, deviceName, deviceHostId, deviceKind, scope } = bodyResult.data;
    if (typeof requestSecret !== 'string' || typeof deviceName !== 'string') {
      sendJson(res, 400, {
        error: { type: 'invalid_request', message: 'Fields "requestSecret" and "deviceName" are required.' },
      });
      return;
    }
    if (scope !== undefined && !isRemoteScopeValue(scope)) {
      sendJson(res, 400, { error: { type: 'invalid_request', message: 'Invalid "scope" value.' } });
      return;
    }
    const mode = getMode();
    if (mode === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }
    const mobile = deviceKind === MOBILE_DEVICE_KIND;
    if (scope === 'control' && mode !== 'control' && !mobile) {
      sendJson(res, 403, { error: { type: 'control_disabled', message: 'This host shares its engine only.' } });
      return;
    }

    const created = store.createPairRequest({
      requestSecret,
      deviceName,
      deviceHostId,
      ...(scope !== undefined ? { requestedScope: scope } : {}),
      mobile,
      address: peerLabels.get(req.socket) ?? formatPeerAddress(req.socket.remoteAddress),
    });
    if (!created.ok) {
      const type = created.status === 429 ? 'rate_limited' : created.status === 409 ? 'conflict' : 'invalid_request';
      sendJson(res, created.status, { error: { type, message: created.error } });
      return;
    }
    sendJson(res, 202, { status: 'pending', expiresAt: created.request.expiresAt });
  };

  const handlePairRequestPoll = (req: IncomingMessage, res: ServerResponse, parsedUrl: URL): void => {
    if (getMode() === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }
    const secret = singleHeaderValue(req.headers[PAIR_REQUEST_SECRET_HEADER]);
    if (secret === null) {
      sendJson(res, 400, {
        error: { type: 'invalid_request', message: `Header "${PAIR_REQUEST_SECRET_HEADER}" is required.` },
      });
      return;
    }

    let waitSeconds = 0;
    if (parsedUrl.searchParams.has('wait')) {
      const parsed = parseStrictQueryInt(parsedUrl.searchParams, 'wait');
      if (parsed === null || parsed < 0) {
        sendJson(res, 400, {
          error: { type: 'invalid_request', message: 'Query param "wait" must be a whole number of seconds.' },
        });
        return;
      }
      waitSeconds = Math.min(parsed, MAX_PAIR_REQUEST_WAIT_S);
    }
    const knownValues = parsedUrl.searchParams.getAll('status');
    if (knownValues.length > 1 || (knownValues.length === 1 && !isPairRequestStatusValue(knownValues[0]))) {
      sendJson(res, 400, { error: { type: 'invalid_request', message: 'Invalid "status" query param.' } });
      return;
    }
    const known: PairRequestStatus = knownValues.length === 1 ? (knownValues[0] as PairRequestStatus) : 'pending';

    const view = store.findPairRequest(secret);
    if (view === null) {
      sendJson(res, 404, { error: { type: 'not_found', message: 'Pair request not found.' } });
      return;
    }

    const answer = (current: PairRequestClientView | null): void => {
      if (current === null) {
        sendJson(res, 404, { error: { type: 'not_found', message: 'Pair request not found.' } });
        return;
      }
      if (!isOpenPairRequestStatus(current.status)) {
        store.acknowledgePairRequest(current.id);
      }
      sendJson(res, 200, pairRequestStatusBody(current));
    };

    if (view.status !== known || !isOpenPairRequestStatus(view.status) || waitSeconds === 0) {
      answer(view);
      return;
    }

    const waits = pairRequestWaits.get(view.id) ?? 0;
    if (waits >= MAX_WAITS_PER_PAIR_REQUEST) {
      sendJson(res, 429, { error: { type: 'rate_limited', message: 'Too many waits on this pair request.' } });
      return;
    }
    pairRequestWaits.set(view.id, waits + 1);

    let finished = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let unsubscribe: (() => void) | null = null;
    const finish = (current: PairRequestClientView | null | undefined): void => {
      if (finished) return;
      finished = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      unsubscribe?.();
      unsubscribe = null;
      const left = (pairRequestWaits.get(view.id) ?? 1) - 1;
      if (left <= 0) pairRequestWaits.delete(view.id);
      else pairRequestWaits.set(view.id, left);
      if (current !== undefined) answer(current);
    };

    unsubscribe = store.subscribePairRequests(() => {
      if (finished) return;
      const current = store.getPairRequestClientView(view.id);
      if (current === null || current.status !== known) finish(current);
    });
    const waitMs = waitSeconds * 1000;
    const deadlineMs = store.msUntilPairRequestDeadline(view.id);
    const delayMs = deadlineMs === null ? waitMs : Math.min(waitMs, deadlineMs + PAIR_REQUEST_DEADLINE_SLACK_MS);
    timer = setTimeout(() => {
      timer = null;
      finish(store.getPairRequestClientView(view.id));
    }, delayMs);
    timer.unref();
    res.once('close', () => finish(undefined));
  };

  const handlePairRequestCancel = (req: IncomingMessage, res: ServerResponse): void => {
    const secret = singleHeaderValue(req.headers[PAIR_REQUEST_SECRET_HEADER]);
    if (secret === null) {
      sendJson(res, 400, {
        error: { type: 'invalid_request', message: `Header "${PAIR_REQUEST_SECRET_HEADER}" is required.` },
      });
      return;
    }
    const view = store.cancelPairRequest(secret);
    if (view === null) {
      sendJson(res, 404, { error: { type: 'not_found', message: 'Pair request not found.' } });
      return;
    }
    store.acknowledgePairRequest(view.id);
    sendJson(res, 200, pairRequestStatusBody(view));
  };

  const handlePingRequest = (req: IncomingMessage, res: ServerResponse): void => {
    if ((req.method ?? 'GET').toUpperCase() !== 'GET') {
      sendJson(res, 405, { error: { type: 'method_not_allowed', message: 'Method not allowed.' } });
      return;
    }
    const authed = authenticateRequest(req.headers);
    if (authed === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }

    const payload: RemotePingResponse = {
      ok: true,
      hostId: identity.hostId,
      name: getHostName(),
      scope: authed.device.scope,
      pqGroup: PQ_TLS_GROUP,
      engineRunning: getInferenceTarget() !== null,
      ...engineReplyField(),
      ...relayReplyField(),
      ...deviceKindReplyField(),
      ...(authed.device.mobile ? { push: store.hasDevicePush(authed.device.id), tells: true } : {}),
      ...uiReplyField(),
    };
    sendJson(res, 200, payload);
  };

  const handlePushRequest = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    // An unread body stays in the socket, where it would be read as the next request.
    const closing = declaresBody(req.headers) ? { connection: 'close' } : undefined;
    const refuse = (status: number, type: string, message: string): void => {
      sendJson(res, status, { error: { type, message } }, closing);
    };
    const refuseToken = (): void => refuse(401, 'unauthorized', 'Valid paired device token is required.');
    const admit = (): AuthenticatedDevice | null =>
      admitPhone(req, refuse, {
        controlRequired: 'Notifications need Full control of this host.',
        mobileOnly: 'Only a phone or a tablet gets notifications from this host.',
      });

    const method = (req.method ?? 'GET').toUpperCase();
    if (method === 'DELETE') {
      const authed = authenticateRequest(req.headers);
      if (authed === null) {
        refuseToken();
        return;
      }
      await store.clearDevicePush(authed.device.id);
      sendJson(res, 200, { ok: true }, closing);
      return;
    }
    if (method !== 'PUT') {
      refuse(405, 'method_not_allowed', 'Method not allowed.');
      return;
    }
    if (admit() === null) return;

    const read = await readJsonBody(req, MAX_PUSH_BODY_BYTES, PUSH_BODY_TIMEOUT_MS);
    if (!read.ok) {
      refuse(read.status, read.status === 413 ? 'payload_too_large' : 'invalid_request', read.error);
      return;
    }
    const registration = parsePushRegistration(read.data);
    if (registration === null) {
      refuse(
        400,
        'invalid_request',
        'The request body must be exactly { "v": 1, "address", "key", "needsPerson", "finished" }, or that with "tells".',
      );
      return;
    }
    // The body may have taken seconds: the device can be removed, or sharing switched off, by now.
    const device = admit();
    if (device === null) return;
    if (!store.hasOsKeychain()) {
      refuse(503, 'keychain_unavailable', 'This host cannot keep the registration without its system keychain.');
      return;
    }
    if (!(await store.setDevicePush(device.id, registration))) {
      refuseToken();
      return;
    }
    sendJson(res, 200, { ok: true });
  };

  const handleEngineLiveRequest = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    if ((req.method ?? 'GET').toUpperCase() !== 'GET') {
      sendJson(res, 405, { error: { type: 'method_not_allowed', message: 'Method not allowed.' } });
      return;
    }
    if (getMode() === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }
    const authed = authenticateRequest(req.headers);
    if (authed === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }

    if (authed.device.app !== undefined) {
      refuseApp(req, res);
      return;
    }

    const fetchLive = opts.getEngineLive;
    if (fetchLive === undefined) {
      sendJson(res, 503, {
        error: { type: 'telemetry_unavailable', message: 'Host engine telemetry is unavailable.' },
      });
      return;
    }

    if (activeEngineTelemetryCalls >= MAX_CONCURRENT_ENGINE_TELEMETRY) {
      sendJson(res, 429, {
        error: { type: 'rate_limited', message: 'Too many concurrent engine telemetry requests.' },
      });
      return;
    }

    activeEngineTelemetryCalls += 1;
    let live: unknown;
    try {
      live = await fetchLive();
    } finally {
      activeEngineTelemetryCalls -= 1;
    }
    if (res.writableEnded || res.destroyed) return;
    if (getMode() === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }
    if (store.authenticateDevice(authed.token) === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }
    if (live === null || live === undefined) {
      sendJson(res, 503, {
        error: { type: 'telemetry_unavailable', message: 'Host engine telemetry is unavailable.' },
      });
      return;
    }
    if (!isRecord(live)) {
      sendJson(res, 502, {
        error: { type: 'upstream_error', message: 'Invalid host engine telemetry response.' },
      });
      return;
    }

    sendJson(res, 200, sanitizeEngineLivePayload(live));
  };

  const handleEngineSeriesRequest = async (
    req: IncomingMessage,
    res: ServerResponse,
    parsedUrl: URL,
  ): Promise<void> => {
    if ((req.method ?? 'GET').toUpperCase() !== 'GET') {
      sendJson(res, 405, { error: { type: 'method_not_allowed', message: 'Method not allowed.' } });
      return;
    }
    if (getMode() === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }
    const authed = authenticateRequest(req.headers);
    if (authed === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }

    const from = parseStrictQueryInt(parsedUrl.searchParams, 'from');
    const to = parseStrictQueryInt(parsedUrl.searchParams, 'to');
    const bucketMs = parseStrictQueryInt(parsedUrl.searchParams, 'bucketMs');
    if (
      from === null ||
      to === null ||
      bucketMs === null ||
      from < 0 ||
      to < 0 ||
      bucketMs < 1 ||
      from > to ||
      (to - from) / bucketMs > MAX_ENGINE_SERIES_BUCKETS
    ) {
      sendJson(res, 400, {
        error: {
          type: 'invalid_request',
          message: 'Query params "from", "to", and "bucketMs" must be valid integers within the 2000-bucket limit.',
        },
      });
      return;
    }

    const fetchSeries = opts.getEngineSeries;
    if (fetchSeries === undefined) {
      sendJson(res, 503, {
        error: { type: 'telemetry_unavailable', message: 'Host engine telemetry series is unavailable.' },
      });
      return;
    }

    if (activeEngineTelemetryCalls >= MAX_CONCURRENT_ENGINE_TELEMETRY) {
      sendJson(res, 429, {
        error: { type: 'rate_limited', message: 'Too many concurrent engine telemetry requests.' },
      });
      return;
    }

    activeEngineTelemetryCalls += 1;
    let series: unknown;
    try {
      series = await fetchSeries({ from, to, bucketMs });
    } finally {
      activeEngineTelemetryCalls -= 1;
    }
    if (res.writableEnded || res.destroyed) return;
    if (getMode() === 'off') {
      sendJson(res, 403, { error: { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' } });
      return;
    }
    if (store.authenticateDevice(authed.token) === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }
    if (series === null || series === undefined) {
      sendJson(res, 503, {
        error: { type: 'telemetry_unavailable', message: 'Host engine telemetry series is unavailable.' },
      });
      return;
    }
    if (!isRecord(series)) {
      sendJson(res, 502, {
        error: { type: 'upstream_error', message: 'Invalid host engine series response.' },
      });
      return;
    }

    // An app needs the model that this host loaded last, and not the use of others.
    sendJson(res, 200, authed.device.app === undefined ? series : { loads: series.loads });
  };

  /** `path` is the raw text after {@link MANAGE_PREFIX}: nothing here may decode or normalize it. */
  const handleManageRequest = async (req: IncomingMessage, res: ServerResponse, path: string): Promise<void> => {
    // An unread body stays in the socket, where it would be read as the next request.
    const closing = declaresBody(req.headers) ? { connection: 'close' } : undefined;
    const refuse = (status: number, error: Record<string, unknown>): void => {
      sendJson(res, status, { error }, closing);
    };
    const refuseAccess = (token: string | null): boolean => {
      if (getMode() === 'off') {
        refuse(403, { type: 'sharing_disabled', message: 'Remote access is disabled on this host.' });
        return true;
      }
      if (token !== null && store.authenticateDevice(token) === null) {
        refuse(401, { type: 'unauthorized', message: 'Valid paired device token is required.' });
        return true;
      }
      return false;
    };

    if (refuseAccess(null)) return;
    const authed = authenticateRequest(req.headers);
    if (authed === null) {
      refuse(401, { type: 'unauthorized', message: 'Valid paired device token is required.' });
      return;
    }
    if (authed.device.app !== undefined) {
      refuseApp(req, res);
      return;
    }

    const method = req.method ?? '';
    const route = manageRoute(method, path);
    if (route === 'not-found') {
      refuse(404, { type: 'not_found', message: 'Not found.' });
      return;
    }
    if (route === 'method-not-allowed') {
      refuse(405, { type: 'method_not_allowed', message: 'Method not allowed.' });
      return;
    }
    const callRuntime = opts.callRuntime;
    if (callRuntime === undefined) {
      refuse(503, { type: 'panel_unavailable', message: 'Portato on this host is not ready.' });
      return;
    }

    const busy = (): void => {
      refuse(429, { type: 'rate_limited', message: 'Too many calls at once. Try again in a moment.' });
    };
    const deviceId = authed.device.id;
    const held = manageCallsByDevice.get(deviceId) ?? 0;
    if (held >= MAX_MANAGE_CALLS_PER_DEVICE) {
      busy();
      return;
    }
    manageCallsByDevice.set(deviceId, held + 1);
    try {
      let body: unknown;
      if (manageTakesBody(method, path)) {
        const read = await readJsonBody(req, MAX_MANAGE_BODY_BYTES, MANAGE_BODY_TIMEOUT_MS);
        if (!read.ok) {
          refuse(read.status, {
            type: read.status === 413 ? 'payload_too_large' : 'invalid_request',
            message: read.error,
          });
          return;
        }
        body = read.data;
      } else if (declaresBody(req.headers)) {
        refuse(400, { type: 'invalid_request', message: 'This call takes no request body.' });
        return;
      }
      const request = parseManageRequest(method, path, body);
      if (request === null) {
        refuse(400, { type: 'invalid_request', message: 'The request body must be exactly { "slug": string }.' });
        return;
      }
      // The body may have taken seconds: a change must not be made for a device that was removed meanwhile.
      if (res.destroyed || refuseAccess(authed.token)) return;

      if (activeManageCalls >= MAX_CONCURRENT_MANAGE_CALLS) {
        busy();
        return;
      }
      activeManageCalls += 1;
      let outcome: HostControlOutcome;
      try {
        outcome = await callRuntime(
          request,
          () => !res.destroyed && getMode() !== 'off' && store.authenticateDevice(authed.token) !== null,
        );
      } finally {
        activeManageCalls -= 1;
      }
      if (res.writableEnded || res.destroyed || refuseAccess(authed.token)) return;

      if (outcome.kind === 'no-answer' && isMutation(request)) {
        refuse(504, {
          type: 'outcome_unknown',
          message: 'This host did not answer in time. The change may have been made.',
          reason: 'outcome-unknown',
        });
        return;
      }
      if (outcome.kind !== 'answered') {
        refuse(503, { type: 'panel_unavailable', message: 'Portato on this host is not ready.' });
        return;
      }
      const { response } = outcome;
      if (!response.ok) {
        const { status, ...error } = manageFailure(response);
        refuse(status, { type: 'panel_error', ...error });
        return;
      }
      const reply = projectManageReply(request, response.body);
      if (reply === null) {
        refuse(502, {
          type: 'upstream_error',
          message: 'Portato on this host gave an answer this device cannot read.',
        });
        return;
      }
      sendJson(res, response.status, path === 'host' ? { ...reply, ...engineReplyField() } : reply);
    } finally {
      const left = (manageCallsByDevice.get(deviceId) ?? 1) - 1;
      if (left > 0) manageCallsByDevice.set(deviceId, left);
      else manageCallsByDevice.delete(deviceId);
    }
  };

  const handleInferenceProxy = (req: IncomingMessage, res: ServerResponse, parsedUrl: URL): void => {
    if (getMode() === 'off') {
      sendJson(res, 403, {
        error: { type: 'sharing_disabled', message: 'Remote inference sharing is disabled on this host.' },
      });
      return;
    }

    const device = authenticateRequest(req.headers)?.device ?? null;
    if (device === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }

    if (device.app !== undefined && !APP_ENGINE_CALLS.has(`${req.method ?? ''} ${parsedUrl.pathname}`)) {
      refuseApp(req, res);
      return;
    }

    const target = getInferenceTarget();
    if (target === null) {
      sendJson(res, 503, {
        error: {
          type: 'engine_unavailable',
          message: 'Inference engine is not running on this host.',
          ...engineReplyField(),
        },
      });
      return;
    }

    let targetUrl: URL;
    try {
      targetUrl = new URL(target.url);
    } catch {
      sendJson(res, 502, {
        error: { type: 'upstream_error', message: 'Invalid local inference target URL.' },
      });
      return;
    }

    if (targetUrl.protocol !== 'http:' && targetUrl.protocol !== 'https:') {
      sendJson(res, 502, {
        error: { type: 'upstream_error', message: 'Unsupported local inference target protocol.' },
      });
      return;
    }

    const basePath = targetUrl.pathname === '/' ? '' : targetUrl.pathname.replace(/\/+$/, '');
    const upstreamPath = `${basePath}${parsedUrl.pathname}${parsedUrl.search}`;
    const forwardedHeaders = buildProxyRequestHeaders(req.headers, target.authToken);

    // Long SSE generations must not be severed by idle request timers.
    req.setTimeout(0);
    res.setTimeout(0);
    if (typeof req.socket.setNoDelay === 'function') {
      req.socket.setNoDelay(true);
    }

    const transport = targetUrl.protocol === 'https:' ? https : http;
    const upstreamReq = transport.request({
      protocol: targetUrl.protocol,
      hostname: targetUrl.hostname,
      port: targetUrl.port.length > 0 ? Number(targetUrl.port) : targetUrl.protocol === 'https:' ? 443 : 80,
      method: req.method ?? 'GET',
      path: upstreamPath,
      headers: forwardedHeaders,
      agent: false,
    });
    upstreamReq.setTimeout(0);

    let upstreamRes: IncomingMessage | null = null;
    let finished = false;

    const cleanup = (): void => {
      if (finished) return;
      finished = true;
      activeProxyCalls.delete(trackedCall);
      req.off('close', onReqClose);
      req.off('error', onClientAbort);
      res.off('close', onResClose);
      res.off('error', onClientAbort);
    };

    const abortUpstream = (): void => {
      cleanup();
      req.unpipe(upstreamReq);
      if (upstreamRes !== null && !upstreamRes.destroyed) {
        upstreamRes.destroy();
      }
      if (!upstreamReq.destroyed) {
        upstreamReq.destroy();
      }
    };

    const trackedCall: ActiveProxyCall = {
      deviceId: device.id,
      abort(): void {
        abortUpstream();
        if (!res.destroyed && !res.writableEnded) {
          res.destroy();
        }
      },
    };
    activeProxyCalls.add(trackedCall);

    const onReqClose = (): void => {
      // In Node HTTP servers `req` emits 'close' after normal body EOF (`req.complete === true`);
      // only treat it as a client abort when the request body was cut short.
      if (!req.complete) {
        abortUpstream();
      }
    };

    const onResClose = (): void => {
      // If the client disconnected before the response finished (e.g., mid-SSE stream),
      // immediately destroy the upstream request so local inference cancels cleanly.
      if (!res.writableEnded) {
        abortUpstream();
      } else {
        cleanup();
      }
    };

    const onClientAbort = (): void => {
      abortUpstream();
    };

    req.once('close', onReqClose);
    req.once('error', onClientAbort);
    res.once('close', onResClose);
    res.once('error', onClientAbort);

    upstreamReq.on('response', (upRes) => {
      upstreamRes = upRes;
      if (finished || res.destroyed || res.writableEnded) {
        upRes.destroy();
        return;
      }

      const responseHeaders = buildProxyResponseHeaders(upRes.headers);
      res.writeHead(upRes.statusCode ?? 502, responseHeaders);
      res.flushHeaders();

      upRes.on('error', () => {
        cleanup();
        if (!res.destroyed && !res.writableEnded) {
          res.destroy();
        }
      });

      upRes.once('end', () => {
        cleanup();
      });

      upRes.pipe(res);
    });

    upstreamReq.on('error', () => {
      const wasFinished = finished;
      cleanup();
      if (wasFinished || res.destroyed || res.writableEnded) return;
      if (!res.headersSent) {
        sendJson(res, 502, {
          error: { type: 'upstream_error', message: 'Failed to reach local inference engine.' },
        });
      } else {
        res.destroy();
      }
    });

    req.pipe(upstreamReq);
  };

  const handleRequest = (req: IncomingMessage, res: ServerResponse): void => {
    const pqCheck = verifyPqServerSocket(req.socket as tls.TLSSocket);
    if (!pqCheck.ok) {
      sendJson(res, 426, {
        error: {
          type: 'pq_tls_required',
          message: `Post-quantum TLS (${PQ_TLS_GROUP}) is required: ${pqCheck.reason}`,
        },
      });
      return;
    }

    const rawUrl = req.url ?? '/';
    if (!rawUrl.startsWith('/') || rawUrl.startsWith('//')) {
      sendJson(res, 400, { error: { type: 'invalid_request', message: 'Malformed request URL.' } });
      return;
    }

    if (rawUrl.startsWith(MANAGE_PREFIX)) {
      void handleManageRequest(req, res, rawUrl.slice(MANAGE_PREFIX.length)).catch(() => {
        if (!res.headersSent && !res.destroyed) {
          sendJson(
            res,
            500,
            { error: { type: 'internal_error', message: 'Internal error.' } },
            { connection: 'close' },
          );
        }
      });
      return;
    }

    let parsedUrl: URL;
    try {
      parsedUrl = new URL(rawUrl, 'https://localhost');
    } catch {
      sendJson(res, 400, { error: { type: 'invalid_request', message: 'Malformed request URL.' } });
      return;
    }

    const { pathname } = parsedUrl;

    if (pathname === '/remote/info') {
      handleInfoRequest(req, res);
      return;
    }
    if (pathname === '/remote/pair') {
      const handle = (req.method ?? 'GET').toUpperCase() === 'DELETE' ? handleUnpairRequest : handlePairRequest;
      void handle(req, res).catch(() => {
        if (!res.headersSent && !res.destroyed) {
          sendJson(res, 500, { error: { type: 'internal_error', message: 'Internal pairing error.' } });
        }
      });
      return;
    }
    if (pathname === '/remote/pair/app') {
      void handlePairAppRequest(req, res).catch(() => {
        if (!res.headersSent && !res.destroyed) {
          sendJson(
            res,
            500,
            { error: { type: 'internal_error', message: 'Internal pairing error.' } },
            { connection: 'close' },
          );
        }
      });
      return;
    }
    if (pathname === '/remote/pair/request') {
      const method = (req.method ?? 'GET').toUpperCase();
      if (method === 'POST') {
        void handlePairRequestCreate(req, res).catch(() => {
          if (!res.headersSent && !res.destroyed) {
            sendJson(res, 500, { error: { type: 'internal_error', message: 'Internal pairing error.' } });
          }
        });
      } else if (method === 'GET') {
        handlePairRequestPoll(req, res, parsedUrl);
      } else if (method === 'DELETE') {
        handlePairRequestCancel(req, res);
      } else {
        sendJson(res, 405, { error: { type: 'method_not_allowed', message: 'Method not allowed.' } });
      }
      return;
    }
    if (pathname === '/remote/ping') {
      handlePingRequest(req, res);
      return;
    }
    if (pathname === '/remote/push') {
      void handlePushRequest(req, res).catch(() => {
        if (!res.headersSent && !res.destroyed) {
          sendJson(
            res,
            500,
            { error: { type: 'internal_error', message: 'Internal error.' } },
            { connection: 'close' },
          );
        }
      });
      return;
    }
    if (pathname === '/remote/engine/live') {
      void handleEngineLiveRequest(req, res).catch(() => {
        if (!res.headersSent && !res.destroyed) {
          sendJson(res, 502, {
            error: { type: 'upstream_error', message: 'Failed to read host engine telemetry.' },
          });
        }
      });
      return;
    }
    if (pathname === '/remote/engine/series') {
      void handleEngineSeriesRequest(req, res, parsedUrl).catch(() => {
        if (!res.headersSent && !res.destroyed) {
          sendJson(res, 502, {
            error: { type: 'upstream_error', message: 'Failed to read host engine series.' },
          });
        }
      });
      return;
    }
    if (isInferenceProxyPath(pathname)) {
      handleInferenceProxy(req, res, parsedUrl);
      return;
    }

    sendJson(res, 404, { error: { type: 'not_found', message: 'Not found.' } });
  };

  const handleUpgrade = (req: IncomingMessage, socket: Duplex, head: Buffer): void => {
    const pqCheck = verifyPqServerSocket(socket as tls.TLSSocket);
    if (!pqCheck.ok) {
      rejectHttpUpgrade(socket, 426, `Post-quantum TLS (${PQ_TLS_GROUP}) required`);
      return;
    }

    const rawUrl = req.url ?? '/';
    if (!rawUrl.startsWith('/') || rawUrl.startsWith('//')) {
      rejectHttpUpgrade(socket, 400, 'Bad Request');
      return;
    }

    let parsedUrl: URL;
    try {
      parsedUrl = new URL(rawUrl, 'https://localhost');
    } catch {
      rejectHttpUpgrade(socket, 400, 'Bad Request');
      return;
    }

    if (parsedUrl.pathname !== '/remote/rpc') {
      rejectHttpUpgrade(socket, 404, 'Not Found');
      return;
    }

    const authed = authenticateRequest(req.headers);
    if (authed === null) {
      rejectHttpUpgrade(socket, 401, 'Unauthorized');
      return;
    }
    const { token, device } = authed;

    if (!mayControl(device)) {
      rejectHttpUpgrade(socket, 403, 'Remote control not permitted');
      return;
    }

    if (!started || stopping) {
      rejectHttpUpgrade(socket, 503, 'Control panel unavailable');
      return;
    }

    const openPort = opts.openControlPort;
    if (openPort === undefined) {
      rejectHttpUpgrade(socket, 503, 'Control panel unavailable');
      return;
    }

    const safeClosePort = (port: RpcPort | null): void => {
      if (port === null) return;
      try {
        port.close();
      } catch {
        // Ignore close errors on already-closed ports.
      }
    };

    let pendingSettled = false;
    let pendingSocketClosed = socket.destroyed || !socket.writable;

    const onPendingError = (): void => {
      pendingSocketClosed = true;
      if (!socket.destroyed) socket.destroy();
    };
    const onPendingClose = (): void => {
      pendingSocketClosed = true;
    };
    const cleanupPending = (): void => {
      pendingUpgrades.delete(pendingUpgrade);
      socket.off('error', onPendingError);
      socket.off('close', onPendingClose);
    };
    const rejectPending = (statusCode: number, message: string): void => {
      if (!pendingSocketClosed && !socket.destroyed) {
        socket.resume();
        rejectHttpUpgrade(socket, statusCode, message);
      }
    };

    const pendingUpgrade: PendingControlUpgrade = {
      deviceId: device.id,
      mobile: device.mobile,
      abort(statusCode: number, message: string): void {
        if (pendingSettled) return;
        pendingSettled = true;
        cleanupPending();
        rejectPending(statusCode, message);
      },
    };
    pendingUpgrades.add(pendingUpgrade);

    // Pause socket and attach error/close guards while awaiting openControlPort()
    // so the host confirms the control panel port is ready BEFORE sending HTTP 101.
    socket.pause();
    socket.on('error', onPendingError);
    socket.once('close', onPendingClose);

    void Promise.resolve()
      .then(() => openPort())
      .then(
        (opened) => {
          if (pendingSettled) {
            safeClosePort(opened);
            return;
          }
          pendingSettled = true;
          cleanupPending();

          if (pendingSocketClosed || socket.destroyed || !socket.writable) {
            safeClosePort(opened);
            return;
          }

          if (!started || stopping) {
            safeClosePort(opened);
            rejectPending(503, 'Control panel unavailable');
            return;
          }

          const refreshedDevice = store.authenticateDevice(token);
          if (refreshedDevice === null) {
            safeClosePort(opened);
            rejectPending(401, 'Unauthorized');
            return;
          }

          if (!mayControl(refreshedDevice)) {
            safeClosePort(opened);
            rejectPending(403, 'Remote control not permitted');
            return;
          }

          if (opened === null) {
            rejectPending(503, 'Control panel unavailable');
            return;
          }

          const ws = acceptWebSocketUpgrade(req, socket, head, opts.wsOptions);
          if (ws === null) {
            if (!socket.destroyed) socket.resume();
            safeClosePort(opened);
            return;
          }

          const wsRpcPort = createWsRpcPort(ws);
          let controlPort: RpcPort | null = opened;
          let detachWs = (): void => {};
          let detachControl = (): void => {};
          let closed = false;

          const teardown = (mode: 'ws-closed' | 'control-closed' | 'terminate' | 'control-disabled'): void => {
            if (closed) return;
            closed = true;
            detachWs();
            detachControl();

            const removed = activeSessions.delete(session);
            if (removed) {
              notifyConnectionsChange();
            }

            if (controlPort !== null) {
              safeClosePort(controlPort);
              controlPort = null;
            }

            if (mode === 'terminate') {
              ws.terminate();
            } else if (mode === 'control-disabled') {
              if (ws.readyState === 'open') {
                ws.close(1008, 'Remote control disabled by host');
              } else {
                ws.terminate();
              }
            } else if (mode === 'control-closed') {
              if (ws.readyState === 'open') {
                ws.close(1000, 'Control session closed');
              }
            }
          };

          const session: ActiveControlSession = {
            deviceId: refreshedDevice.id,
            mobile: refreshedDevice.mobile,
            terminate(): void {
              teardown('terminate');
            },
            closeControlDisabled(): void {
              teardown('control-disabled');
            },
          };
          activeSessions.add(session);
          notifyConnectionsChange();

          detachWs = wsRpcPort.listen({
            onMessage(data: unknown): void {
              if (closed) return;
              if (!mayControl(refreshedDevice)) {
                teardown('control-disabled');
                return;
              }
              if (controlPort !== null) {
                try {
                  controlPort.postMessage(data);
                } catch {
                  teardown('control-closed');
                }
              }
            },
            onClose(): void {
              teardown('ws-closed');
            },
          });

          if (closed || controlPort === null) {
            return;
          }

          detachControl = controlPort.listen({
            onMessage(data: unknown): void {
              if (closed) return;
              if (!mayControl(refreshedDevice)) {
                teardown('control-disabled');
                return;
              }
              try {
                wsRpcPort.postMessage(data);
              } catch {
                teardown('ws-closed');
              }
            },
            onClose(): void {
              teardown('control-closed');
            },
          });
        },
        () => {
          if (pendingSettled) return;
          pendingSettled = true;
          cleanupPending();
          rejectPending(503, 'Control panel unavailable');
        },
      );
  };

  const serverOptions = createPqTlsServerOptions(identity);
  const server = https.createServer(serverOptions, handleRequest);
  let relaySecureContext: tls.SecureContext | null = null;
  server.requestTimeout = 0;
  server.headersTimeout = SERVER_HEADERS_TIMEOUT_MS;

  server.on('upgrade', handleUpgrade);
  server.on('connection', (sock) => {
    activeSockets.add(sock);
    sock.once('close', () => {
      activeSockets.delete(sock);
    });
  });
  server.on('tlsClientError', () => {
    // Reject non-PQ / malformed TLS handshakes quietly without crashing the gateway.
  });
  server.on('clientError', (_err, sock) => {
    if (!sock.destroyed) sock.destroy();
  });

  return {
    async start(): Promise<{ port: number }> {
      if (started && boundPort !== null) {
        return { port: boundPort };
      }
      if (stopping) {
        throw new Error('Cannot start remote gateway while it is stopping');
      }

      const tryListen = (host: string, dualStack: boolean): Promise<{ port: number; family: GatewayBoundFamily }> =>
        new Promise((resolve, reject) => {
          const onError = (err: Error): void => {
            server.off('listening', onListening);
            reject(err);
          };
          const onListening = (): void => {
            server.off('error', onError);
            const addr = server.address();
            if (addr === null || typeof addr === 'string') {
              reject(new Error('Remote gateway did not bind to a TCP address'));
              return;
            }
            const family: GatewayBoundFamily = dualStack ? 'dual' : addr.family === 'IPv6' ? 'ipv6' : 'ipv4';
            resolve({ port: addr.port, family });
          };

          server.once('error', onError);
          server.once('listening', onListening);
          if (dualStack) {
            server.listen({ port: opts.port, host, ipv6Only: false });
          } else {
            server.listen(opts.port, host);
          }
        });

      let bound: { port: number; family: GatewayBoundFamily };
      if (listenHost === '::') {
        try {
          bound = await tryListen('::', true);
        } catch (err) {
          const code = (err as NodeJS.ErrnoException).code;
          if (code === 'EAFNOSUPPORT' || code === 'EADDRNOTAVAIL' || code === 'EINVAL' || code === 'EPROTONOSUPPORT') {
            bound = await tryListen('0.0.0.0', false);
          } else {
            throw err;
          }
        }
      } else {
        bound = await tryListen(listenHost, false);
      }

      started = true;
      boundPort = bound.port;
      boundFamily = bound.family;
      return { port: boundPort };
    },

    async stop(): Promise<void> {
      if (!started) return;
      stopping = true;
      started = false;
      boundPort = null;
      boundFamily = null;

      for (const pending of Array.from(pendingUpgrades)) {
        pending.abort(503, 'Control panel unavailable');
      }
      for (const session of Array.from(activeSessions)) {
        session.terminate();
      }
      for (const call of Array.from(activeProxyCalls)) {
        call.abort();
      }
      for (const sock of Array.from(activeSockets)) {
        if (!sock.destroyed) sock.destroy();
      }
      activeSockets.clear();

      await new Promise<void>((resolve) => {
        server.close(() => {
          stopping = false;
          resolve();
        });
      });
    },

    disconnectDevice,

    disconnectControlSessions(): void {
      for (const pending of Array.from(pendingUpgrades)) {
        if (!pending.mobile) pending.abort(403, 'Remote control not permitted');
      }
      for (const session of Array.from(activeSessions)) {
        if (!session.mobile) session.closeControlDisabled();
      }
    },

    getConnectedDeviceIds(): ReadonlySet<string> {
      const ids = new Set<string>();
      for (const session of activeSessions) {
        ids.add(session.deviceId);
      }
      return ids;
    },

    getActiveConnectionCount(): number {
      return activeSessions.size;
    },

    getBoundPort(): number | null {
      return boundPort;
    },

    getBoundFamily(): GatewayBoundFamily | null {
      return boundFamily;
    },

    acceptConnection(stream: Duplex, meta: AcceptedConnectionMeta): void {
      if (!started || stopping) {
        stream.destroy();
        return;
      }
      relaySecureContext ??= tls.createSecureContext(serverOptions);
      // Built here rather than through server.emit('connection') so the label can be keyed by the socket the
      // request handlers see.
      const socket = new tls.TLSSocket(stream, {
        isServer: true,
        secureContext: relaySecureContext,
        server: server as unknown as tls.Server,
      });
      peerLabels.set(socket, meta.peerLabel);
      const tracked = socket as unknown as net.Socket;
      activeSockets.add(tracked);
      const handshakeTimer = setTimeout(() => socket.destroy(), RELAY_HANDSHAKE_TIMEOUT_MS);
      handshakeTimer.unref();
      socket.once('secure', () => clearTimeout(handshakeTimer));
      socket.on('error', () => {
        if (!socket.destroyed) socket.destroy();
      });
      socket.once('close', () => {
        clearTimeout(handshakeTimer);
        activeSockets.delete(tracked);
        if (!stream.destroyed) stream.destroy();
      });
      server.emit('secureConnection', socket);
    },
  };
}

// ---------------------------------------------------------------------------
// Client-Side PQ TLS Request & Pairing Helpers
// ---------------------------------------------------------------------------

/**
 * Connect to a remote Portato host over TLS 1.3 (`X25519MLKEM768`) and verify the
 * negotiated PQ group and optional pinned leaf certificate fingerprint BEFORE any
 * application bytes are transmitted.
 */
export async function openVerifiedPqTlsSocket(opts: PqTlsSocketOptions): Promise<VerifiedPqTlsConnection> {
  const dialed = await dialVerifiedPqTls({
    host: opts.host,
    port: opts.port,
    expectedFingerprint256: opts.expectedFingerprint256,
    servername: opts.servername,
    timeoutMs: opts.timeoutMs ?? DEFAULT_CLIENT_TIMEOUT_MS,
    ...(opts.signal !== undefined ? { signal: opts.signal } : {}),
    via: opts.via ?? null,
  });
  return {
    socket: dialed.socket,
    protocol: dialed.protocol,
    pqGroup: dialed.pqGroup,
    fingerprint256: dialed.fingerprint256,
    path: dialed.path,
  };
}

/**
 * Execute a single HTTP/1.1 request over a freshly PQ-TLS-verified socket so neither
 * request headers (e.g., bearer tokens) nor body (e.g., pairing PIN) are ever sent
 * before `verifyPqSocket` succeeds.
 */
export async function requestOverPqTls(opts: PqTlsHttpRequestOptions): Promise<PqTlsHttpResponse> {
  const timeoutMs = opts.timeoutMs ?? DEFAULT_CLIENT_TIMEOUT_MS;
  const maxResponseBytes = opts.maxResponseBytes ?? DEFAULT_CLIENT_MAX_RESPONSE_BYTES;
  const startedAt = Date.now();
  const signal = opts.signal;
  if (isAborted(signal)) {
    throw new Error('PQ HTTPS request aborted');
  }

  const verified = await openVerifiedPqTlsSocket({
    host: opts.host,
    port: opts.port,
    expectedFingerprint256: opts.expectedFingerprint256,
    servername: opts.servername,
    timeoutMs,
    ...(signal !== undefined ? { signal } : {}),
    via: opts.via ?? null,
  });

  if (verified.socket.destroyed) {
    throw new Error('PQ TLS socket closed before request could be sent');
  }
  if (isAborted(signal)) {
    verified.socket.destroy();
    throw new Error('PQ HTTPS request aborted');
  }

  const remainingMs = timeoutMs > 0 ? Math.max(1, timeoutMs - (Date.now() - startedAt)) : 0;

  return await new Promise<PqTlsHttpResponse>((resolve, reject) => {
    const bodyBuf =
      opts.body === undefined ? null : Buffer.isBuffer(opts.body) ? opts.body : Buffer.from(opts.body, 'utf8');

    const headers: OutgoingHttpHeaders = {
      Host: hostHeaderFor(opts.host, opts.port, 443),
      Connection: 'close',
      ...opts.headers,
    };
    if (bodyBuf !== null && headers['content-length'] === undefined && headers['Content-Length'] === undefined) {
      headers['Content-Length'] = String(bodyBuf.length);
    }

    let settled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let onAbort: (() => void) | null = null;

    const cleanupTimer = (): void => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      if (onAbort !== null) {
        signal?.removeEventListener('abort', onAbort);
        onAbort = null;
      }
    };

    const fail = (err: Error): void => {
      if (settled) return;
      settled = true;
      cleanupTimer();
      if (!verified.socket.destroyed) {
        verified.socket.destroy();
      }
      reject(err);
    };

    opts.onSend?.();
    const req = http.request({
      method: opts.method,
      path: opts.path,
      headers,
      createConnection: () => verified.socket,
    });

    if (remainingMs > 0) {
      timer = setTimeout(() => {
        req.destroy();
        fail(new Error(`PQ HTTPS request timed out after ${String(timeoutMs)} ms`));
      }, remainingMs);
      timer.unref();
    }

    req.on('error', (err) => {
      fail(err);
    });

    if (signal !== undefined) {
      onAbort = () => {
        req.destroy();
        fail(new Error('PQ HTTPS request aborted'));
      };
      signal.addEventListener('abort', onAbort, { once: true });
    }

    req.on('response', (res) => {
      const chunks: Buffer[] = [];
      let total = 0;

      res.on('data', (chunk: Buffer | string) => {
        const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk;
        total += buf.length;
        if (total > maxResponseBytes) {
          res.destroy();
          fail(new Error(`Remote response exceeded ${String(maxResponseBytes)} byte limit`));
          return;
        }
        chunks.push(buf);
      });

      res.on('error', (err) => {
        fail(err);
      });

      res.once('end', () => {
        if (settled) return;
        settled = true;
        cleanupTimer();
        if (!verified.socket.destroyed) {
          verified.socket.end();
        }
        resolve({
          statusCode: res.statusCode ?? 0,
          headers: res.headers,
          body: Buffer.concat(chunks, total),
          pqGroup: verified.pqGroup,
          fingerprint256: verified.fingerprint256,
          path: verified.path,
        });
      });
    });

    if (bodyBuf !== null && bodyBuf.length > 0) {
      req.end(bodyBuf);
    } else {
      req.end();
    }
  });
}

function parseAndVerifyHostInfo(
  rawBody: Buffer,
  socketFingerprint256: string,
  verifiedPqGroup: string,
): RemoteHostInfoResponse & { verifiedPqGroup: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawBody.toString('utf8'));
  } catch {
    throw new Error('Remote host returned invalid JSON for /remote/info');
  }

  if (!isRecord(parsed) || parsed.version !== 1) {
    throw new Error('Unsupported /remote/info response format');
  }

  if (
    typeof parsed.hostId !== 'string' ||
    parsed.hostId.length === 0 ||
    typeof parsed.name !== 'string' ||
    parsed.name.length === 0 ||
    typeof parsed.certFingerprint256 !== 'string' ||
    typeof parsed.identityPubKeyPem !== 'string' ||
    typeof parsed.certBindingSignature !== 'string' ||
    typeof parsed.shortCode !== 'string' ||
    typeof parsed.pqGroup !== 'string' ||
    !Array.isArray(parsed.capabilities) ||
    !parsed.capabilities.every(isRemoteScopeValue) ||
    typeof parsed.pairingOpen !== 'boolean'
  ) {
    throw new Error('Remote host /remote/info response is missing required fields');
  }

  if (parsed.pqGroup !== PQ_TLS_GROUP || verifiedPqGroup !== PQ_TLS_GROUP) {
    throw new Error(`Remote host did not negotiate ${PQ_TLS_GROUP}`);
  }

  if (!fingerprintsEqual(parsed.certFingerprint256, socketFingerprint256)) {
    throw new Error('Remote host /remote/info certificate fingerprint does not match TLS peer certificate');
  }

  if (!verifyCertBinding(parsed.hostId, socketFingerprint256, parsed.identityPubKeyPem, parsed.certBindingSignature)) {
    throw new Error('Remote host ML-DSA-65 certificate binding signature verification failed');
  }

  const expectedShortCode = formatShortCode(parsed.hostId, socketFingerprint256);
  if (parsed.shortCode.toUpperCase() !== expectedShortCode) {
    throw new Error('Remote host short code does not match verified hostId and certificate fingerprint');
  }

  return {
    version: 1,
    hostId: parsed.hostId,
    name: parsed.name,
    certFingerprint256: socketFingerprint256,
    identityPubKeyPem: parsed.identityPubKeyPem,
    certBindingSignature: parsed.certBindingSignature,
    shortCode: expectedShortCode,
    pqGroup: verifiedPqGroup,
    capabilities: [...parsed.capabilities],
    pairingOpen: parsed.pairingOpen,
    verifiedPqGroup,
  };
}

/**
 * Fetch and cryptographically verify a remote Portato host's `/remote/info`:
 * enforces TLS 1.3 `X25519MLKEM768`, verifies the ML-DSA-65 certificate binding
 * signature against the actual TLS peer certificate, and verifies the short code.
 */
export async function fetchRemoteHostInfo(
  opts: FetchRemoteHostInfoOptions,
): Promise<RemoteHostInfoResponse & { verifiedPqGroup: string }> {
  const response = await requestOverPqTls({
    host: opts.host,
    port: opts.port,
    method: 'GET',
    path: '/remote/info',
    expectedFingerprint256: opts.expectedFingerprint256,
    timeoutMs: opts.timeoutMs,
    maxResponseBytes: MAX_CLIENT_INFO_BYTES,
    via: opts.via ?? null,
  });

  if (response.statusCode !== 200) {
    const message = parseErrorMessageFromBody(
      response.body,
      `Remote host /remote/info failed with HTTP ${String(response.statusCode)}`,
    );
    throw new RemoteGatewayHttpError(response.statusCode, message);
  }

  return parseAndVerifyHostInfo(response.body, response.fingerprint256, response.pqGroup);
}

/**
 * Pair with a remote Portato host over PQ TLS:
 * 1. Requires an out-of-band `expectedShortCode` or `expectedFingerprint256` BEFORE opening any socket.
 * 2. Fetches & verifies `/remote/info` (PQ TLS + ML-DSA-65 binding + expectedShortCode/expectedHostId/fingerprint).
 *    If any check fails, rejects BEFORE transmitting the PIN proof so a MITM never learns or replays it.
 * 3. Sends a cert-and-host-bound `pinProof` over `POST /remote/pair` strictly pinned to the verified
 *    leaf TLS certificate fingerprint (the raw PIN never crosses the wire).
 */
export async function pairWithRemoteHost(opts: PairWithRemoteHostOptions): Promise<PairCompletionResult> {
  const rawExpectedShortCode = typeof opts.expectedShortCode === 'string' ? opts.expectedShortCode.trim() : '';
  const rawExpectedFingerprint =
    typeof opts.expectedFingerprint256 === 'string' ? opts.expectedFingerprint256.trim() : '';
  if (rawExpectedShortCode.length === 0 && rawExpectedFingerprint.length === 0) {
    throw new Error('Host verification code or certificate fingerprint is required before pairing.');
  }

  let normalizedExpectedShortCode: string | null = null;
  if (rawExpectedShortCode.length > 0) {
    normalizedExpectedShortCode = normalizeShortCode(rawExpectedShortCode);
    if (normalizedExpectedShortCode === null) {
      throw new Error(`Invalid host verification code (${rawExpectedShortCode}); expected XXXX-XXXX.`);
    }
  }

  const startedAt = Date.now();
  const info = await fetchRemoteHostInfo({
    host: opts.host,
    port: opts.port,
    expectedFingerprint256: rawExpectedFingerprint.length > 0 ? rawExpectedFingerprint : undefined,
    timeoutMs: opts.timeoutMs,
    via: opts.via ?? null,
  });

  if (opts.expectedHostId !== undefined && info.hostId !== opts.expectedHostId) {
    throw new Error('Remote host ID does not match expected host ID');
  }

  if (normalizedExpectedShortCode !== null) {
    if (info.shortCode.toUpperCase() !== normalizedExpectedShortCode) {
      throw new Error(
        `Remote host verification code (${info.shortCode}) does not match expected code (${normalizedExpectedShortCode})`,
      );
    }
  }

  let pairRequestTimeoutMs = opts.timeoutMs;
  if (opts.timeoutMs !== undefined && opts.timeoutMs > 0) {
    const remaining = opts.timeoutMs - (Date.now() - startedAt);
    if (remaining <= 0) {
      throw new Error(`Remote pairing timed out after ${String(opts.timeoutMs)} ms`);
    }
    pairRequestTimeoutMs = remaining;
  }

  const pinProof = computePairingPinProof(opts.pin, info.hostId, info.certFingerprint256);
  const requestBody = JSON.stringify({
    pinProof,
    deviceName: opts.deviceName,
    ...(opts.deviceHostId !== undefined ? { deviceHostId: opts.deviceHostId } : {}),
    ...(opts.scope !== undefined ? { scope: opts.scope } : {}),
    ...(opts.requestSecret !== undefined ? { requestSecret: opts.requestSecret } : {}),
  });

  const response = await requestOverPqTls({
    host: opts.host,
    port: opts.port,
    method: 'POST',
    path: '/remote/pair',
    headers: {
      'content-type': 'application/json; charset=utf-8',
    },
    body: requestBody,
    expectedFingerprint256: info.certFingerprint256,
    timeoutMs: pairRequestTimeoutMs,
    maxResponseBytes: MAX_CLIENT_INFO_BYTES,
    via: opts.via ?? null,
  });

  if (response.statusCode !== 200) {
    const message = parseErrorMessageFromBody(
      response.body,
      `Remote pairing failed with HTTP ${String(response.statusCode)}`,
    );
    throw new RemoteGatewayHttpError(response.statusCode, message);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(response.body.toString('utf8'));
  } catch {
    throw new Error('Remote host returned invalid JSON for /remote/pair');
  }

  if (
    !isRecord(parsed) ||
    typeof parsed.deviceId !== 'string' ||
    parsed.deviceId.length === 0 ||
    typeof parsed.deviceToken !== 'string' ||
    parsed.deviceToken.length === 0 ||
    !isRemoteScopeValue(parsed.scope) ||
    typeof parsed.hostId !== 'string' ||
    typeof parsed.name !== 'string' ||
    parsed.name.length === 0 ||
    typeof parsed.certFingerprint256 !== 'string' ||
    typeof parsed.identityPubKeyPem !== 'string' ||
    typeof parsed.certBindingSignature !== 'string' ||
    typeof parsed.shortCode !== 'string'
  ) {
    throw new Error('Remote host /remote/pair response is missing required fields');
  }

  if (parsed.hostId !== info.hostId) {
    throw new Error('Pairing response hostId does not match verified /remote/info hostId');
  }
  if (!fingerprintsEqual(parsed.certFingerprint256, info.certFingerprint256)) {
    throw new Error('Pairing response certificate fingerprint does not match pinned TLS certificate');
  }
  if (
    !verifyCertBinding(parsed.hostId, info.certFingerprint256, parsed.identityPubKeyPem, parsed.certBindingSignature)
  ) {
    throw new Error('Pairing response ML-DSA-65 certificate binding signature verification failed');
  }
  if (parsed.shortCode.toUpperCase() !== info.shortCode) {
    throw new Error('Pairing response short code does not match verified host short code');
  }
  if (opts.scope === 'inference' && parsed.scope !== 'inference') {
    throw new Error('Remote host returned an unexpected scope escalation during pairing');
  }

  return {
    deviceId: parsed.deviceId,
    deviceToken: parsed.deviceToken,
    scope: parsed.scope,
    hostId: parsed.hostId,
    name: parsed.name,
    certFingerprint256: info.certFingerprint256,
    identityPubKeyPem: parsed.identityPubKeyPem,
    certBindingSignature: parsed.certBindingSignature,
    shortCode: info.shortCode,
    pqGroup: info.verifiedPqGroup,
    ...(parsed.relay !== undefined ? { relay: parseRelayField(parsed.relay) } : {}),
    deviceKind: parseDeviceKindField(parsed.deviceKind),
    path: response.path,
  };
}

/**
 * Ask a host's user to approve pairing: verifies `/remote/info` (PQ TLS + ML-DSA-65 binding), then
 * sends `POST /remote/pair/request` pinned to that certificate. No PIN-derived data is sent.
 */
export async function requestRemotePairing(opts: RequestRemotePairingOptions): Promise<RemotePairRequestAccepted> {
  const startedAt = Date.now();
  const info = await fetchRemoteHostInfo({
    host: opts.host,
    port: opts.port,
    timeoutMs: opts.timeoutMs,
    via: opts.via ?? null,
  });
  if (opts.expectedHostId !== undefined && info.hostId !== opts.expectedHostId) {
    throw new Error('Remote host ID does not match expected host ID');
  }

  let remainingMs = opts.timeoutMs;
  if (opts.timeoutMs !== undefined && opts.timeoutMs > 0) {
    remainingMs = opts.timeoutMs - (Date.now() - startedAt);
    if (remainingMs <= 0) {
      throw new Error(`Remote pair request timed out after ${String(opts.timeoutMs)} ms`);
    }
  }

  opts.onSend?.(info.certFingerprint256);
  const response = await requestOverPqTls({
    host: opts.host,
    port: opts.port,
    method: 'POST',
    path: '/remote/pair/request',
    headers: { 'content-type': 'application/json; charset=utf-8' },
    body: JSON.stringify({
      requestSecret: opts.requestSecret,
      deviceName: opts.deviceName,
      ...(opts.deviceHostId !== undefined ? { deviceHostId: opts.deviceHostId } : {}),
    }),
    expectedFingerprint256: info.certFingerprint256,
    timeoutMs: remainingMs,
    maxResponseBytes: MAX_CLIENT_INFO_BYTES,
    via: opts.via ?? null,
  });
  if (response.statusCode !== 202) {
    const message = parseErrorMessageFromBody(
      response.body,
      `Remote pair request failed with HTTP ${String(response.statusCode)}`,
    );
    throw new RemoteGatewayHttpError(response.statusCode, message);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(response.body.toString('utf8'));
  } catch {
    throw new Error('Remote host returned invalid JSON for /remote/pair/request');
  }
  if (!isRecord(parsed) || parsed.status !== 'pending' || typeof parsed.expiresAt !== 'number') {
    throw new Error('Remote host /remote/pair/request response is missing required fields');
  }

  return {
    hostId: info.hostId,
    name: info.name,
    certFingerprint256: info.certFingerprint256,
    expiresAt: parsed.expiresAt,
  };
}

/**
 * Long-poll a pair request: the host answers at once when the status differs from `knownStatus`
 * or is final, else after `waitSeconds` (at most {@link MAX_PAIR_REQUEST_WAIT_S}).
 */
export async function pollRemotePairRequest(
  opts: RemotePairRequestTarget & { waitSeconds: number; knownStatus: PairRequestStatus },
): Promise<RemotePairRequestStatusResponse> {
  const query = new URLSearchParams({ wait: String(opts.waitSeconds), status: opts.knownStatus }).toString();
  const response = await requestOverPqTls({
    host: opts.host,
    port: opts.port,
    method: 'GET',
    path: `/remote/pair/request?${query}`,
    headers: { [PAIR_REQUEST_SECRET_HEADER]: opts.requestSecret },
    expectedFingerprint256: opts.certFingerprint256,
    timeoutMs: opts.timeoutMs,
    maxResponseBytes: MAX_CLIENT_INFO_BYTES,
    ...(opts.signal !== undefined ? { signal: opts.signal } : {}),
    via: opts.via ?? null,
  });
  if (response.statusCode !== 200) {
    const message = parseErrorMessageFromBody(
      response.body,
      `Remote pair request poll failed with HTTP ${String(response.statusCode)}`,
    );
    throw new RemoteGatewayHttpError(response.statusCode, message);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(response.body.toString('utf8'));
  } catch {
    throw new Error('Remote host returned invalid JSON for /remote/pair/request');
  }
  if (
    !isRecord(parsed) ||
    !isPairRequestStatusValue(parsed.status) ||
    (parsed.pinExpiresAt !== undefined && typeof parsed.pinExpiresAt !== 'number')
  ) {
    throw new Error('Remote host /remote/pair/request response is missing required fields');
  }
  return {
    status: parsed.status,
    pinExpiresAt: typeof parsed.pinExpiresAt === 'number' ? parsed.pinExpiresAt : null,
  };
}

/** Withdraw a pair request. A request the host no longer knows counts as withdrawn. */
export async function cancelRemotePairRequest(opts: RemotePairRequestTarget): Promise<void> {
  const response = await requestOverPqTls({
    host: opts.host,
    port: opts.port,
    method: 'DELETE',
    path: '/remote/pair/request',
    headers: { [PAIR_REQUEST_SECRET_HEADER]: opts.requestSecret },
    expectedFingerprint256: opts.certFingerprint256,
    timeoutMs: opts.timeoutMs,
    maxResponseBytes: MAX_CLIENT_INFO_BYTES,
    ...(opts.signal !== undefined ? { signal: opts.signal } : {}),
    via: opts.via ?? null,
  });
  if (response.statusCode !== 200 && response.statusCode !== 404) {
    const message = parseErrorMessageFromBody(
      response.body,
      `Remote pair request cancel failed with HTTP ${String(response.statusCode)}`,
    );
    throw new RemoteGatewayHttpError(response.statusCode, message);
  }
}

/** One authenticated `GET /remote/ping`: the host reads this Mac's current labels, and answers with its own id and Name. */
export async function pingRemoteHost(opts: PingRemoteHostOptions): Promise<RemotePingResult> {
  const response = await requestOverPqTls({
    host: opts.host,
    port: opts.port,
    method: 'GET',
    path: '/remote/ping',
    headers: deviceAuthHeaders(opts.deviceToken, opts.labels),
    expectedFingerprint256: opts.certFingerprint256,
    timeoutMs: opts.timeoutMs,
    maxResponseBytes: MAX_CLIENT_INFO_BYTES,
    via: opts.via ?? null,
  });
  if (response.statusCode !== 200) {
    throw new RemoteGatewayHttpError(
      response.statusCode,
      `Remote ping failed with HTTP ${String(response.statusCode)}`,
    );
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(response.body.toString('utf8'));
  } catch {
    throw new Error('Remote host returned invalid JSON for /remote/ping');
  }
  if (
    !isRecord(parsed) ||
    parsed.ok !== true ||
    typeof parsed.hostId !== 'string' ||
    parsed.hostId.length === 0 ||
    typeof parsed.name !== 'string' ||
    parsed.name.length === 0 ||
    !isRemoteScopeValue(parsed.scope) ||
    typeof parsed.pqGroup !== 'string' ||
    typeof parsed.engineRunning !== 'boolean'
  ) {
    throw new Error('Remote host /remote/ping response is missing required fields');
  }
  const relay = parsed.relay === undefined || parsed.relay === null ? parsed.relay : parseRelayField(parsed.relay);
  if (relay === null && parsed.relay !== null) {
    throw new Error('Remote host /remote/ping response has a relay this Mac cannot use');
  }
  const deviceKind = parseDeviceKindField(parsed.deviceKind);
  return {
    ok: true,
    hostId: parsed.hostId,
    name: parsed.name,
    scope: parsed.scope,
    pqGroup: parsed.pqGroup,
    engineRunning: parsed.engineRunning,
    ...(isRemoteHostEngine(parsed.engine) ? { engine: parsed.engine } : {}),
    ...(relay !== undefined ? { relay } : {}),
    ...(deviceKind !== null ? { deviceKind } : {}),
    path: response.path,
  };
}

/** Ends this device's own pairing on the host. A host that no longer knows the token has nothing left to end. */
export async function unpairFromRemoteHost(opts: PingRemoteHostOptions): Promise<void> {
  const response = await requestOverPqTls({
    host: opts.host,
    port: opts.port,
    method: 'DELETE',
    path: '/remote/pair',
    headers: deviceAuthHeaders(opts.deviceToken, opts.labels),
    expectedFingerprint256: opts.certFingerprint256,
    timeoutMs: opts.timeoutMs,
    maxResponseBytes: MAX_CLIENT_INFO_BYTES,
    via: opts.via ?? null,
  });
  if (response.statusCode !== 200 && response.statusCode !== 401) {
    throw new RemoteGatewayHttpError(
      response.statusCode,
      `Remote unpair failed with HTTP ${String(response.statusCode)}`,
    );
  }
}

export interface RequestManagedHostOptions extends Omit<PingRemoteHostOptions, 'timeoutMs'> {
  request: RemoteHostApiRequest;
  timeoutMs: number;
  signal?: AbortSignal;
  onSend?: () => void;
}

/** One authenticated `/remote/manage/*` call, with the host's answer as it came. */
export async function requestManagedHost(opts: RequestManagedHostOptions): Promise<PqTlsHttpResponse> {
  const body = 'body' in opts.request ? JSON.stringify(opts.request.body) : undefined;
  return await requestOverPqTls({
    host: opts.host,
    port: opts.port,
    method: opts.request.method,
    path: `${MANAGE_PREFIX}${opts.request.path}`,
    headers: {
      ...deviceAuthHeaders(opts.deviceToken, opts.labels),
      ...(body !== undefined ? { 'content-type': 'application/json' } : {}),
    },
    ...(body !== undefined ? { body } : {}),
    expectedFingerprint256: opts.certFingerprint256,
    timeoutMs: opts.timeoutMs,
    maxResponseBytes: MAX_MANAGE_RESPONSE_BYTES,
    via: opts.via ?? null,
    ...(opts.signal !== undefined ? { signal: opts.signal } : {}),
    ...(opts.onSend !== undefined ? { onSend: opts.onSend } : {}),
  });
}
