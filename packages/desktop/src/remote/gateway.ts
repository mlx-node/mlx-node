/**
 * Post-quantum TLS 1.3 (`X25519MLKEM768`) Remote Host Gateway and PQ-verified
 * client pairing helpers for Portato Remote Access.
 *
 * Host endpoints:
 * - `GET  /remote/info`  — public PQ-bound host identity & capabilities
 * - `POST /remote/pair`  — single-use PIN exchange for a scoped device token
 * - `GET  /remote/ping`  — authenticated health/scope/engine status check
 * - `GET  /remote/engine/live` — authenticated read-only host engine live telemetry
 * - `GET  /remote/engine/series` — authenticated read-only host engine telemetry series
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

import type { HostSharingMode, RemoteScope, RpcPort } from '@mlx-node/dashboard';

import {
  computePairingPinProof,
  createPqTlsClientOptions,
  createPqTlsServerOptions,
  fingerprintsEqual,
  formatShortCode,
  normalizeShortCode,
  PQ_TLS_GROUP,
  verifyCertBinding,
  verifyPqServerSocket,
  verifyPqSocket,
  type HostIdentity,
} from './pq-tls.js';
import type { RemoteStore } from './store.js';
import { acceptWebSocketUpgrade, createWsRpcPort, rejectHttpUpgrade, type WsOptions } from './ws.js';

const MAX_PAIR_BODY_BYTES = 16 * 1024;
const MAX_CLIENT_INFO_BYTES = 64 * 1024;
const DEFAULT_CLIENT_MAX_RESPONSE_BYTES = 1024 * 1024;
const DEFAULT_CLIENT_TIMEOUT_MS = 10_000;
const SERVER_HEADERS_TIMEOUT_MS = 30_000;
const MAX_ENGINE_SERIES_BUCKETS = 2000;
const MAX_CONCURRENT_ENGINE_TELEMETRY = 8;
const INTEGER_QUERY_RE = /^-?\d+$/;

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
}

export interface RemotePingResponse {
  ok: true;
  hostId: string;
  name: string;
  scope: RemoteScope;
  pqGroup: string;
  engineRunning: boolean;
}

export interface RemoteGatewayOptions {
  identity: HostIdentity;
  store: RemoteStore;
  getMode: () => HostSharingMode;
  getHostName: () => string;
  port: number;
  host?: string;
  getInferenceTarget: () => InferenceTarget | null;
  openControlPort?: () => Promise<RpcPort | null>;
  getEngineLive?: () => Promise<unknown>;
  getEngineSeries?: (query: { from: number; to: number; bucketMs: number }) => Promise<unknown>;
  onConnectionsChange?: (connectedDeviceIds: ReadonlySet<string>, count: number) => void;
  wsOptions?: WsOptions;
}

export type GatewayBoundFamily = 'dual' | 'ipv4' | 'ipv6';

export interface RemoteGateway {
  start(): Promise<{ port: number }>;
  stop(): Promise<void>;
  disconnectDevice(deviceId: string): void;
  disconnectControlSessions(): void;
  getConnectedDeviceIds(): ReadonlySet<string>;
  getActiveConnectionCount(): number;
  getBoundPort(): number | null;
  getBoundFamily(): GatewayBoundFamily | null;
}

export interface VerifiedPqTlsConnection {
  socket: tls.TLSSocket;
  protocol: string;
  pqGroup: string;
  fingerprint256: string;
}

export interface PqTlsSocketOptions {
  host: string;
  port: number;
  expectedFingerprint256?: string;
  servername?: string;
  timeoutMs?: number;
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
}

export interface PqTlsHttpResponse {
  statusCode: number;
  headers: IncomingHttpHeaders;
  body: Buffer;
  pqGroup: string;
  fingerprint256: string;
}

export interface FetchRemoteHostInfoOptions {
  host: string;
  port: number;
  expectedFingerprint256?: string;
  timeoutMs?: number;
}

export interface PairWithRemoteHostOptions {
  host: string;
  port: number;
  pin: string;
  deviceName: string;
  scope?: RemoteScope;
  expectedShortCode?: string;
  expectedHostId?: string;
  expectedFingerprint256?: string;
  timeoutMs?: number;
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

type ReadJsonBodyResult = { ok: true; data: unknown } | { ok: false; status: 400 | 413; error: string };

function readJsonBody(req: IncomingMessage, maxBytes: number): Promise<ReadJsonBodyResult> {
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

    const finish = (result: ReadJsonBodyResult): void => {
      if (settled) return;
      settled = true;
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

function isInferenceProxyPath(pathname: string): boolean {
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

function formatHostHeader(host: string, port: number): string {
  const formattedHost = host.includes(':') && !host.startsWith('[') ? `[${host}]` : host;
  return port === 443 ? formattedHost : `${formattedHost}:${String(port)}`;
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
  terminate: () => void;
  closeControlDisabled: () => void;
}

interface PendingControlUpgrade {
  deviceId: string;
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
  const activeSessions = new Set<ActiveControlSession>();
  const pendingUpgrades = new Set<PendingControlUpgrade>();
  const activeProxyCalls = new Set<ActiveProxyCall>();

  let boundPort: number | null = null;
  let boundFamily: GatewayBoundFamily | null = null;
  let started = false;
  let stopping = false;
  let activeEngineTelemetryCalls = 0;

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

  const capabilitiesForMode = (mode: HostSharingMode): RemoteScope[] => {
    if (mode === 'control') return ['inference', 'control'];
    if (mode === 'inference') return ['inference'];
    return [];
  };

  const handleInfoRequest = (req: IncomingMessage, res: ServerResponse): void => {
    if ((req.method ?? 'GET').toUpperCase() !== 'GET') {
      sendJson(res, 405, { error: { type: 'method_not_allowed', message: 'Method not allowed.' } });
      return;
    }
    const mode = getMode();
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
      pairingOpen: mode !== 'off' && store.getActivePairing() !== null,
    };
    sendJson(res, 200, payload);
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

    const { pinProof, deviceName, scope } = bodyResult.data;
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
      requestedScope: scope,
      maxAllowedScope,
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

    sendJson(res, 200, {
      deviceId: consumed.device.id,
      deviceToken: consumed.deviceToken,
      scope: consumed.device.scope,
      hostId: identity.hostId,
      name: getHostName(),
      certFingerprint256: identity.certFingerprint256,
      identityPubKeyPem: identity.identityPubKeyPem,
      certBindingSignature: identity.certBindingSignature,
      shortCode: identity.shortCode,
    });
  };

  const handlePingRequest = (req: IncomingMessage, res: ServerResponse): void => {
    if ((req.method ?? 'GET').toUpperCase() !== 'GET') {
      sendJson(res, 405, { error: { type: 'method_not_allowed', message: 'Method not allowed.' } });
      return;
    }
    const token = extractDeviceToken(req.headers);
    const device = token !== null ? store.authenticateDevice(token) : null;
    if (device === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }

    const payload: RemotePingResponse = {
      ok: true,
      hostId: identity.hostId,
      name: getHostName(),
      scope: device.scope,
      pqGroup: PQ_TLS_GROUP,
      engineRunning: getInferenceTarget() !== null,
    };
    sendJson(res, 200, payload);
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
    const token = extractDeviceToken(req.headers);
    const device = token !== null ? store.authenticateDevice(token) : null;
    if (device === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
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
    if (store.authenticateDevice(token!) === null) {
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
    const token = extractDeviceToken(req.headers);
    const device = token !== null ? store.authenticateDevice(token) : null;
    if (device === null) {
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
    if (store.authenticateDevice(token!) === null) {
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

    sendJson(res, 200, series);
  };

  const handleInferenceProxy = (req: IncomingMessage, res: ServerResponse, parsedUrl: URL): void => {
    if (getMode() === 'off') {
      sendJson(res, 403, {
        error: { type: 'sharing_disabled', message: 'Remote inference sharing is disabled on this host.' },
      });
      return;
    }

    const token = extractDeviceToken(req.headers);
    const device = token !== null ? store.authenticateDevice(token) : null;
    if (device === null) {
      sendJson(res, 401, { error: { type: 'unauthorized', message: 'Valid paired device token is required.' } });
      return;
    }

    const target = getInferenceTarget();
    if (target === null) {
      sendJson(res, 503, {
        error: {
          type: 'engine_unavailable',
          message: 'Inference engine is not running on this Mac.',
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
      void handlePairRequest(req, res).catch(() => {
        if (!res.headersSent && !res.destroyed) {
          sendJson(res, 500, { error: { type: 'internal_error', message: 'Internal pairing error.' } });
        }
      });
      return;
    }
    if (pathname === '/remote/ping') {
      handlePingRequest(req, res);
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

    const token = extractDeviceToken(req.headers);
    if (token === null) {
      rejectHttpUpgrade(socket, 401, 'Unauthorized');
      return;
    }
    const device = store.authenticateDevice(token);
    if (device === null) {
      rejectHttpUpgrade(socket, 401, 'Unauthorized');
      return;
    }

    if (getMode() !== 'control' || device.scope !== 'control') {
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

          if (getMode() !== 'control') {
            safeClosePort(opened);
            rejectPending(403, 'Remote control not permitted');
            return;
          }

          const refreshedDevice = store.authenticateDevice(token);
          if (refreshedDevice === null) {
            safeClosePort(opened);
            rejectPending(401, 'Unauthorized');
            return;
          }

          if (refreshedDevice.scope !== 'control') {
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
              if (getMode() !== 'control') {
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
              if (getMode() !== 'control') {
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

  const server = https.createServer(createPqTlsServerOptions(identity), handleRequest);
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

    disconnectDevice(deviceId: string): void {
      for (const pending of Array.from(pendingUpgrades)) {
        if (pending.deviceId === deviceId) {
          pending.abort(401, 'Unauthorized');
        }
      }
      for (const session of Array.from(activeSessions)) {
        if (session.deviceId === deviceId) {
          session.terminate();
        }
      }
      for (const call of Array.from(activeProxyCalls)) {
        if (call.deviceId === deviceId) {
          call.abort();
        }
      }
    },

    disconnectControlSessions(): void {
      for (const pending of Array.from(pendingUpgrades)) {
        pending.abort(403, 'Remote control not permitted');
      }
      for (const session of Array.from(activeSessions)) {
        session.closeControlDisabled();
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
export function openVerifiedPqTlsSocket(opts: PqTlsSocketOptions): Promise<VerifiedPqTlsConnection> {
  return new Promise<VerifiedPqTlsConnection>((resolve, reject) => {
    const timeoutMs = opts.timeoutMs ?? DEFAULT_CLIENT_TIMEOUT_MS;
    const tlsOptions = createPqTlsClientOptions({
      host: opts.host,
      port: opts.port,
      expectedFingerprint256: opts.expectedFingerprint256,
      servername: opts.servername,
    });

    const socket = tls.connect(tlsOptions);
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const cleanup = (): void => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      socket.off('secureConnect', onSecureConnect);
      socket.off('error', onError);
      socket.off('close', onClose);
    };

    const fail = (err: Error): void => {
      if (settled) return;
      settled = true;
      cleanup();
      socket.once('error', () => {
        // Swallow secondary socket errors during destroy().
      });
      if (!socket.destroyed) {
        socket.destroy();
      }
      reject(err);
    };

    const onError = (err: Error): void => {
      fail(err);
    };

    const onClose = (): void => {
      fail(new Error('TLS socket closed before handshake completed'));
    };

    const onSecureConnect = (): void => {
      const check = verifyPqSocket(socket, opts.expectedFingerprint256);
      if (!check.ok) {
        fail(new Error(`PQ TLS verification failed: ${check.reason}`));
        return;
      }
      settled = true;
      cleanup();
      resolve({
        socket,
        protocol: check.protocol,
        pqGroup: check.pqGroup,
        fingerprint256: check.fingerprint256,
      });
    };

    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        fail(new Error(`PQ TLS connection timed out after ${String(timeoutMs)} ms`));
      }, timeoutMs);
      timer.unref();
    }

    socket.once('secureConnect', onSecureConnect);
    socket.on('error', onError);
    socket.once('close', onClose);
  });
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

  const verified = await openVerifiedPqTlsSocket({
    host: opts.host,
    port: opts.port,
    expectedFingerprint256: opts.expectedFingerprint256,
    servername: opts.servername,
    timeoutMs,
  });

  if (verified.socket.destroyed) {
    throw new Error('PQ TLS socket closed before request could be sent');
  }

  const remainingMs = timeoutMs > 0 ? Math.max(1, timeoutMs - (Date.now() - startedAt)) : 0;

  return await new Promise<PqTlsHttpResponse>((resolve, reject) => {
    const bodyBuf =
      opts.body === undefined ? null : Buffer.isBuffer(opts.body) ? opts.body : Buffer.from(opts.body, 'utf8');

    const headers: OutgoingHttpHeaders = {
      Host: formatHostHeader(opts.host, opts.port),
      Connection: 'close',
      ...opts.headers,
    };
    if (bodyBuf !== null && headers['content-length'] === undefined && headers['Content-Length'] === undefined) {
      headers['Content-Length'] = String(bodyBuf.length);
    }

    let settled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const cleanupTimer = (): void => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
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
    ...(opts.scope !== undefined ? { scope: opts.scope } : {}),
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
  };
}
