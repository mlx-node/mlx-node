/**
 * Mode 2 (Remote Engine) loopback HTTP proxy.
 *
 * Runs inside Electron MAIN on the client machine (e.g. MacBook Air). Binds a
 * private `127.0.0.1:0` HTTP server, publishes `~/.mlx-node/desktop/inference.json`
 * with MAIN's `pid`, a fresh 32-byte `localToken`, and the remote host's model
 * list, and transparently tunnels `/v1/*`, `/health`, `/v1/health`, and `/`
 * requests to either:
 *   - a paired Portato Remote Host over post-quantum TLS 1.3 (`X25519MLKEM768`)
 *     with constant-time leaf certificate fingerprint pinning verified BEFORE
 *     any HTTP request bytes or `deviceToken` are written; or
 *   - a standalone `mlx serve` HTTP(S) base URL.
 *
 * Strictly native-addon-free.
 */

import { randomBytes, timingSafeEqual } from 'node:crypto';
import http, {
  type IncomingHttpHeaders,
  type IncomingMessage,
  type OutgoingHttpHeaders,
  type ServerResponse,
} from 'node:http';
import https from 'node:https';
import type { AddressInfo } from 'node:net';
import tls from 'node:tls';

import type { RemoteConnectionStatus } from '@mlx-node/dashboard';
import {
  publishDesktopEndpoint,
  type DesktopEndpoint,
  type DesktopEndpointModel,
  type DesktopEndpointReasoningEffort,
} from '@mlx-node/server/host/desktop-endpoint';

import { createPqTlsClientOptions, PQ_TLS_GROUP, verifyPqSocket } from './pq-tls.js';

export type RemoteEngineTarget =
  | {
      kind: 'portato';
      hostId: string;
      hostName: string;
      host: string;
      port: number;
      certFingerprint256: string;
      deviceToken: string;
    }
  | {
      kind: 'mlx-serve';
      hostId: string;
      hostName: string;
      baseUrl: string;
      token?: string | null;
    };

export interface RemoteEngineProxyStatusUpdate {
  status: RemoteConnectionStatus;
  pqGroup: string | null;
  error: string | null;
  modelsCount: number;
  localUrl: string | null;
}

export interface RemoteEngineProxySnapshot {
  localUrl: string | null;
  localToken: string | null;
  status: RemoteConnectionStatus;
  pqGroup: string | null;
  modelsCount: number;
  error: string | null;
}

export type DesktopEndpointPublisher = (endpoint: DesktopEndpoint) => Promise<() => Promise<void>>;

export interface RemoteEngineProxyOptions {
  target: RemoteEngineTarget;
  /** Custom publisher seam for tests; defaults to {@link publishDesktopEndpoint}. */
  publishEndpoint?: DesktopEndpointPublisher;
  /** Periodic remote health + models poll interval in ms (`0` disables timer). Defaults to `10_000`. */
  healthIntervalMs?: number;
  /** Timeout in ms for health/models probe requests (proxied inference requests never time out). Defaults to `10_000`. */
  probeTimeoutMs?: number;
  onStatus?: (update: RemoteEngineProxyStatusUpdate) => void;
}

export interface RemoteEngineProxyStartOptions {
  /** When true, bind loopback + probe remote host without publishing `inference.json` or starting health polls until {@link RemoteEngineProxy.activatePublication} is called. */
  deferPublish?: boolean;
}

export interface RemoteEngineProxy {
  start(opts?: RemoteEngineProxyStartOptions): Promise<void>;
  activatePublication(): Promise<void>;
  republishNow(): Promise<void>;
  pausePublication(): Promise<void>;
  resumePublication(): void;
  updateTargetAddress(host: string, port: number): void;
  getSnapshot(): RemoteEngineProxySnapshot;
  stop(): Promise<void>;
}

const DEFAULT_HEALTH_INTERVAL_MS = 10_000;
const DEFAULT_PROBE_TIMEOUT_MS = 10_000;
const MAX_PROBE_BODY_BYTES = 16 * 1024 * 1024;
const BEARER_PREFIX = 'bearer ';

/** Routes reachable without a local token when no credential is offered (mirrors `@mlx-node/server`). */
const UNAUTHENTICATED_PATHS = new Set(['/', '/health', '/v1/health']);

/** RFC 7230 §6.1 hop-by-hop headers that proxies must not forward verbatim. */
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

interface VerifiedPqConnection {
  socket: tls.TLSSocket;
  pqGroup: string;
}

interface ActiveUpstreamHandle {
  abort: () => void;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function validateHostAndPort(host: string, port: number): void {
  if (typeof host !== 'string' || host.trim().length === 0) {
    throw new Error('Target host must be a non-empty string');
  }
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new RangeError(`Target port must be an integer between 1 and 65535, got ${String(port)}`);
  }
}

function parseMlxServeBaseUrl(rawUrl: string): URL {
  const parsed = new URL(rawUrl);
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported mlx-serve baseUrl protocol: ${parsed.protocol}`);
  }
  if (parsed.hostname.length === 0) {
    throw new Error('mlx-serve baseUrl must include a hostname');
  }
  return parsed;
}

function formatHostHeader(host: string, port: number, defaultPort: number): string {
  const bare = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
  const formattedHost = bare.includes(':') ? `[${bare}]` : bare;
  return port === defaultPort ? formattedHost : `${formattedHost}:${String(port)}`;
}

function joinBasePath(basePathname: string, requestPathWithQuery: string): string {
  const normalizedBase = basePathname.endsWith('/') ? basePathname.slice(0, -1) : basePathname;
  if (normalizedBase.length === 0) {
    return requestPathWithQuery;
  }
  return `${normalizedBase}${requestPathWithQuery}`;
}

function isAllowedProxyPath(pathname: string): boolean {
  return (
    pathname === '/' ||
    pathname === '/health' ||
    pathname === '/v1/health' ||
    pathname === '/v1' ||
    pathname.startsWith('/v1/')
  );
}

function parseNormalizedLocalUrl(rawUrl: string | undefined): { pathname: string; pathWithQuery: string } | null {
  const raw = rawUrl ?? '/';
  if (raw.startsWith('//')) {
    return null;
  }
  try {
    const parsed = new URL(raw, 'http://127.0.0.1');
    return {
      pathname: parsed.pathname,
      pathWithQuery: `${parsed.pathname}${parsed.search}`,
    };
  } catch {
    return null;
  }
}

/** Extract `x-api-key` (checked first) or `Authorization: Bearer <token>`; rejects array-valued headers. */
function extractPresentedToken(req: IncomingMessage): string | null {
  const apiKey = req.headers['x-api-key'];
  if (apiKey !== undefined) {
    return typeof apiKey === 'string' ? apiKey : null;
  }
  const authorization = req.headers.authorization;
  if (typeof authorization !== 'string') return null;
  if (authorization.length <= BEARER_PREFIX.length) return null;
  if (authorization.slice(0, BEARER_PREFIX.length).toLowerCase() !== BEARER_PREFIX) return null;
  return authorization.slice(BEARER_PREFIX.length);
}

function hasCredential(req: IncomingMessage): boolean {
  return req.headers['x-api-key'] !== undefined || req.headers.authorization !== undefined;
}

function tokensMatch(presented: string, expected: string): boolean {
  if (presented === '' || expected === '') return false;
  const presentedBytes = Buffer.from(presented, 'utf8');
  const expectedBytes = Buffer.from(expected, 'utf8');
  if (presentedBytes.length !== expectedBytes.length) return false;
  return timingSafeEqual(presentedBytes, expectedBytes);
}

function isAuthorized(req: IncomingMessage, expected: string): boolean {
  const presented = extractPresentedToken(req);
  if (presented === null) return false;
  return tokensMatch(presented, expected);
}

function sendJsonError(
  res: ServerResponse,
  statusCode: number,
  errorType: string,
  message: string,
  extraHeaders?: OutgoingHttpHeaders,
): void {
  if (res.headersSent || res.destroyed) return;
  res.writeHead(statusCode, {
    'Content-Type': 'application/json',
    ...extraHeaders,
  });
  res.end(
    JSON.stringify({
      error: {
        type: errorType,
        message,
        code: null,
        param: null,
      },
    }),
  );
}

function sendUnauthorized(res: ServerResponse): void {
  sendJsonError(res, 401, 'authentication_error', 'Missing or invalid API key', {
    'WWW-Authenticate': 'Bearer realm="mlx-node"',
  });
}

function connectionHeaderTokens(headers: IncomingHttpHeaders): Set<string> {
  const tokens = new Set<string>();
  const raw = headers.connection;
  const combined = Array.isArray(raw) ? raw.join(',') : raw;
  if (typeof combined !== 'string') return tokens;
  for (const part of combined.split(',')) {
    const trimmed = part.trim().toLowerCase();
    if (trimmed.length > 0) tokens.add(trimmed);
  }
  return tokens;
}

function filterRequestHeaders(
  incoming: IncomingHttpHeaders,
  hostHeader: string,
  upstreamAuthToken: string | null,
): OutgoingHttpHeaders {
  const dynamicHopByHop = connectionHeaderTokens(incoming);
  const out: OutgoingHttpHeaders = {};
  for (const [name, value] of Object.entries(incoming)) {
    if (value === undefined) continue;
    const lower = name.toLowerCase();
    if (
      lower === 'host' ||
      lower === 'authorization' ||
      lower === 'x-api-key' ||
      HOP_BY_HOP_HEADERS.has(lower) ||
      dynamicHopByHop.has(lower)
    ) {
      continue;
    }
    out[lower] = value;
  }
  out.host = hostHeader;
  out.connection = 'close';
  if (upstreamAuthToken !== null && upstreamAuthToken.length > 0) {
    out.authorization = `Bearer ${upstreamAuthToken}`;
  }
  return out;
}

function filterResponseHeaders(incoming: IncomingHttpHeaders): OutgoingHttpHeaders {
  const dynamicHopByHop = connectionHeaderTokens(incoming);
  const out: OutgoingHttpHeaders = {};
  for (const [name, value] of Object.entries(incoming)) {
    if (value === undefined) continue;
    const lower = name.toLowerCase();
    if (HOP_BY_HOP_HEADERS.has(lower) || dynamicHopByHop.has(lower)) {
      continue;
    }
    out[lower] = value;
  }
  return out;
}

function sanitizePathSegment(value: string, fallback: string): string {
  const cleaned = value.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^\.+/, '');
  return cleaned.length > 0 ? cleaned.slice(0, 128) : fallback;
}

function makeSyntheticRemoteModelPath(hostId: string, modelId: string): string {
  const safeHostId = sanitizePathSegment(hostId, 'remote');
  const safeId = sanitizePathSegment(modelId, 'model');
  return process.platform === 'win32' ? `C:\\remote\\${safeHostId}\\${safeId}` : `/remote/${safeHostId}/${safeId}`;
}

function sanitizeReasoningEfforts(raw: unknown): DesktopEndpointReasoningEffort[] | undefined {
  if (!Array.isArray(raw)) return undefined;
  const out: DesktopEndpointReasoningEffort[] = [];
  for (const item of raw) {
    if (typeof item !== 'object' || item === null || Array.isArray(item)) continue;
    const rec = item as Record<string, unknown>;
    if (typeof rec.value !== 'string' || rec.value.length === 0) continue;
    const entry: DesktopEndpointReasoningEffort = { value: rec.value };
    if (typeof rec.label === 'string' && rec.label.length > 0) {
      entry.label = rec.label;
    }
    if (rec.default === true) {
      entry.default = true;
    }
    out.push(entry);
  }
  return out.length > 0 ? out : undefined;
}

/**
 * Convert a remote `/v1/models` JSON payload into validated {@link DesktopEndpointModel} rows
 * guaranteed to satisfy `packages/server/src/host/desktop-endpoint.ts` validation on every OS.
 */
export function convertRemoteModelsPayload(payload: unknown, hostId: string): DesktopEndpointModel[] {
  if (typeof payload !== 'object' || payload === null) return [];
  const obj = payload as Record<string, unknown>;
  const rawList = Array.isArray(obj.data) ? obj.data : Array.isArray(obj.models) ? obj.models : [];

  const seen = new Set<string>();
  const models: DesktopEndpointModel[] = [];

  for (const rawItem of rawList) {
    if (typeof rawItem !== 'object' || rawItem === null || Array.isArray(rawItem)) continue;
    const item = rawItem as Record<string, unknown>;
    // Exclude non-chat capabilities (ASR, TTS, voice, rerank, embeddings) so Chat/Work
    // never offers or defaults to a checkpoint that cannot answer chat requests.
    const rawModality = typeof item.modality === 'string' ? item.modality.trim().toLowerCase() : '';
    const rawTask = typeof item.task === 'string' ? item.task.trim().toLowerCase() : '';
    if (rawModality === 'audio') continue;
    if (rawTask.length > 0 && rawTask !== 'chat' && rawTask !== 'decision') continue;

    const rawId = typeof item.id === 'string' ? item.id : typeof item.name === 'string' ? item.name : '';
    const id = rawId.trim();
    if (id.length === 0 || seen.has(id)) continue;
    seen.add(id);

    const rawFormat = item.format;
    const format: 'gguf' | 'mlx' =
      rawFormat === 'gguf' || (rawFormat !== 'mlx' && id.toLowerCase().includes('gguf')) ? 'gguf' : 'mlx';

    const base = typeof item.base === 'string' && item.base.trim().length > 0 ? item.base.trim() : id;
    const variant = typeof item.variant === 'string' && item.variant.trim().length > 0 ? item.variant.trim() : 'remote';

    const model: DesktopEndpointModel = {
      name: id,
      path: makeSyntheticRemoteModelPath(hostId, id),
      base,
      variant,
      format,
    };

    const rawModelType =
      typeof item.model_family === 'string' && item.model_family.trim().length > 0
        ? item.model_family.trim()
        : typeof item.modelType === 'string' && item.modelType.trim().length > 0
          ? item.modelType.trim()
          : undefined;
    if (rawModelType !== undefined) {
      model.modelType = rawModelType;
    }

    if (item.kind === 'chat' || item.kind === 'decision') {
      model.kind = item.kind;
    }

    if (typeof item.supports_images === 'boolean') {
      model.images = item.supports_images;
    } else if (typeof item.images === 'boolean') {
      model.images = item.images;
    }

    const efforts = sanitizeReasoningEfforts(item.reasoningEfforts ?? item.reasoning_efforts);
    if (efforts !== undefined) {
      model.reasoningEfforts = efforts;
    }

    models.push(model);
  }

  return models;
}

/**
 * Open a post-quantum TLS 1.3 (`X25519MLKEM768`) socket and verify both the
 * negotiated PQ group and the pinned leaf certificate fingerprint BEFORE
 * returning the socket to any HTTP request writer.
 */
function connectVerifiedPqSocket(
  host: string,
  port: number,
  expectedFingerprint256: string,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<VerifiedPqConnection> {
  return new Promise<VerifiedPqConnection>((resolve, reject) => {
    if (signal.aborted) {
      reject(new Error('Upstream connection aborted'));
      return;
    }

    const bareHost = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
    const socket = tls.connect(
      createPqTlsClientOptions({
        host: bareHost,
        port,
        expectedFingerprint256,
      }),
    );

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
      signal.removeEventListener('abort', onAbort);
    };

    const fail = (err: Error): void => {
      if (settled) return;
      settled = true;
      cleanup();
      socket.once('error', () => {
        // Ignore follow-up socket errors after rejection triggers destroy().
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
      fail(new Error('PQ TLS socket closed before handshake completed'));
    };

    const onAbort = (): void => {
      fail(new Error('PQ TLS connection aborted'));
    };

    const onSecureConnect = (): void => {
      const verification = verifyPqSocket(socket, expectedFingerprint256);
      if (!verification.ok) {
        fail(new Error(verification.reason));
        return;
      }
      settled = true;
      cleanup();
      socket.setNoDelay(true);
      socket.setTimeout(0);
      resolve({ socket, pqGroup: verification.pqGroup });
    };

    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        fail(new Error(`PQ TLS handshake timed out after ${String(timeoutMs)} ms`));
      }, timeoutMs);
      timer.unref();
    }

    socket.once('error', onError);
    socket.once('close', onClose);
    socket.once('secureConnect', onSecureConnect);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

export function createRemoteEngineProxy(opts: RemoteEngineProxyOptions): RemoteEngineProxy {
  const publishEndpoint: DesktopEndpointPublisher =
    opts.publishEndpoint ?? ((endpoint) => publishDesktopEndpoint(endpoint));
  const healthIntervalMs = opts.healthIntervalMs ?? DEFAULT_HEALTH_INTERVAL_MS;
  const probeTimeoutMs = opts.probeTimeoutMs ?? DEFAULT_PROBE_TIMEOUT_MS;

  if (!Number.isFinite(healthIntervalMs) || healthIntervalMs < 0) {
    throw new RangeError('healthIntervalMs must be a non-negative number');
  }
  if (!Number.isFinite(probeTimeoutMs) || probeTimeoutMs < 0) {
    throw new RangeError('probeTimeoutMs must be a non-negative number');
  }

  let currentPortatoHost = '';
  let currentPortatoPort = 0;
  let currentMlxBaseUrl: URL | null = null;

  if (opts.target.kind === 'portato') {
    validateHostAndPort(opts.target.host, opts.target.port);
    currentPortatoHost = opts.target.host;
    currentPortatoPort = opts.target.port;
  } else {
    currentMlxBaseUrl = parseMlxServeBaseUrl(opts.target.baseUrl);
  }

  let started = false;
  let startedAt = Date.now();
  let published = false;
  let publicationPaused = false;
  let stopped = false;
  let stopPromise: Promise<void> | null = null;

  let server: http.Server | null = null;
  let localUrl: string | null = null;
  let localToken: string | null = null;
  let unpublishHandle: (() => Promise<void>) | null = null;
  let healthTimer: ReturnType<typeof setTimeout> | null = null;
  let inFlightPoll: Promise<void> | null = null;
  let activePollAbortController: AbortController | null = null;
  let publishChain: Promise<void> = Promise.resolve();
  let initialProbeResult: { models: DesktopEndpointModel[]; pqGroup: string | null } | null = null;

  let status: RemoteConnectionStatus = 'disconnected';
  let pqGroup: string | null = null;
  let error: string | null = null;
  let modelsCount = 0;
  let lastPublishedModels: DesktopEndpointModel[] | null = null;
  let lastModelsSignature: string | null = null;

  const activeUpstreams = new Set<ActiveUpstreamHandle>();

  const enqueuePublishOp = <T>(fn: () => Promise<T>): Promise<T> => {
    const next = publishChain.then(fn, fn);
    publishChain = next.then(
      () => {},
      () => {},
    );
    return next;
  };

  const emitStatus = (): void => {
    try {
      opts.onStatus?.({
        status,
        pqGroup,
        error,
        modelsCount,
        localUrl,
      });
    } catch {
      // Never allow status listener faults to destabilize proxy I/O.
    }
  };

  const setStatus = (next: {
    status: RemoteConnectionStatus;
    pqGroup: string | null;
    error: string | null;
    modelsCount: number;
    localUrl: string | null;
  }): void => {
    const changed =
      status !== next.status ||
      pqGroup !== next.pqGroup ||
      error !== next.error ||
      modelsCount !== next.modelsCount ||
      localUrl !== next.localUrl;
    status = next.status;
    pqGroup = next.pqGroup;
    error = next.error;
    modelsCount = next.modelsCount;
    localUrl = next.localUrl;
    if (changed) {
      emitStatus();
    }
  };

  const createUpstreamRequest = async (params: {
    method: string;
    pathWithQuery: string;
    headers: IncomingHttpHeaders;
    timeoutMs: number;
    signal: AbortSignal;
  }): Promise<{
    upstreamReq: http.ClientRequest;
    verifiedPqGroup: string | null;
    cleanupTransport: () => void;
  }> => {
    if (opts.target.kind === 'portato') {
      const targetHost = currentPortatoHost;
      const targetPort = currentPortatoPort;
      const { socket, pqGroup: negotiatedGroup } = await connectVerifiedPqSocket(
        targetHost,
        targetPort,
        opts.target.certFingerprint256,
        params.timeoutMs,
        params.signal,
      );

      if (params.signal.aborted || stopped) {
        socket.destroy();
        throw new Error('Upstream request aborted');
      }

      const singleUseAgent = new http.Agent({ keepAlive: false });
      let used = false;
      singleUseAgent.createConnection = () => {
        if (used) {
          throw new Error('Single-use PQ TLS socket already consumed');
        }
        used = true;
        return socket;
      };

      const filteredHeaders = filterRequestHeaders(
        params.headers,
        formatHostHeader(targetHost, targetPort, 443),
        opts.target.deviceToken,
      );

      const upstreamReq = http.request({
        hostname: targetHost.startsWith('[') && targetHost.endsWith(']') ? targetHost.slice(1, -1) : targetHost,
        port: targetPort,
        path: params.pathWithQuery,
        method: params.method,
        headers: filteredHeaders,
        agent: singleUseAgent,
      });

      const cleanupTransport = (): void => {
        singleUseAgent.destroy();
        if (!socket.destroyed) {
          socket.destroy();
        }
      };

      return { upstreamReq, verifiedPqGroup: negotiatedGroup, cleanupTransport };
    }

    const baseUrl = currentMlxBaseUrl!;
    const isHttps = baseUrl.protocol === 'https:';
    const defaultPort = isHttps ? 443 : 80;
    const effectivePort = baseUrl.port.length > 0 ? Number(baseUrl.port) : defaultPort;
    const upstreamToken =
      typeof opts.target.token === 'string' && opts.target.token.length > 0 ? opts.target.token : null;
    const filteredHeaders = filterRequestHeaders(
      params.headers,
      formatHostHeader(baseUrl.hostname, effectivePort, defaultPort),
      upstreamToken,
    );
    const fullPath = joinBasePath(baseUrl.pathname, params.pathWithQuery);
    const requestOptions: http.RequestOptions = {
      hostname:
        baseUrl.hostname.startsWith('[') && baseUrl.hostname.endsWith(']')
          ? baseUrl.hostname.slice(1, -1)
          : baseUrl.hostname,
      port: effectivePort,
      path: fullPath,
      method: params.method,
      headers: filteredHeaders,
      agent: false,
    };

    const upstreamReq = isHttps ? https.request(requestOptions) : http.request(requestOptions);
    return {
      upstreamReq,
      verifiedPqGroup: null,
      cleanupTransport: () => {
        // Nothing extra beyond upstreamReq.destroy().
      },
    };
  };

  const probeUpstreamGet = async (
    path: string,
    externalSignal?: AbortSignal,
  ): Promise<{ statusCode: number; body: string; pqGroup: string | null }> => {
    if (stopped || externalSignal?.aborted) {
      throw new Error('Remote engine proxy stopped');
    }

    const controller = new AbortController();
    let upstreamReq: http.ClientRequest | null = null;
    let cleanupTransport: (() => void) | null = null;
    let timeoutTimer: ReturnType<typeof setTimeout> | null = null;

    const abortProbe = (): void => {
      controller.abort();
      upstreamReq?.destroy(new Error('Remote engine proxy stopped'));
      cleanupTransport?.();
    };

    const handle: ActiveUpstreamHandle = {
      abort: abortProbe,
    };
    activeUpstreams.add(handle);
    externalSignal?.addEventListener('abort', abortProbe, { once: true });

    try {
      const opened = await createUpstreamRequest({
        method: 'GET',
        pathWithQuery: path,
        headers: { accept: 'application/json' },
        timeoutMs: probeTimeoutMs,
        signal: controller.signal,
      });
      upstreamReq = opened.upstreamReq;
      cleanupTransport = opened.cleanupTransport;
      const verifiedPqGroup = opened.verifiedPqGroup;

      return await new Promise<{ statusCode: number; body: string; pqGroup: string | null }>((resolve, reject) => {
        let settled = false;
        const finish = (
          err: Error | null,
          result?: { statusCode: number; body: string; pqGroup: string | null },
        ): void => {
          if (settled) return;
          settled = true;
          if (timeoutTimer !== null) {
            clearTimeout(timeoutTimer);
            timeoutTimer = null;
          }
          if (err !== null) {
            upstreamReq?.destroy();
            cleanupTransport?.();
            reject(err);
          } else {
            resolve(result!);
          }
        };

        if (probeTimeoutMs > 0) {
          timeoutTimer = setTimeout(() => {
            finish(new Error(`Remote probe ${path} timed out after ${String(probeTimeoutMs)} ms`));
          }, probeTimeoutMs);
          timeoutTimer.unref();
        }

        upstreamReq!.on('error', (err) => {
          finish(err);
        });

        upstreamReq!.on('response', (upstreamRes) => {
          const chunks: Buffer[] = [];
          let totalBytes = 0;

          upstreamRes.on('data', (chunk: Buffer | string) => {
            const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk;
            totalBytes += buf.length;
            if (totalBytes > MAX_PROBE_BODY_BYTES) {
              upstreamRes.destroy();
              finish(new Error(`Remote probe ${path} response exceeded ${String(MAX_PROBE_BODY_BYTES)} bytes`));
              return;
            }
            chunks.push(buf);
          });

          upstreamRes.on('error', (err) => {
            finish(err);
          });

          upstreamRes.on('aborted', () => {
            finish(new Error(`Remote probe ${path} response aborted`));
          });

          upstreamRes.on('end', () => {
            const body = Buffer.concat(chunks, totalBytes).toString('utf8');
            finish(null, {
              statusCode: upstreamRes.statusCode ?? 0,
              body,
              pqGroup: verifiedPqGroup,
            });
          });
        });

        upstreamReq!.end();
      });
    } finally {
      externalSignal?.removeEventListener('abort', abortProbe);
      if (timeoutTimer !== null) {
        clearTimeout(timeoutTimer);
        timeoutTimer = null;
      }
      activeUpstreams.delete(handle);
      cleanupTransport?.();
    }
  };

  const probeRemote = async (
    signal?: AbortSignal,
  ): Promise<{ models: DesktopEndpointModel[]; pqGroup: string | null }> => {
    let healthRes = await probeUpstreamGet('/health', signal);
    if (healthRes.statusCode === 404) {
      healthRes = await probeUpstreamGet('/v1/health', signal);
    }
    if (healthRes.statusCode < 200 || healthRes.statusCode >= 300) {
      throw new Error(`Remote health check failed with HTTP ${String(healthRes.statusCode)}`);
    }

    const modelsRes = await probeUpstreamGet('/v1/models', signal);
    if (modelsRes.statusCode < 200 || modelsRes.statusCode >= 300) {
      throw new Error(`Remote /v1/models probe failed with HTTP ${String(modelsRes.statusCode)}`);
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(modelsRes.body);
    } catch (err) {
      throw new Error(`Remote /v1/models returned invalid JSON: ${errorMessage(err)}`, { cause: err });
    }

    const models = convertRemoteModelsPayload(parsed, opts.target.hostId);
    const negotiatedGroup =
      opts.target.kind === 'portato' ? (modelsRes.pqGroup ?? healthRes.pqGroup ?? PQ_TLS_GROUP) : null;
    return { models, pqGroup: negotiatedGroup };
  };

  const handleHttpRequest = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    const parsedUrl = parseNormalizedLocalUrl(req.url);
    if (parsedUrl === null) {
      sendJsonError(res, 400, 'invalid_request_error', 'Malformed request URL');
      return;
    }

    const { pathname, pathWithQuery } = parsedUrl;

    if (localToken === null) {
      sendJsonError(res, 503, 'api_error', 'Remote engine proxy is not ready');
      return;
    }

    const authorized = isAuthorized(req, localToken);
    if (!authorized && (!UNAUTHENTICATED_PATHS.has(pathname) || hasCredential(req))) {
      sendUnauthorized(res);
      return;
    }

    if (!isAllowedProxyPath(pathname)) {
      sendJsonError(res, 404, 'not_found_error', `Not found: ${pathname}`);
      return;
    }

    const method = (req.method ?? 'GET').toUpperCase();

    // Liveness probe at `/` — answered locally without forwarding upstream.
    if (pathname === '/') {
      if (method !== 'GET' && method !== 'HEAD') {
        sendJsonError(res, 405, 'invalid_request_error', `Method ${method} not allowed`, {
          Allow: 'GET, HEAD',
        });
        return;
      }
      const body = JSON.stringify({ service: 'mlx-node' });
      res.writeHead(200, {
        'Content-Type': 'application/json',
        'Content-Length': String(Buffer.byteLength(body, 'utf8')),
      });
      res.end(method === 'HEAD' ? undefined : body);
      return;
    }

    // Unauthenticated `/health` and `/v1/health` return liveness-only local metadata
    // without forwarding upstream with `deviceToken` (mirrors `@mlx-node/server`).
    if ((pathname === '/health' || pathname === '/v1/health') && !authorized) {
      const body = JSON.stringify({
        status: status === 'connected' ? 'ok' : 'degraded',
        uptimeMs: Math.max(0, Date.now() - startedAt),
        pid: process.pid,
      });
      res.writeHead(200, {
        'Content-Type': 'application/json',
        'Content-Length': String(Buffer.byteLength(body, 'utf8')),
      });
      res.end(method === 'HEAD' ? undefined : body);
      return;
    }

    // Never time out streaming inference connections.
    req.socket.setTimeout(0);
    res.socket?.setNoDelay(true);

    const controller = new AbortController();
    let upstreamReq: http.ClientRequest | null = null;
    let upstreamRes: IncomingMessage | null = null;
    let cleanupTransport: (() => void) | null = null;
    let clientDisconnected = false;

    const abortUpstream = (): void => {
      controller.abort();
      if (upstreamRes !== null && !upstreamRes.destroyed) {
        upstreamRes.destroy();
      }
      if (upstreamReq !== null && !upstreamReq.destroyed) {
        upstreamReq.destroy();
      }
      cleanupTransport?.();
    };

    const handle: ActiveUpstreamHandle = { abort: abortUpstream };
    activeUpstreams.add(handle);

    const onClientAbort = (): void => {
      if (clientDisconnected) return;
      clientDisconnected = true;
      abortUpstream();
      detachClientListeners();
    };

    const onReqClose = (): void => {
      if (!req.complete) {
        onClientAbort();
      }
    };

    const onResClose = (): void => {
      if (!res.writableEnded) {
        onClientAbort();
      }
    };

    req.on('aborted', onClientAbort);
    req.on('close', onReqClose);
    res.on('close', onResClose);

    const detachClientListeners = (): void => {
      req.off('aborted', onClientAbort);
      req.off('close', onReqClose);
      res.off('close', onResClose);
      activeUpstreams.delete(handle);
    };

    try {
      const opened = await createUpstreamRequest({
        method: req.method ?? 'GET',
        pathWithQuery,
        headers: req.headers,
        timeoutMs: 0,
        signal: controller.signal,
      });

      if (clientDisconnected || stopped) {
        opened.upstreamReq.destroy();
        opened.cleanupTransport();
        detachClientListeners();
        return;
      }

      upstreamReq = opened.upstreamReq;
      cleanupTransport = opened.cleanupTransport;
      upstreamReq.setTimeout(0);

      let finished = false;
      const complete = (): void => {
        if (finished) return;
        finished = true;
        detachClientListeners();
      };

      upstreamReq.on('error', (err) => {
        complete();
        cleanupTransport?.();
        if (clientDisconnected) return;
        if (!res.headersSent) {
          sendJsonError(res, 502, 'api_error', `Remote engine error: ${err.message}`);
        } else if (!res.destroyed) {
          res.destroy(err);
        }
      });

      upstreamReq.on('response', (uRes) => {
        upstreamRes = uRes;
        if (clientDisconnected || stopped) {
          uRes.destroy();
          complete();
          cleanupTransport?.();
          return;
        }

        const responseHeaders = filterResponseHeaders(uRes.headers);
        res.writeHead(uRes.statusCode ?? 502, uRes.statusMessage, responseHeaders);
        res.flushHeaders();

        uRes.on('error', (err) => {
          complete();
          cleanupTransport?.();
          if (!res.destroyed) {
            res.destroy(err);
          }
        });

        uRes.on('aborted', () => {
          complete();
          cleanupTransport?.();
          if (!res.writableEnded && !res.destroyed) {
            res.destroy();
          }
        });

        res.on('finish', () => {
          complete();
          cleanupTransport?.();
        });

        res.on('error', () => {
          onClientAbort();
          complete();
        });

        uRes.pipe(res);
      });

      req.on('error', (err) => {
        onClientAbort();
        complete();
        if (!res.headersSent && !res.destroyed) {
          sendJsonError(res, 400, 'invalid_request_error', `Client request stream error: ${err.message}`);
        }
      });

      req.pipe(upstreamReq);
    } catch (err) {
      detachClientListeners();
      cleanupTransport?.();
      if (clientDisconnected || stopped) return;
      sendJsonError(res, 502, 'api_error', `Remote engine unavailable: ${errorMessage(err)}`);
    }
  };

  const publishModelsSerialized = (models: DesktopEndpointModel[], force: boolean): Promise<boolean> => {
    return enqueuePublishOp(async () => {
      if (stopped || publicationPaused || localUrl === null || localToken === null) {
        return false;
      }
      const nextSig = JSON.stringify(models);
      if (!force && nextSig === lastModelsSignature) {
        return false;
      }
      const nextUnpublish = await publishEndpoint({
        version: 1,
        pid: process.pid,
        url: localUrl,
        token: localToken,
        models,
      });
      if (stopped) {
        unpublishHandle = null;
        await nextUnpublish().catch(() => {});
        return false;
      }
      unpublishHandle = nextUnpublish;
      lastPublishedModels = models;
      lastModelsSignature = nextSig;
      return true;
    });
  };

  const scheduleHealthPoll = (): void => {
    if (stopped || publicationPaused || !published || healthIntervalMs <= 0 || healthTimer !== null) return;
    healthTimer = setTimeout(() => {
      healthTimer = null;
      if (stopped || publicationPaused) return;
      const poll = runHealthPoll();
      inFlightPoll = poll;
      void poll.finally(() => {
        if (inFlightPoll === poll) {
          inFlightPoll = null;
        }
      });
    }, healthIntervalMs);
    healthTimer.unref();
  };

  const runHealthPoll = async (): Promise<void> => {
    if (stopped || publicationPaused || !published || localUrl === null || localToken === null) return;
    const pollAbort = new AbortController();
    activePollAbortController = pollAbort;
    try {
      const { models, pqGroup: negotiatedGroup } = await probeRemote(pollAbort.signal);
      if (stopped || publicationPaused) return;

      await publishModelsSerialized(models, false);
      if (stopped || publicationPaused) return;

      setStatus({
        status: 'connected',
        pqGroup: negotiatedGroup,
        error: null,
        modelsCount: models.length,
        localUrl,
      });
    } catch (err) {
      if (stopped || publicationPaused) return;
      setStatus({
        status: 'reconnecting',
        pqGroup: null,
        error: errorMessage(err),
        modelsCount,
        localUrl,
      });
    } finally {
      if (activePollAbortController === pollAbort) {
        activePollAbortController = null;
      }
      if (!stopped && !publicationPaused) {
        scheduleHealthPoll();
      }
    }
  };

  const activatePublicationInternal = async (): Promise<void> => {
    if (stopped) {
      throw new Error('Remote engine proxy has already been stopped');
    }
    if (!started || localUrl === null || localToken === null || initialProbeResult === null) {
      throw new Error('Remote engine proxy has not been started');
    }
    if (published) {
      await publishChain;
      return;
    }

    const { models, pqGroup: negotiatedGroup } = initialProbeResult;
    const didPublish = await publishModelsSerialized(models, true);
    if (stopped || !didPublish) {
      throw new Error('Remote engine proxy stopped during startup');
    }

    published = true;
    setStatus({
      status: 'connected',
      pqGroup: negotiatedGroup,
      error: null,
      modelsCount: models.length,
      localUrl,
    });
    scheduleHealthPoll();
  };

  const closeHttpServer = async (srv: http.Server): Promise<void> => {
    await new Promise<void>((resolve) => {
      srv.close(() => resolve());
      if (typeof srv.closeAllConnections === 'function') {
        srv.closeAllConnections();
      }
    });
  };

  return {
    async start(startOpts?: RemoteEngineProxyStartOptions): Promise<void> {
      if (stopped) {
        throw new Error('Remote engine proxy has already been stopped');
      }
      if (started) {
        throw new Error('Remote engine proxy has already been started');
      }
      started = true;
      startedAt = Date.now();

      setStatus({
        status: 'connecting',
        pqGroup: null,
        error: null,
        modelsCount: 0,
        localUrl: null,
      });

      const generatedToken = randomBytes(32).toString('base64url');
      localToken = generatedToken;

      const httpServer = http.createServer((req, res) => {
        void handleHttpRequest(req, res).catch((err: unknown) => {
          if (!res.headersSent && !res.destroyed) {
            sendJsonError(res, 500, 'api_error', errorMessage(err));
          } else if (!res.destroyed) {
            res.destroy();
          }
        });
      });
      // Allow long-running streaming inference turns without Node HTTP server timeouts.
      httpServer.requestTimeout = 0;
      httpServer.headersTimeout = 60_000;
      server = httpServer;

      try {
        const boundPort = await new Promise<number>((resolve, reject) => {
          const onError = (err: Error): void => {
            httpServer.off('listening', onListening);
            reject(err);
          };
          const onListening = (): void => {
            httpServer.off('error', onError);
            const addr = httpServer.address() as AddressInfo | null;
            if (addr === null || typeof addr === 'string') {
              reject(new Error('Loopback proxy bound without a numeric TCP port'));
              return;
            }
            resolve(addr.port);
          };
          httpServer.once('error', onError);
          httpServer.once('listening', onListening);
          httpServer.listen(0, '127.0.0.1');
        });

        if (stopped) {
          await closeHttpServer(httpServer);
          throw new Error('Remote engine proxy stopped during startup');
        }

        const boundUrl = `http://127.0.0.1:${String(boundPort)}`;
        localUrl = boundUrl;

        const probeResult = await probeRemote();
        if (stopped) {
          await closeHttpServer(httpServer);
          throw new Error('Remote engine proxy stopped during startup');
        }

        initialProbeResult = probeResult;

        if (!startOpts?.deferPublish) {
          await activatePublicationInternal();
        }
      } catch (err) {
        if (server === httpServer) {
          server = null;
        }
        await closeHttpServer(httpServer).catch(() => {});
        localToken = null;
        localUrl = null;
        initialProbeResult = null;
        lastPublishedModels = null;
        if (!stopped) {
          setStatus({
            status: 'error',
            pqGroup: null,
            error: errorMessage(err),
            modelsCount: 0,
            localUrl: null,
          });
        }
        throw err;
      }
    },

    async activatePublication(): Promise<void> {
      try {
        await activatePublicationInternal();
      } catch (err) {
        if (!stopped) {
          setStatus({
            status: 'error',
            pqGroup: null,
            error: errorMessage(err),
            modelsCount: 0,
            localUrl: null,
          });
        }
        throw err;
      }
    },

    async republishNow(): Promise<void> {
      await enqueuePublishOp(async () => {
        if (stopped || publicationPaused || !published || localUrl === null || localToken === null) {
          return;
        }
        const models = lastPublishedModels ?? initialProbeResult?.models;
        if (models === undefined) {
          return;
        }
        const nextUnpublish = await publishEndpoint({
          version: 1,
          pid: process.pid,
          url: localUrl,
          token: localToken,
          models,
        });
        if (stopped) {
          unpublishHandle = null;
          await nextUnpublish().catch(() => {});
          return;
        }
        unpublishHandle = nextUnpublish;
        lastPublishedModels = models;
        lastModelsSignature = JSON.stringify(models);
      });
    },

    async pausePublication(): Promise<void> {
      publicationPaused = true;
      if (healthTimer !== null) {
        clearTimeout(healthTimer);
        healthTimer = null;
      }
      if (activePollAbortController !== null) {
        activePollAbortController.abort();
        activePollAbortController = null;
      }
      if (inFlightPoll !== null) {
        await inFlightPoll.catch(() => {});
      }
      await publishChain;
    },

    resumePublication(): void {
      if (stopped || !publicationPaused) return;
      publicationPaused = false;
      if (published && healthIntervalMs > 0) {
        scheduleHealthPoll();
      }
    },

    updateTargetAddress(host: string, port: number): void {
      validateHostAndPort(host, port);
      if (opts.target.kind === 'portato') {
        currentPortatoHost = host;
        currentPortatoPort = port;
        return;
      }
      const nextUrl = new URL(currentMlxBaseUrl!.toString());
      const bare = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
      nextUrl.hostname = bare.includes(':') ? `[${bare}]` : bare;
      nextUrl.port = String(port);
      currentMlxBaseUrl = nextUrl;
    },

    getSnapshot(): RemoteEngineProxySnapshot {
      return {
        localUrl,
        localToken,
        status,
        pqGroup,
        modelsCount,
        error,
      };
    },

    stop(): Promise<void> {
      if (stopPromise !== null) return stopPromise;
      stopped = true;
      if (healthTimer !== null) {
        clearTimeout(healthTimer);
        healthTimer = null;
      }
      if (activePollAbortController !== null) {
        activePollAbortController.abort();
        activePollAbortController = null;
      }

      for (const handle of Array.from(activeUpstreams)) {
        try {
          handle.abort();
        } catch {
          // Ignore teardown errors on already-closed sockets.
        }
      }
      activeUpstreams.clear();

      stopPromise = (async () => {
        const srv = server;
        server = null;
        if (srv !== null) {
          await closeHttpServer(srv).catch(() => {});
        }

        if (inFlightPoll !== null) {
          await inFlightPoll.catch(() => {});
        }

        let unpublishError: unknown = null;
        await enqueuePublishOp(async () => {
          const unpublish = unpublishHandle;
          unpublishHandle = null;
          if (unpublish !== null) {
            try {
              await unpublish();
            } catch (err) {
              unpublishError = err;
            }
          }
        });

        localToken = null;
        setStatus({
          status: 'disconnected',
          pqGroup: null,
          error: null,
          modelsCount: 0,
          localUrl: null,
        });

        if (unpublishError !== null) {
          throw unpublishError;
        }
      })();

      return stopPromise;
    },
  };
}
