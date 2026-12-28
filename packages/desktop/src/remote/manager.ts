/**
 * Single MAIN-process coordinator for Portato Remote Access covering both
 * Host mode (e.g. Mac Studio sharing inference / remote control over PQ TLS)
 * and Client mode (e.g. MacBook Air discovering, pairing, and connecting in
 * Mode 2 Remote Engine or Mode 1 Remote Control).
 *
 * Strictly native-addon-free, Electron-import-free, and type-only with respect
 * to `@mlx-node/dashboard`.
 */

import { randomBytes, randomUUID } from 'node:crypto';
import { access } from 'node:fs/promises';
import { isIPv4, isIPv6 } from 'node:net';
import { join } from 'node:path';

import type {
  ActiveConnectionMode,
  AddManualServerRequest,
  ApiCall,
  ApiErrorCode,
  ApiResponse,
  CloudflareState,
  ConnectRemoteRequest,
  DeviceKind,
  DiscoveredPeer,
  HostSharingMode,
  IncomingPairRequest,
  OutgoingPairRequest,
  OutgoingPairStatus,
  PairHostRequest,
  PairRequestStatus,
  RemoteActionRequest,
  RemoteConnectionStatus,
  RemoteEngineOffReason,
  RemoteHostApiReason,
  RemoteHostApiRequest,
  RemoteScope,
  RemoteState,
  RemoteTokenLink,
  RequestPairRequest,
  RpcPort,
  RpcPortEvents,
  SavedRemoteHost,
  StartPairingRequest,
  UpdateHostConfigRequest,
} from '@mlx-node/dashboard';

import { cloudflareTokenTemplateUrl } from './cloudflare/oauth.js';
import { createCloudflareRelay, type CloudflareRelay, type CloudflareRelayOptions } from './cloudflare/setup.js';
import {
  createRemoteControlBridge,
  type RemoteControlBridge,
  type RemoteControlBridgeStatusUpdate,
} from './control-bridge.js';
import { deviceKindFromLabel, deviceKindLabel, deviceKindNoun, detectDeviceKind } from './device-kind.js';
import { PqTlsDialError, type RemoteRoute } from './dial.js';
import {
  createRemoteEngineProxy,
  RemoteEngineOffError,
  type DesktopEndpointPublisher,
  type RemoteEngineProxy,
  type RemoteEngineProxySnapshot,
  type RemoteEngineTarget,
} from './engine-proxy.js';
import {
  cancelRemotePairRequest,
  createRemoteGateway,
  MAX_PAIR_REQUEST_WAIT_S,
  pairWithRemoteHost,
  pingRemoteHost,
  pollRemotePairRequest,
  RemoteGatewayHttpError,
  requestManagedHost,
  requestRemotePairing,
  unpairFromRemoteHost,
  type DeviceLabels,
  type InferenceTarget,
  type PairCompletionResult,
  type RemoteGateway,
  type RemotePairRequestAccepted,
  type RemotePairRequestStatusResponse,
  type RemotePingResponse,
} from './gateway.js';
import {
  engineOffMessage,
  engineOffReason,
  type HostControlOutcome,
  hostControlTimeoutMs,
  type HostEngineOff,
  isMutation,
  isReason,
  manageRoute,
  manageRuntimeCall,
  manageTakesBody,
  parseManageRequest,
  projectManageReply,
} from './manage.js';
import {
  listLocalLanAddresses,
  MdnsAdvertiser,
  MdnsBrowser,
  type DiscoveredMdnsPeer,
  type LocalLanAddresses,
  type MdnsCapability,
  type MdnsSocket,
} from './mdns.js';
import {
  loadOrCreateHostIdentity,
  normalizeFingerprint,
  normalizeShortCode,
  PQ_TLS_GROUP,
  type HostIdentity,
} from './pq-tls.js';
import type { PushSender } from './push-types.js';
import { createPushSender } from './push.js';
import { allowInsecureRelay, parseCloudflareAddress, relayHostName, type RelayEndpoint } from './relay/address.js';
import type { RelaySocketConnector } from './relay/connect.js';
import {
  createRemoteDialer,
  DIRECT_PROBE_MS,
  RelayDialer,
  type DirectConnector,
  type RemoteDialer,
  type RemotePath,
} from './relay/dialer.js';
import {
  DEFAULT_REMOTE_PORT,
  defaultHostName,
  openRemoteStore,
  parsePairingCode,
  type ConsumePairingPinOptions,
  type PrivateFileWriter,
  type RemoteStore,
  type SecretBox,
} from './store.js';
import {
  readLinkedToken,
  readRemoteTokenLink,
  sameTokenLink,
  TOKEN_LINK_TEXT,
  TOKEN_LINK_WAIT_MS,
  tokenLinkFailure,
  type TokenLinkFailure,
  type TokenRead,
} from './token-link.js';
import type { WsOptions } from './ws.js';

const DEFAULT_PAIR_TIMEOUT_MS = 5_000;
const MAX_PAIR_BUDGET_MS = 25_000;
const MAX_PAIR_CANDIDATES = 8;
const MAX_HOST_NAME_LENGTH = 128;
const MAX_ENGINE_SERIES_BUCKETS = 2000;
/** The host answers a long-poll at the wait cap; this covers TLS setup on top. */
const PAIR_REQUEST_POLL_SLACK_MS = 10_000;
/** A Wi-Fi blip should not end a request the host user may still approve. */
const MAX_PAIR_REQUEST_POLL_FAILURES = 3;
const PAIR_REQUEST_POLL_RETRY_MS = 1_000;
/** A paired outgoing request stays this long so the dialog can show its done stage. */
const OUTGOING_PAIR_CLEAR_MS = 60_000;
/** One system notice covers every request that arrives within this long; the in-app popup lists them all. */
const PAIR_NOTICE_INTERVAL_MS = 10_000;
const MAX_OUTGOING_PAIR_ID_LENGTH = 256;
const MAX_CLOUDFLARE_ACCOUNT_ID_LENGTH = 256;
/** A connection that stays up asks its host again for its Name and relay once the last ask is this old. */
const HOST_REFRESH_MS = 60_000;
/** `REMOTE_HOST_API_MS` and `REMOTE_ENGINE_START_WAIT_MS` of the dashboard, which MAIN reads for types only. */
export const HOST_API_TIMEOUT_MS = 25_000;
export const ENGINE_START_WAIT_MS = 90_000;
const ENGINE_START_POLL_MS = 1_000;
/** The host answers a start before its supervisor takes it, so a `failed` this early is the state of before the start. */
const ENGINE_START_SETTLE_MS = 3_000;
const MAX_HOST_MESSAGE_CHARS = 500;

const STATUS_BY_CODE: Readonly<Record<ApiErrorCode, number>> = {
  E_BAD_REQUEST: 400,
  E_FORBIDDEN: 403,
  E_NOT_FOUND: 404,
  E_METHOD_NOT_ALLOWED: 405,
  E_CONFLICT: 409,
  E_PAYLOAD_TOO_LARGE: 413,
  E_UNSUPPORTED_MEDIA_TYPE: 415,
  E_UNPROCESSABLE: 422,
  E_INTERNAL: 500,
  E_UNAVAILABLE: 503,
  E_TIMEOUT: 504,
};

export interface ExternalRendererConnector {
  attachPort(port: RpcPort): () => void;
}

export interface RemoteEngineSnapshot extends RemoteEngineProxySnapshot {
  active: boolean;
  hostId: string | null;
  hostName: string | null;
  hostAddress: string | null;
}

export interface RemoteManagerOptions {
  remoteDir: string;
  secretBox: SecretBox;
  getInferenceTarget: () => InferenceTarget | null;
  /** This device's own engine while {@link getInferenceTarget} answers null, as paired devices are told. */
  getEngineState?: () => HostEngineOff;
  openHostControlPort: () => Promise<RpcPort | null>;
  attachRemoteControlRenderer: (connector: ExternalRendererConnector) => void;
  restoreLocalRenderer: () => void;
  onRemoteEngineModeChange?: (active: boolean) => Promise<void> | void;
  onHostSharingChange?: (running: boolean) => void;
  onStateChange?: (state: RemoteState) => void;
  /** Called for a new pending pair request from another device, at most once per 10 s. */
  onPairRequest?: (request: IncomingPairRequest) => void;
  /** Opens a URL in the system browser (Cloudflare sign-in). */
  openExternal?: (url: string) => Promise<void>;
  /** Brings Portato to the front after the Cloudflare sign-in answers. */
  focusApp?: () => void;
  /** Portato's public Cloudflare OAuth client; null or absent in a build without one. */
  cloudflareClientId?: string | null;
  /**
   * The 1Password helper (`OnePasswordHost.call`): a connect to an mlx serve server whose token is linked reads it here.
   * Absent, such a connect fails and nothing is sent. `cancel` aborts once the connect no longer waits for the token.
   */
  onePassword?: (request: unknown, cancel: AbortSignal) => Promise<unknown>;
  /** Reaches the push service; Electron's `net.fetch` in the app, so that a push takes the system's proxy. */
  pushFetch?: typeof fetch;

  // Optional host metadata & test seams
  mdnsSocketFactory?: () => Promise<MdnsSocket>;
  getLanAddresses?: () => LocalLanAddresses;
  publishEndpoint?: DesktopEndpointPublisher;
  writePrivateFile?: PrivateFileWriter;
  bindHost?: string;
  gatewayPortOverride?: number;
  deviceName?: string;
  /** What this device is; detected when absent. */
  deviceKind?: DeviceKind;
  healthIntervalMs?: number;
  probeTimeoutMs?: number;
  pairTimeoutMs?: number;
  maxPairBudgetMs?: number;
  pairingTtlMs?: number;
  pairRequestTtlMs?: number;
  mdnsGoodbyeDelayMs?: number;
  mdnsQueryIntervalMs?: number;
  mdnsSweepIntervalMs?: number;
  reconnectBaseMs?: number;
  reconnectMaxMs?: number;
  wsOptions?: WsOptions;
  cloudflare?: Pick<CloudflareRelayOptions, 'fetch' | 'apiBaseUrl' | 'now' | 'env' | 'loopbackPort'>;
  relayConnectSocket?: RelaySocketConnector;
  connectDirect?: DirectConnector;
}

export interface RemoteManager {
  /** The paired phones that get pushes. It works from the start and has no phone before {@link init}. */
  readonly push: PushSender;
  init(): Promise<RemoteState>;
  getState(): RemoteState;
  handleAction(request: RemoteActionRequest): Promise<ApiResponse>;
  handleLocalRemoteApiCall(call: ApiCall): Promise<ApiResponse>;
  getRemoteEngineSnapshot(): RemoteEngineSnapshot | null;
  attachRemoteControlPort(port: RpcPort): boolean;
  refreshNetwork(): void;
  /** Quit has begun, before {@link dispose}: the Cloudflare relay sends no new delete from now on. */
  beginQuit(): void;
  dispose(): Promise<void>;
}

// ---------------------------------------------------------------------------
// Response & Validation Helpers
// ---------------------------------------------------------------------------

function okResponse(body: unknown, status = 200): ApiResponse {
  return { ok: true, status, body };
}

function failResponse(
  code: ApiErrorCode,
  message: string,
  reason?: RemoteHostApiReason | RemoteEngineOffReason,
): ApiResponse {
  return { ok: false, code, status: STATUS_BY_CODE[code], message, ...(reason !== undefined ? { reason } : {}) };
}

function isApiErrorCode(value: unknown): value is ApiErrorCode {
  return typeof value === 'string' && Object.hasOwn(STATUS_BY_CODE, value);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readApiResponse(value: unknown): ApiResponse | null {
  if (!isRecord(value) || typeof value.status !== 'number') return null;
  const { status, code, message, reason } = value;
  if (value.ok === true) return { ok: true, status, body: value.body };
  if (value.ok !== false || !isApiErrorCode(code) || typeof message !== 'string') return null;
  return { ok: false, code, status, message, ...(typeof reason === 'string' ? { reason } : {}) };
}

function isValidHostMode(value: unknown): value is HostSharingMode {
  return value === 'off' || value === 'inference' || value === 'control';
}

function isValidScope(value: unknown): value is RemoteScope {
  return value === 'inference' || value === 'control';
}

function isValidActiveMode(value: unknown): value is ActiveConnectionMode {
  return value === 'local' || value === 'remote-engine' || value === 'remote-control';
}

function isValidPort(value: unknown, allowZero = false): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= (allowZero ? 0 : 1) && value <= 65535;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function isOutgoingPairOpen(status: OutgoingPairStatus): boolean {
  return status === 'requesting' || status === 'waiting' || status === 'approved';
}

function isOutgoingPairPolling(status: OutgoingPairStatus): boolean {
  return status === 'waiting' || status === 'approved';
}

/** Ends early, and never rejects, once `signal` aborts. */
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const done = (): void => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    timer.unref();
    signal?.addEventListener('abort', done);
    if (signal?.aborted === true) done();
  });
}

function formatHostAddress(host: string, port: number): string {
  const bare = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
  return bare.includes(':') ? `[${bare}]:${String(port)}` : `${bare}:${String(port)}`;
}

/** host:port, or the relay's host name for a Mac known only by its relay. */
function savedHostAddress(host: Pick<SavedRemoteHost, 'host' | 'port' | 'relay'>): string {
  if (host.host.length === 0 && host.relay !== undefined) return relayHostName(host.relay.url);
  return formatHostAddress(host.host, host.port);
}

/** The host's kind from its pair reply, else what was saved before; a host that sends none stays without one. */
function savedDeviceKind(
  reply: Pick<PairCompletionResult, 'deviceKind'>,
  existing: Pick<SavedRemoteHost, 'deviceKind'> | undefined,
): { deviceKind?: DeviceKind } {
  const kind = reply.deviceKind ?? existing?.deviceKind;
  return kind === undefined ? {} : { deviceKind: kind };
}

function noCloudflareState(): CloudflareState {
  return {
    status: 'not-set-up',
    setUp: false,
    progress: null,
    hostName: null,
    accountName: null,
    auth: null,
    oauthAvailable: false,
    limitResetsAt: null,
    error: null,
    tokenTemplateUrl: cloudflareTokenTemplateUrl(),
    accounts: [],
  };
}

function capabilitiesForMode(mode: HostSharingMode): MdnsCapability[] {
  if (mode === 'control') return ['inference', 'control'];
  if (mode === 'inference') return ['inference'];
  return [];
}

function dedupeStrings(values: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of values) {
    const trimmed = raw.trim();
    if (trimmed.length === 0 || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

async function fileExists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

function isSecurityOrProtocolPairingError(err: unknown): boolean {
  if (err instanceof RemoteGatewayHttpError) {
    return true;
  }
  const msg = errorMessage(err).toLowerCase();
  return (
    msg.includes('short code') ||
    msg.includes('verification code') ||
    msg.includes('host id') ||
    msg.includes('fingerprint') ||
    msg.includes('ml-dsa-65') ||
    msg.includes('pq group') ||
    msg.includes('x25519mlkem768') ||
    msg.includes('tlsv1.3') ||
    msg.includes('scope escalation') ||
    msg.includes('missing required fields') ||
    msg.includes('invalid json') ||
    msg.includes('unsupported /remote/info')
  );
}

function isOutgoingPairId(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= MAX_OUTGOING_PAIR_ID_LENGTH;
}

function isCloudflareAccountId(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= MAX_CLOUDFLARE_ACCOUNT_ID_LENGTH;
}

/** The host is not verified by the typed code yet, so its own error text is never shown or kept. */
function pairRequestFailureText(err: unknown, hostName: string): string {
  if (!(err instanceof RemoteGatewayHttpError)) return errorMessage(err);
  switch (err.statusCode) {
    case 403:
      return `${hostName} is not sharing right now.`;
    case 404:
      return `${hostName} no longer has this request.`;
    case 429:
      return `${hostName} cannot take a pair request right now. Try again in a minute.`;
    default:
      return `Pairing with ${hostName} failed (HTTP ${String(err.statusCode)}).`;
  }
}

function mapPairingError(err: unknown, msg = errorMessage(err)): ApiResponse {
  if (err instanceof RemoteGatewayHttpError) {
    if (err.statusCode === 400) return failResponse('E_BAD_REQUEST', msg);
    if (err.statusCode === 401 || err.statusCode === 403) return failResponse('E_FORBIDDEN', msg);
    if (err.statusCode === 429) return failResponse('E_CONFLICT', msg);
    return failResponse('E_UNAVAILABLE', msg);
  }
  if (isSecurityOrProtocolPairingError(err)) {
    return failResponse('E_FORBIDDEN', msg);
  }
  if (msg.toLowerCase().includes('timed out')) {
    return failResponse('E_TIMEOUT', msg);
  }
  return failResponse('E_UNAVAILABLE', msg);
}

function mapControlConnectError(err: unknown): ApiResponse {
  const msg = errorMessage(err);
  const lower = msg.toLowerCase();
  if (
    lower.includes('http 401') ||
    lower.includes('http 403') ||
    lower.includes('fingerprint') ||
    lower.includes('pq group') ||
    lower.includes('x25519mlkem768') ||
    lower.includes('tlsv1.3')
  ) {
    return failResponse('E_FORBIDDEN', msg);
  }
  if (lower.includes('timed out')) {
    return failResponse('E_TIMEOUT', msg);
  }
  return failResponse('E_UNAVAILABLE', msg);
}

// ---------------------------------------------------------------------------
// In-Memory Paired RpcPort Channel
// ---------------------------------------------------------------------------

type QueuedPortEvent = { kind: 'message'; data: unknown } | { kind: 'close' };

interface PairedPortEndpoint {
  queue: QueuedPortEvent[];
  listener: RpcPortEvents | null;
  flushing: boolean;
  closed: boolean;
  closeDelivered: boolean;
  peer: PairedPortEndpoint | null;
}

/**
 * Create a pair of connected in-memory {@link RpcPort} endpoints with
 * `MessagePort`-compatible async delivery, `structuredClone` isolation, and
 * ordered close delivery — without allocating ref'd `worker_threads` handles.
 */
export function createPairedRpcPorts(): [RpcPort, RpcPort] {
  const endpointA: PairedPortEndpoint = {
    queue: [],
    listener: null,
    flushing: false,
    closed: false,
    closeDelivered: false,
    peer: null,
  };
  const endpointB: PairedPortEndpoint = {
    queue: [],
    listener: null,
    flushing: false,
    closed: false,
    closeDelivered: false,
    peer: null,
  };
  endpointA.peer = endpointB;
  endpointB.peer = endpointA;

  const scheduleFlush = (ep: PairedPortEndpoint): void => {
    if (ep.flushing || ep.listener === null || ep.queue.length === 0) return;
    ep.flushing = true;
    queueMicrotask(() => {
      ep.flushing = false;
      while (ep.queue.length > 0 && ep.listener !== null) {
        const next = ep.queue.shift()!;
        const target = ep.listener;
        if (next.kind === 'message') {
          if (ep.closed) continue;
          try {
            target.onMessage(next.data);
          } catch {
            // Listener faults must not stall port delivery.
          }
        } else {
          if (ep.closeDelivered) continue;
          ep.closeDelivered = true;
          ep.closed = true;
          ep.queue.length = 0;
          try {
            target.onClose();
          } catch {
            // Listener faults must not break close teardown.
          }
        }
      }
    });
  };

  const makePort = (self: PairedPortEndpoint): RpcPort => ({
    postMessage(message: unknown): void {
      const cloned = structuredClone(message);
      const peer = self.peer;
      if (self.closed || peer === null || peer.closed) return;
      peer.queue.push({ kind: 'message', data: cloned });
      scheduleFlush(peer);
    },

    listen(events: RpcPortEvents): () => void {
      self.listener = events;
      if (self.closed && !self.closeDelivered && !self.queue.some((item) => item.kind === 'close')) {
        self.queue.push({ kind: 'close' });
      }
      scheduleFlush(self);
      return () => {
        if (self.listener === events) {
          self.listener = null;
        }
      };
    },

    close(): void {
      if (self.closed) return;
      self.closed = true;
      self.queue.length = 0;
      const peer = self.peer;
      if (peer !== null && !peer.closeDelivered) {
        peer.queue.push({ kind: 'close' });
        scheduleFlush(peer);
      }
    },
  });

  return [makePort(endpointA), makePort(endpointB)];
}

// ---------------------------------------------------------------------------
// Pure `/api/remote/*` ApiCall -> RemoteActionRequest Dispatcher
// ---------------------------------------------------------------------------

function decodePathParam(segment: string): { ok: true; value: string } | { ok: false; response: ApiResponse } {
  let decoded: string;
  try {
    decoded = decodeURIComponent(segment);
  } catch {
    return {
      ok: false,
      response: failResponse('E_BAD_REQUEST', `Malformed percent-escape in path segment "${segment}".`),
    };
  }
  if (decoded.includes('\0')) {
    return { ok: false, response: failResponse('E_BAD_REQUEST', 'Path identifier contains invalid characters.') };
  }
  const trimmed = decoded.trim();
  if (trimmed.length === 0) {
    return { ok: false, response: failResponse('E_BAD_REQUEST', 'Path identifier cannot be empty.') };
  }
  return { ok: true, value: trimmed };
}

function parseUpdateHostPayload(
  body: unknown,
): { ok: true; payload: UpdateHostConfigRequest } | { ok: false; message: string } {
  if (!isRecord(body)) {
    return { ok: false, message: 'Request body must be a JSON object.' };
  }
  const payload: UpdateHostConfigRequest = {};
  if (body.mode !== undefined) {
    if (!isValidHostMode(body.mode)) {
      return { ok: false, message: 'Field "mode" must be "off", "inference", or "control".' };
    }
    payload.mode = body.mode;
  }
  if (body.port !== undefined) {
    if (!isValidPort(body.port, true)) {
      return { ok: false, message: 'Field "port" must be an integer between 0 and 65535.' };
    }
    payload.port = body.port;
  }
  if (body.hostName !== undefined) {
    if (typeof body.hostName !== 'string' || body.hostName.trim().length === 0) {
      return { ok: false, message: 'Field "hostName" must be a non-empty string.' };
    }
    payload.hostName = body.hostName;
  }
  if (body.advertiseMdns !== undefined) {
    if (typeof body.advertiseMdns !== 'boolean') {
      return { ok: false, message: 'Field "advertiseMdns" must be a boolean.' };
    }
    payload.advertiseMdns = body.advertiseMdns;
  }
  return { ok: true, payload };
}

function parseStartPairingPayload(
  body: unknown,
): { ok: true; payload: StartPairingRequest } | { ok: false; message: string } {
  if (!isRecord(body)) {
    return { ok: false, message: 'Request body must be a JSON object.' };
  }
  if (!isValidScope(body.scope)) {
    return { ok: false, message: 'Field "scope" must be "inference" or "control".' };
  }
  return { ok: true, payload: { scope: body.scope } };
}

function parsePairHostPayload(body: unknown): { ok: true; payload: PairHostRequest } | { ok: false; message: string } {
  if (!isRecord(body)) {
    return { ok: false, message: 'Request body must be a JSON object.' };
  }
  const payload: PairHostRequest = {};
  if (body.host !== undefined) {
    if (typeof body.host !== 'string') return { ok: false, message: 'Field "host" must be a string.' };
    payload.host = body.host;
  }
  if (body.port !== undefined) {
    if (!isValidPort(body.port, false)) return { ok: false, message: 'Field "port" must be a valid TCP port.' };
    payload.port = body.port;
  }
  if (body.pin !== undefined) {
    if (typeof body.pin !== 'string') return { ok: false, message: 'Field "pin" must be a string.' };
    payload.pin = body.pin;
  }
  if (body.pairingCode !== undefined) {
    if (typeof body.pairingCode !== 'string') return { ok: false, message: 'Field "pairingCode" must be a string.' };
    payload.pairingCode = body.pairingCode;
  }
  if (body.scope !== undefined) {
    if (!isValidScope(body.scope)) return { ok: false, message: 'Field "scope" must be "inference" or "control".' };
    payload.scope = body.scope;
  }
  if (body.expectedShortCode !== undefined) {
    if (typeof body.expectedShortCode !== 'string') {
      return { ok: false, message: 'Field "expectedShortCode" must be a string.' };
    }
    payload.expectedShortCode = body.expectedShortCode;
  }
  return { ok: true, payload };
}

function parseApprovePairRequestPayload(
  body: unknown,
): { ok: true; scope: RemoteScope } | { ok: false; message: string } {
  if (!isRecord(body)) {
    return { ok: false, message: 'Request body must be a JSON object.' };
  }
  if (!isValidScope(body.scope)) {
    return { ok: false, message: 'Field "scope" must be "inference" or "control".' };
  }
  return { ok: true, scope: body.scope };
}

function parseRequestPairPayload(
  body: unknown,
): { ok: true; payload: RequestPairRequest } | { ok: false; message: string } {
  if (!isRecord(body)) {
    return { ok: false, message: 'Request body must be a JSON object.' };
  }
  if (!isOutgoingPairId(body.id)) return { ok: false, message: 'Field "id" must be a non-empty string.' };
  const payload: RequestPairRequest = { id: body.id };
  if (body.hostId !== undefined) {
    if (typeof body.hostId !== 'string') return { ok: false, message: 'Field "hostId" must be a string.' };
    payload.hostId = body.hostId;
  }
  if (body.host !== undefined) {
    if (typeof body.host !== 'string') return { ok: false, message: 'Field "host" must be a string.' };
    payload.host = body.host;
  }
  if (body.port !== undefined) {
    if (!isValidPort(body.port, false)) return { ok: false, message: 'Field "port" must be a valid TCP port.' };
    payload.port = body.port;
  }
  if (payload.hostId === undefined && payload.host === undefined) {
    return { ok: false, message: 'Either "hostId" or "host" is required.' };
  }
  return { ok: true, payload };
}

function parseAddManualPayload(
  body: unknown,
): { ok: true; payload: AddManualServerRequest } | { ok: false; message: string } {
  if (!isRecord(body)) {
    return { ok: false, message: 'Request body must be a JSON object.' };
  }
  if (typeof body.name !== 'string' || body.name.trim().length === 0) {
    return { ok: false, message: 'Field "name" must be a non-empty string.' };
  }
  if (typeof body.url !== 'string' || body.url.trim().length === 0) {
    return { ok: false, message: 'Field "url" must be a non-empty string.' };
  }
  if (body.token !== undefined && typeof body.token !== 'string') {
    return { ok: false, message: 'Field "token" must be a string.' };
  }
  const payload: AddManualServerRequest = {
    name: body.name,
    url: body.url,
    ...(body.token !== undefined ? { token: body.token } : {}),
  };
  return { ok: true, payload };
}

function parseConnectPayload(
  body: unknown,
): { ok: true; payload: ConnectRemoteRequest } | { ok: false; message: string } {
  if (!isRecord(body)) {
    return { ok: false, message: 'Request body must be a JSON object.' };
  }
  if (!isValidActiveMode(body.mode)) {
    return { ok: false, message: 'Field "mode" must be "local", "remote-engine", or "remote-control".' };
  }
  if (body.hostId !== undefined && typeof body.hostId !== 'string') {
    return { ok: false, message: 'Field "hostId" must be a string.' };
  }
  if (body.startEngine !== undefined && body.startEngine !== true) {
    return { ok: false, message: 'Field "startEngine" must be true or absent.' };
  }
  const payload: ConnectRemoteRequest = {
    mode: body.mode,
    ...(body.hostId !== undefined ? { hostId: body.hostId } : {}),
    ...(body.startEngine !== undefined ? { startEngine: body.startEngine } : {}),
  };
  return { ok: true, payload };
}

/**
 * Translate a local `/api/remote/*` {@link ApiCall} into a typed
 * {@link RemoteActionRequest} and invoke `handleAction`.
 *
 * Covers the exact local remote routes:
 * - `GET    /api/remote/state`
 * - `PUT    /api/remote/host`
 * - `POST   /api/remote/host/pair/start`
 * - `POST   /api/remote/host/pair/cancel`
 * - `POST   /api/remote/host/pair/requests/:id/approve`
 * - `POST   /api/remote/host/pair/requests/:id/deny`
 * - `DELETE /api/remote/host/devices/:id`
 * - `POST   /api/remote/discover`
 * - `POST   /api/remote/pair`
 * - `POST   /api/remote/pair/request`
 * - `POST   /api/remote/pair/request/cancel`
 * - `POST   /api/remote/pair/request/clear`
 * - `POST   /api/remote/hosts/manual`
 * - `DELETE /api/remote/hosts/:id`
 * - `GET    /api/remote/hosts/:id/{host,models,catalog,catalog/updates,downloads}`
 * - `POST   /api/remote/hosts/:id/{downloads,engine/start,engine/stop}`
 * - `DELETE /api/remote/hosts/:id/downloads/:jobId`
 * - `POST   /api/remote/connect`
 * - `POST   /api/remote/host/cloudflare/{set-up,token,sign-in,retry,pick-account,cancel}`
 * - `DELETE /api/remote/host/cloudflare`
 * - `GET    /api/remote/host/cloudflare/address`
 */
export async function dispatchLocalRemoteCall(
  call: ApiCall,
  handleAction: (request: RemoteActionRequest) => Promise<ApiResponse>,
): Promise<ApiResponse> {
  let url: URL;
  try {
    url = new URL(call.path, 'http://localhost');
  } catch {
    return failResponse('E_BAD_REQUEST', 'Malformed request path.');
  }
  if (url.origin !== 'http://localhost') {
    return failResponse('E_BAD_REQUEST', 'Malformed request path.');
  }
  const pathname = url.pathname;

  const method = call.method.toUpperCase();
  const segs = pathname.split('/').filter((s) => s.length > 0);
  if (segs.length < 3 || segs[0] !== 'api' || segs[1] !== 'remote') {
    return failResponse('E_NOT_FOUND', `No route matches ${method} ${pathname}`);
  }

  // GET /api/remote/state
  if (segs.length === 3 && segs[2] === 'state') {
    if (method !== 'GET') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    return await handleAction({ action: 'get-state' });
  }

  // PUT /api/remote/host
  if (segs.length === 3 && segs[2] === 'host') {
    if (method !== 'PUT') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    const parsed = parseUpdateHostPayload(call.body);
    if (!parsed.ok) return failResponse('E_BAD_REQUEST', parsed.message);
    return await handleAction({ action: 'update-host', payload: parsed.payload });
  }

  // POST /api/remote/host/pair/start
  if (segs.length === 5 && segs[2] === 'host' && segs[3] === 'pair' && segs[4] === 'start') {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    const parsed = parseStartPairingPayload(call.body);
    if (!parsed.ok) return failResponse('E_BAD_REQUEST', parsed.message);
    return await handleAction({ action: 'start-pairing', payload: parsed.payload });
  }

  // POST /api/remote/host/pair/cancel
  if (segs.length === 5 && segs[2] === 'host' && segs[3] === 'pair' && segs[4] === 'cancel') {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    return await handleAction({ action: 'cancel-pairing' });
  }

  // POST /api/remote/host/pair/requests/:id/approve and /deny
  if (
    segs.length === 7 &&
    segs[2] === 'host' &&
    segs[3] === 'pair' &&
    segs[4] === 'requests' &&
    (segs[6] === 'approve' || segs[6] === 'deny')
  ) {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    const decoded = decodePathParam(segs[5]!);
    if (!decoded.ok) return decoded.response;
    if (segs[6] === 'deny') {
      return await handleAction({ action: 'deny-pair-request', id: decoded.value });
    }
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    const parsed = parseApprovePairRequestPayload(call.body);
    if (!parsed.ok) return failResponse('E_BAD_REQUEST', parsed.message);
    return await handleAction({ action: 'approve-pair-request', id: decoded.value, scope: parsed.scope });
  }

  // DELETE /api/remote/host/devices/:id
  if (segs.length === 5 && segs[2] === 'host' && segs[3] === 'devices') {
    if (method !== 'DELETE')
      return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    const decoded = decodePathParam(segs[4]!);
    if (!decoded.ok) return decoded.response;
    return await handleAction({ action: 'revoke-device', deviceId: decoded.value });
  }

  // POST /api/remote/discover
  if (segs.length === 3 && segs[2] === 'discover') {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    return await handleAction({ action: 'discover' });
  }

  // POST /api/remote/pair
  if (segs.length === 3 && segs[2] === 'pair') {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    const parsed = parsePairHostPayload(call.body);
    if (!parsed.ok) return failResponse('E_BAD_REQUEST', parsed.message);
    return await handleAction({ action: 'pair-host', payload: parsed.payload });
  }

  // POST /api/remote/pair/request
  if (segs.length === 4 && segs[2] === 'pair' && segs[3] === 'request') {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    const parsed = parseRequestPairPayload(call.body);
    if (!parsed.ok) return failResponse('E_BAD_REQUEST', parsed.message);
    return await handleAction({ action: 'request-pair', payload: parsed.payload });
  }

  // POST /api/remote/pair/request/cancel and /clear
  if (
    segs.length === 5 &&
    segs[2] === 'pair' &&
    segs[3] === 'request' &&
    (segs[4] === 'cancel' || segs[4] === 'clear')
  ) {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    const id = isRecord(call.body) ? call.body.id : undefined;
    if (!isOutgoingPairId(id)) return failResponse('E_BAD_REQUEST', 'Field "id" must be a non-empty string.');
    return await handleAction({ action: segs[4] === 'cancel' ? 'cancel-pair-request' : 'clear-pair-request', id });
  }

  // POST /api/remote/hosts/manual
  if (segs.length === 4 && segs[2] === 'hosts' && segs[3] === 'manual') {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    const parsed = parseAddManualPayload(call.body);
    if (!parsed.ok) return failResponse('E_BAD_REQUEST', parsed.message);
    return await handleAction({ action: 'add-manual-host', payload: parsed.payload });
  }

  // DELETE /api/remote/hosts/:id
  if (segs.length === 4 && segs[2] === 'hosts') {
    if (method !== 'DELETE')
      return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    const decoded = decodePathParam(segs[3]!);
    if (!decoded.ok) return decoded.response;
    return await handleAction({ action: 'forget-host', hostId: decoded.value });
  }

  // /api/remote/hosts/:id/... is the list of `manage.ts`, matched on the path as it came.
  if (segs.length >= 5 && segs[2] === 'hosts') {
    const prefix = `/api/remote/hosts/${segs[3]!}/`;
    const path = call.path.startsWith(prefix) ? call.path.slice(prefix.length) : '';
    const route = manageRoute(method, path);
    if (route === 'not-found') return failResponse('E_NOT_FOUND', `No route matches ${method} ${pathname}`);
    if (route === 'method-not-allowed') {
      return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    }
    const decoded = decodePathParam(segs[3]!);
    if (!decoded.ok) return decoded.response;
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    // The page's client sends `{}` or null for no body, which the local route takes too.
    const bare = isRecord(call.body) ? Object.keys(call.body).length === 0 : (call.body ?? null) === null;
    const parsed = parseManageRequest(method, path, bare ? undefined : call.body);
    if (parsed === null) {
      return failResponse(
        'E_BAD_REQUEST',
        manageTakesBody(method, path)
          ? 'The request body must be exactly { "slug": string }.'
          : 'This call takes no request body.',
      );
    }
    return await handleAction({ action: 'host-api', hostId: decoded.value, ...parsed });
  }

  // POST /api/remote/connect
  if (segs.length === 3 && segs[2] === 'connect') {
    if (method !== 'POST') return failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
    const parsed = parseConnectPayload(call.body);
    if (!parsed.ok) return failResponse('E_BAD_REQUEST', parsed.message);
    return await handleAction({ action: 'connect', payload: parsed.payload });
  }

  // /api/remote/host/cloudflare[/...]
  if (segs.length >= 4 && segs.length <= 5 && segs[2] === 'host' && segs[3] === 'cloudflare') {
    const notAllowed = (): ApiResponse =>
      failResponse('E_METHOD_NOT_ALLOWED', `Method ${method} not allowed for ${pathname}`);
    if (segs.length === 4) {
      return method === 'DELETE' ? await handleAction({ action: 'cloudflare-turn-off' }) : notAllowed();
    }
    const step = segs[4];
    if (step === 'address') {
      return method === 'GET' ? await handleAction({ action: 'cloudflare-address' }) : notAllowed();
    }
    if (step === 'token') {
      if (method !== 'POST') return notAllowed();
      if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
      const token = isRecord(call.body) ? call.body.token : undefined;
      if (typeof token !== 'string' || token.trim().length === 0) {
        return failResponse('E_BAD_REQUEST', 'Field "token" must be a non-empty string.');
      }
      return await handleAction({ action: 'cloudflare-set-up-token', token });
    }
    if (step === 'pick-account') {
      if (method !== 'POST') return notAllowed();
      if (call.bodyError !== undefined) return failResponse('E_BAD_REQUEST', call.bodyError);
      const accountId = isRecord(call.body) ? call.body.accountId : undefined;
      if (!isCloudflareAccountId(accountId)) {
        return failResponse('E_BAD_REQUEST', 'Field "accountId" must be a non-empty string.');
      }
      return await handleAction({ action: 'cloudflare-pick-account', accountId });
    }
    const simple =
      step === 'set-up'
        ? 'cloudflare-set-up'
        : step === 'sign-in'
          ? 'cloudflare-sign-in'
          : step === 'retry'
            ? 'cloudflare-retry'
            : step === 'cancel'
              ? 'cloudflare-cancel'
              : null;
    if (simple !== null) return method === 'POST' ? await handleAction({ action: simple }) : notAllowed();
  }

  return failResponse('E_NOT_FOUND', `No route matches ${method} ${pathname}`);
}

// ---------------------------------------------------------------------------
// RemoteManager Implementation
// ---------------------------------------------------------------------------

interface OutgoingPairEntry {
  view: OutgoingPairRequest;
  port: number;
  /** Set when the request goes through the host's relay (a Cloudflare address). */
  relay: RelayEndpoint | null;
  /** The address the host accepted the request on; null until then. */
  host: string | null;
  /** Pinned from the verified `/remote/info` of that address. */
  certFingerprint256: string | null;
  /** Never leaves this closure except in request bodies and the request header. */
  secret: string;
  posted: boolean;
  poll: AbortController | null;
  clearTimer: ReturnType<typeof setTimeout> | null;
}

/** The paths of one Remote Control bridge's dials (null for a host with no relay). */
interface ControlPaths {
  /** Of its last dial that got through. */
  dialed: RemotePath | null;
  /** Of the dial its last connect went through. */
  connected: RemotePath | null;
}

export function createRemoteManager(opts: RemoteManagerOptions): RemoteManager {
  const bindHost = opts.bindHost ?? '::';
  const localDeviceName = (opts.deviceName?.trim() || defaultHostName()).slice(0, MAX_HOST_NAME_LENGTH);
  const deviceKind = opts.deviceKind ?? detectDeviceKind();
  const pairTimeoutMs = opts.pairTimeoutMs ?? DEFAULT_PAIR_TIMEOUT_MS;

  const getLanAddressesFn: () => LocalLanAddresses =
    opts.getLanAddresses ??
    (bindHost === '127.0.0.1'
      ? () => ({ ipv4: ['127.0.0.1'], ipv6: [] })
      : bindHost === '::1'
        ? () => ({ ipv4: [], ipv6: ['::1'] })
        : () => listLocalLanAddresses());

  let identity: HostIdentity | null = null;
  let store: RemoteStore | null = null;
  let gateway: RemoteGateway | null = null;
  let mdnsAdvertiser: MdnsAdvertiser | null = null;
  let mdnsBrowser: MdnsBrowser | null = null;
  let engineProxy: RemoteEngineProxy | null = null;
  let controlBridge: RemoteControlBridge | null = null;
  /** Of `controlBridge`: while it is connected, its host's row shows the path it connected through, not a later ping's. */
  let controlPaths: ControlPaths | null = null;
  let cloudflare: CloudflareRelay | null = null;

  const relayDialer = new RelayDialer({
    allowInsecure: () => allowInsecureRelay(opts.cloudflare?.env),
    ...(opts.relayConnectSocket !== undefined ? { connectSocket: opts.relayConnectSocket } : {}),
    ...(opts.wsOptions !== undefined ? { wsOptions: opts.wsOptions } : {}),
  });
  const remoteDialer: RemoteDialer = createRemoteDialer({
    isNearby: (hostId) => discoveredPeers.some((peer) => peer.hostId === hostId),
    relay: relayDialer,
    ...(opts.connectDirect !== undefined ? { connectDirect: opts.connectDirect } : {}),
    onPathChange: () => emitState(),
  });

  /**
   * How every dial to a saved host goes: direct, or through its relay when it has one. A dial of the connection that is
   * up (`isLive`) may ask the host again once it gets through; a new connection's dials before it commits must not.
   * `onDialed` hears the path of each of its dials that gets through.
   */
  const routeFor = (
    hostId: string,
    isLive?: () => boolean,
    onDialed?: (path: RemotePath | null) => void,
  ): RemoteRoute => ({
    dialer:
      isLive === undefined
        ? remoteDialer
        : {
            ...remoteDialer,
            connect: async (route, timeoutMs, secure, signal) => {
              const secured = await remoteDialer.connect(
                route,
                timeoutMs,
                onDialed === undefined
                  ? secure
                  : async (stream, path, ms) => {
                      const out = await secure(stream, path, ms);
                      onDialed(route.relay === null ? null : path);
                      return out;
                    },
                signal,
              );
              if (isLive()) refreshConnectedHost(hostId);
              return secured;
            },
          },
    hostId,
    relay: store?.getHostRelay(hostId) ?? null,
  });

  /** A dial to a Mac that is not saved yet (pairing). */
  const routeVia = (relay: RelayEndpoint | null): RemoteRoute => ({ dialer: remoteDialer, hostId: null, relay });

  /** A pairing dial to the address alone; its TCP and TLS get the direct probe's time, so dead addresses leave the relay time. */
  const probeVia: RemoteRoute = {
    dialer: {
      ...remoteDialer,
      connect: (route, timeoutMs, secure, signal) =>
        remoteDialer.connect(
          route,
          timeoutMs > 0 ? Math.min(timeoutMs, DIRECT_PROBE_MS) : DIRECT_PROBE_MS,
          secure,
          signal,
        ),
    },
    hostId: null,
    relay: null,
  };

  let initialized = false;
  let initPromise: Promise<RemoteState> | null = null;
  let disposed = false;
  let disposePromise: Promise<void> | null = null;

  let hostRunning = false;
  let hostSharingReported = false;
  let hostError: string | null = null;
  let liveModeCeiling: HostSharingMode | null = null;
  let pairingTimer: ReturnType<typeof setTimeout> | null = null;
  let pairRequestTimer: ReturnType<typeof setTimeout> | null = null;
  let unsubscribePairRequests: (() => void) | null = null;
  const announcedPairRequestIds = new Set<string>();
  let lastPairNoticeAt = Number.NEGATIVE_INFINITY;
  let outgoingPair: OutgoingPairEntry | null = null;

  let discovering = false;
  let discoveredPeers: DiscoveredMdnsPeer[] = [];
  const hostNamePings = new Set<string>();
  /** Hosts asked again while their ping was in flight: that ping may have started before the link came back. */
  const hostNamePingsAgain = new Set<string>();
  const hostAskedAt = new Map<string, number>();
  let controlRefreshTimer: ReturnType<typeof setTimeout> | null = null;
  /** Moves when a pairing writes a saved host or it is forgotten: a reply to a ping sent before must not change it. */
  const hostPairings = new Map<string, number>();
  const pairingOf = (hostId: string): number => hostPairings.get(hostId) ?? 0;
  const nextPairing = (hostId: string): number => {
    const next = pairingOf(hostId) + 1;
    hostPairings.set(hostId, next);
    return next;
  };
  /**
   * The pairing a ping last set a host's relay under, with its write (false once it failed): that reply is newer than
   * the pairing's own relay.
   */
  const hostRelayPings = new Map<string, { pairing: number; written: Promise<boolean> }>();
  /**
   * Moves only when a host is forgotten: a pairing's or a ping's relay write stops there, not at a newer pairing, which
   * may say nothing about a relay and so must keep the one this pairing or ping brought. A newer pairing's own relay
   * is queued after it.
   */
  const hostForgets = new Map<string, number>();
  const forgetsOf = (hostId: string): number => hostForgets.get(hostId) ?? 0;
  /** Pairings of one host save one at a time, so the pairing counted later is also the one saved later. */
  const hostSaves = new Map<string, Promise<void>>();

  let activeMode: ActiveConnectionMode = 'local';
  let activeStatus: RemoteConnectionStatus = 'disconnected';
  let activeHostId: string | null = null;
  let activeHostName: string | null = null;
  let activeHostAddress: string | null = null;
  let activePqGroup: string | null = null;
  let activeError: string | null = null;
  let activeLocalProxyUrl: string | null = null;
  let activeEngineOff: RemoteEngineOffReason | null = null;

  let connectGeneration = 0;
  /** Bumped by each `connect` request as it arrives, before it queues: a later one supersedes a token read. */
  let connectRequests = 0;
  /** The token read the latest connect waits on, outside the connect queue. */
  let tokenRead: { payload: ConnectRemoteRequest; link: RemoteTokenLink; stop: AbortController } | null = null;
  /** Ends the wait of the latest connect for its host's engine, outside the connect queue too. */
  let engineStart: { hostId: string; stop: AbortController } | null = null;
  let hostOpChain: Promise<void> = Promise.resolve();
  let connectOpChain: Promise<void> = Promise.resolve();
  let discoveryOpChain: Promise<void> = Promise.resolve();

  interface PendingHostTelemetryCall {
    resolve: (outcome: HostControlOutcome) => void;
    timer: ReturnType<typeof setTimeout>;
  }

  let hostTelemetryPort: RpcPort | null = null;
  let hostTelemetryDetach: (() => void) | null = null;
  let hostTelemetryPortPromise: Promise<RpcPort | null> | null = null;
  let hostTelemetryNextId = 1;
  let hostTelemetryGeneration = 0;
  const hostTelemetryPending = new Map<number, PendingHostTelemetryCall>();

  const drainPendingHostTelemetry = (): void => {
    for (const [callId, entry] of Array.from(hostTelemetryPending.entries())) {
      hostTelemetryPending.delete(callId);
      clearTimeout(entry.timer);
      entry.resolve({ kind: 'no-answer' });
    }
  };

  const closeHostTelemetryPort = (): void => {
    hostTelemetryGeneration += 1;
    hostTelemetryPortPromise = null;
    const detach = hostTelemetryDetach;
    hostTelemetryDetach = null;
    const port = hostTelemetryPort;
    hostTelemetryPort = null;
    drainPendingHostTelemetry();
    try {
      detach?.();
    } catch {
      // Ignore listener teardown errors.
    }
    if (port !== null) {
      try {
        port.close();
      } catch {
        // Already closed.
      }
    }
  };

  const ensureHostTelemetryPort = (): Promise<RpcPort | null> => {
    if (disposed || getEffectiveHostMode() === 'off') {
      return Promise.resolve(null);
    }
    if (hostTelemetryPort !== null) {
      return Promise.resolve(hostTelemetryPort);
    }
    if (hostTelemetryPortPromise !== null) {
      return hostTelemetryPortPromise;
    }

    const gen = hostTelemetryGeneration;
    let openPromise: Promise<RpcPort | null> | null = null;
    openPromise = (async (): Promise<RpcPort | null> => {
      try {
        let opened: RpcPort | null;
        try {
          opened = await opts.openHostControlPort();
        } catch {
          return null;
        }
        if (opened === null) return null;
        if (disposed || gen !== hostTelemetryGeneration || getEffectiveHostMode() === 'off') {
          try {
            opened.close();
          } catch {
            // Already closed.
          }
          return null;
        }

        hostTelemetryPort = opened;
        try {
          hostTelemetryDetach = opened.listen({
            onMessage(data: unknown): void {
              if (!isRecord(data) || data.kind !== 'response' || typeof data.id !== 'number') return;
              const entry = hostTelemetryPending.get(data.id);
              if (entry === undefined) return;
              hostTelemetryPending.delete(data.id);
              clearTimeout(entry.timer);
              const response = readApiResponse(data.response);
              entry.resolve(response === null ? { kind: 'no-answer' } : { kind: 'answered', response });
            },
            onClose(): void {
              if (hostTelemetryPort === opened) {
                hostTelemetryPort = null;
                const detach = hostTelemetryDetach;
                hostTelemetryDetach = null;
                try {
                  detach?.();
                } catch {
                  // Ignore listener teardown errors.
                }
                drainPendingHostTelemetry();
              }
            },
          });
        } catch {
          if (hostTelemetryPort === opened) {
            hostTelemetryPort = null;
          }
          try {
            opened.close();
          } catch {
            // Already closed.
          }
          return null;
        }

        return hostTelemetryPort === opened ? opened : null;
      } finally {
        if (hostTelemetryPortPromise === openPromise) {
          hostTelemetryPortPromise = null;
        }
      }
    })();

    hostTelemetryPortPromise = openPromise;
    return openPromise;
  };

  /** One call to this device's own runtime for a paired device, over the port the telemetry reads share. */
  const requestHostControlApi = async (
    call: ApiCall,
    stillAllowed: () => boolean = () => true,
  ): Promise<HostControlOutcome> => {
    const timeoutMs = hostControlTimeoutMs(call);
    if (timeoutMs === null) return { kind: 'not-sent' };
    const port = await ensureHostTelemetryPort();
    if (port === null || disposed || hostTelemetryPort !== port || !stillAllowed()) {
      return { kind: 'not-sent' };
    }

    const id = hostTelemetryNextId++;
    return await new Promise<HostControlOutcome>((resolve) => {
      const timer = setTimeout(() => {
        const entry = hostTelemetryPending.get(id);
        if (entry === undefined) return;
        hostTelemetryPending.delete(id);
        try {
          if (hostTelemetryPort === port) {
            port.postMessage({ kind: 'cancel', id });
          }
        } catch {
          // Best-effort cancellation on timeout.
        }
        entry.resolve({ kind: 'no-answer' });
      }, timeoutMs);
      timer.unref();

      hostTelemetryPending.set(id, { resolve, timer });
      try {
        port.postMessage({ kind: 'call', id, call });
      } catch {
        const entry = hostTelemetryPending.get(id);
        if (entry !== undefined) {
          hostTelemetryPending.delete(id);
          clearTimeout(entry.timer);
        }
        closeHostTelemetryPort();
        resolve({ kind: 'not-sent' });
      }
    });
  };

  const readHostTelemetry = async (path: string): Promise<unknown> => {
    const outcome = await requestHostControlApi({ method: 'GET', path });
    return outcome.kind === 'answered' && outcome.response.ok ? outcome.response.body : null;
  };

  /** Whether this Mac's runtime draws views. Ping replies read it as it is and ask again while it is unknown. */
  let hostUi: boolean | undefined;
  let hostUiRead: Promise<void> | null = null;
  const readHostUi = (): boolean | undefined => {
    if (hostUi === undefined && hostUiRead === null) {
      hostUiRead = readHostTelemetry('/api/chat/ui')
        .then(
          (body) => {
            const available =
              typeof body === 'object' && body !== null ? (body as { available?: unknown }).available : null;
            if (typeof available === 'boolean') hostUi = available;
          },
          () => {},
        )
        .finally(() => {
          hostUiRead = null;
        });
    }
    return hostUi;
  };

  const HOST_MODE_RANK: Readonly<Record<HostSharingMode, number>> = {
    off: 0,
    inference: 1,
    control: 2,
  };

  const getEffectiveHostMode = (): HostSharingMode => {
    const persisted = store?.getHostConfig().mode ?? 'off';
    if (liveModeCeiling === null) return persisted;
    return HOST_MODE_RANK[liveModeCeiling] < HOST_MODE_RANK[persisted] ? liveModeCeiling : persisted;
  };

  const getDeviceLabels = (): DeviceLabels => ({
    name: store?.getHostConfig().hostName ?? localDeviceName,
    hostId: identity?.hostId ?? null,
  });

  const enqueueHostOp = <T>(fn: () => Promise<T>): Promise<T> => {
    const next = hostOpChain.then(fn, fn);
    hostOpChain = next.then(
      () => {},
      () => {},
    );
    return next;
  };

  const enqueueConnectOp = <T>(fn: () => Promise<T>): Promise<T> => {
    const next = connectOpChain.then(fn, fn);
    connectOpChain = next.then(
      () => {},
      () => {},
    );
    return next;
  };

  const enqueueDiscoveryOp = (fn: () => Promise<void>): Promise<void> => {
    const next = discoveryOpChain.then(fn, fn);
    discoveryOpChain = next.then(
      () => {},
      () => {},
    );
    return next;
  };

  const getReachableLanAddresses = (): LocalLanAddresses => {
    const lan = getLanAddressesFn();
    const family =
      gateway?.getBoundFamily() ??
      (bindHost === '::' ? 'dual' : isIPv4(bindHost) ? 'ipv4' : isIPv6(bindHost) ? 'ipv6' : 'dual');
    if (family === 'ipv4') return { ipv4: lan.ipv4, ipv6: [] };
    if (family === 'ipv6') return { ipv4: [], ipv6: lan.ipv6 };
    return lan;
  };

  const getLocalAddressesList = (): string[] => {
    const lan = getReachableLanAddresses();
    return dedupeStrings([...lan.ipv4, ...lan.ipv6]);
  };

  const clearPairingTimer = (): void => {
    if (pairingTimer !== null) {
      clearTimeout(pairingTimer);
      pairingTimer = null;
    }
  };

  const armPairingTimer = (expiresAt: number): void => {
    clearPairingTimer();
    const delayMs = Math.max(1, expiresAt - Date.now());
    pairingTimer = setTimeout(() => {
      pairingTimer = null;
      if (disposed || store === null) return;
      const active = store.getActivePairing();
      if (active === null) {
        mdnsAdvertiser?.update({ pairingOpen: false });
        emitState();
      } else {
        // Node/libuv timers can fire 1 ms early relative to Date.now(); re-arm until expired.
        armPairingTimer(active.expiresAt);
      }
    }, delayMs);
    pairingTimer.unref();
  };

  /** Bonjour's "ready to pair": a PIN any device may use. A PIN bound to one request is not. */
  const isPairingOpen = (): boolean => {
    const active = store?.getActivePairing() ?? null;
    return active !== null && active.requestId === null;
  };

  const armPairRequestTimer = (): void => {
    if (disposed || store === null) return;
    const deadline = store.nextPairRequestDeadline();
    if (pairRequestTimer !== null) {
      clearTimeout(pairRequestTimer);
      pairRequestTimer = null;
    }
    if (deadline === null) return;
    pairRequestTimer = setTimeout(
      () => {
        pairRequestTimer = null;
        if (disposed || store === null) return;
        store.sweepPairRequests();
        armPairRequestTimer();
      },
      Math.max(1, deadline - Date.now()),
    );
    pairRequestTimer.unref();
  };

  const handlePairRequestsChange = (): void => {
    if (disposed || store === null) return;
    armPairRequestTimer();
    const listed = new Set<string>();
    for (const request of store.listPairRequests()) {
      listed.add(request.id);
      if (request.status === 'pending' && !announcedPairRequestIds.has(request.id)) {
        announcedPairRequestIds.add(request.id);
        const now = Date.now();
        if (now - lastPairNoticeAt < PAIR_NOTICE_INTERVAL_MS) continue;
        lastPairNoticeAt = now;
        try {
          opts.onPairRequest?.(request);
        } catch {
          // A notification fault must not break pairing.
        }
      }
    }
    for (const id of announcedPairRequestIds) {
      if (!listed.has(id)) announcedPairRequestIds.delete(id);
    }
    emitState();
  };

  const notifyHostSharingChange = (running: boolean): void => {
    if (hostSharingReported === running) return;
    hostSharingReported = running;
    try {
      opts.onHostSharingChange?.(running);
    } catch {
      // Never let a powerSaveBlocker hook break host lifecycle.
    }
  };

  const getState = (): RemoteState => {
    if (identity === null || store === null) {
      return {
        available: false,
        isRemoteSession: false,
        deviceKind,
        host: {
          mode: 'off',
          running: false,
          port: DEFAULT_REMOTE_PORT,
          boundPort: null,
          hostName: localDeviceName,
          advertiseMdns: false,
          hostId: '',
          addresses: [],
          certFingerprint256: '',
          shortCode: '',
          pqGroup: PQ_TLS_GROUP,
          identityAlgorithm: 'ML-DSA-65',
          activePairing: null,
          pairRequests: [],
          devices: [],
          activeConnections: 0,
          error: hostError,
        },
        active: {
          mode: 'local',
          status: 'disconnected',
          hostId: null,
          hostName: null,
          hostAddress: null,
          pqGroup: null,
          error: null,
          localProxyUrl: null,
        },
        discovered: [],
        savedHosts: [],
        discovering: false,
        outgoingPair: null,
        cloudflare: noCloudflareState(),
      };
    }

    const hostConfig = store.getHostConfig();
    const connectedDeviceIds = gateway?.getConnectedDeviceIds();
    const discovered: DiscoveredPeer[] = discoveredPeers.map((peer) => ({
      hostId: peer.hostId,
      name: peer.name,
      addresses: [...peer.addresses],
      port: peer.port,
      certFpPrefix: peer.certFpPrefix,
      capabilities: [...peer.capabilities],
      deviceKind: deviceKindFromLabel(peer.hardware),
      ...(peer.pairingOpen !== undefined ? { pairingOpen: peer.pairingOpen } : {}),
      lastSeenAt: peer.lastSeenAt,
    }));

    return {
      available: true,
      isRemoteSession: activeMode === 'remote-control',
      deviceKind,
      host: {
        mode: hostConfig.mode,
        running: hostRunning,
        port: hostConfig.port,
        boundPort: gateway?.getBoundPort() ?? null,
        hostName: hostConfig.hostName,
        advertiseMdns: hostConfig.advertiseMdns,
        hostId: identity.hostId,
        addresses: getLocalAddressesList(),
        certFingerprint256: identity.certFingerprint256,
        shortCode: identity.shortCode,
        pqGroup: PQ_TLS_GROUP,
        identityAlgorithm: 'ML-DSA-65',
        activePairing: store.getActivePairing(),
        pairRequests: store.listPairRequests(),
        devices: store.listDevices(connectedDeviceIds),
        activeConnections: gateway?.getActiveConnectionCount() ?? 0,
        error: hostError,
      },
      active: {
        mode: activeMode,
        status: activeStatus,
        hostId: activeHostId,
        hostName: activeHostName,
        hostAddress: activeHostAddress,
        pqGroup: activePqGroup,
        error: activeError,
        localProxyUrl: activeLocalProxyUrl,
        ...(activeEngineOff !== null ? { engineOff: activeEngineOff } : {}),
      },
      discovered,
      savedHosts: store.listSavedHosts().map((saved) => ({
        ...saved,
        path:
          controlBridge !== null &&
          controlPaths !== null &&
          activeHostId === saved.hostId &&
          activeStatus === 'connected'
            ? controlPaths.connected
            : remoteDialer.pathOf(saved.hostId),
      })),
      discovering,
      outgoingPair: outgoingPair === null ? null : { ...outgoingPair.view },
      cloudflare: cloudflare?.getState() ?? noCloudflareState(),
    };
  };

  const emitState = (): void => {
    if (disposed || identity === null || store === null) return;
    const snapshot = getState();
    if (controlBridge !== null) {
      controlBridge.pushLocalRemoteState(snapshot);
    }
    try {
      opts.onStateChange?.(snapshot);
    } catch {
      // Never let a state observer error disrupt manager operations.
    }
  };

  const endDevicePush = async (
    target: RemoteStore,
    ...args: Parameters<RemoteStore['clearDevicePush']>
  ): Promise<boolean> => {
    const ended = await target.clearDevicePush(...args);
    if (ended) emitState();
    return ended;
  };

  const pushSender = createPushSender({
    listDevicePushes: () => store?.listDevicePushes() ?? [],
    clearDevicePush: async (deviceId, address) => {
      if (store !== null) await endDevicePush(store, deviceId, address);
    },
    // Every mode but Off gives a phone control, Engine only too.
    isSharing: () => hostRunning && getEffectiveHostMode() !== 'off',
    hostId: () => identity?.hostId ?? '',
    hostName: () => store?.getHostConfig().hostName ?? localDeviceName,
    fetch: opts.pushFetch ?? fetch,
    delay: (fn, ms) => {
      const timer = setTimeout(fn, ms);
      return () => clearTimeout(timer);
    },
    report: (line) => console.error(`[mlx] push: ${line}`),
  });

  const createObservedGatewayStore = (targetStore: RemoteStore): RemoteStore => {
    return new Proxy(targetStore, {
      get(target, prop) {
        if (prop === 'consumePairingPin') {
          return async (consumeOpts: ConsumePairingPinOptions) => {
            const result = await target.consumePairingPin(consumeOpts);
            if (!disposed && (result.ok || target.getActivePairing() === null)) {
              clearPairingTimer();
              mdnsAdvertiser?.update({ pairingOpen: false });
              emitState();
            }
            return result;
          };
        }
        if (prop === 'grantApp') {
          return async (...args: Parameters<RemoteStore['grantApp']>): ReturnType<RemoteStore['grantApp']> => {
            const granted = await target.grantApp(...args);
            if (granted.ok && !disposed) emitState();
            return granted;
          };
        }
        if (prop === 'revokeDevice') {
          return async (deviceId: string): Promise<boolean> => {
            try {
              return await target.revokeDevice(deviceId);
            } finally {
              if (!disposed) emitState();
            }
          };
        }
        if (prop === 'setDevicePush') {
          return async (...args: Parameters<RemoteStore['setDevicePush']>): Promise<boolean> => {
            const kept = await target.setDevicePush(...args);
            if (kept) emitState();
            return kept;
          };
        }
        if (prop === 'clearDevicePush') {
          return (...args: Parameters<RemoteStore['clearDevicePush']>) => endDevicePush(target, ...args);
        }
        if (prop === 'updateDeviceLabels') {
          return (...args: Parameters<RemoteStore['updateDeviceLabels']>): boolean => {
            const changed = target.updateDeviceLabels(...args);
            if (changed && !disposed) emitState();
            return changed;
          };
        }
        const value: unknown = Reflect.get(target, prop, target);
        return typeof value === 'function' ? (value as (...args: unknown[]) => unknown).bind(target) : value;
      },
    });
  };

  const stopMdnsAdvertiser = async (): Promise<void> => {
    const adv = mdnsAdvertiser;
    mdnsAdvertiser = null;
    if (adv !== null) {
      await adv.stop().catch(() => {});
    }
  };

  const reconcileMdnsAdvertiser = async (): Promise<void> => {
    if (disposed || identity === null || store === null) return;
    const hostConfig = store.getHostConfig();
    const boundPort = gateway?.getBoundPort() ?? null;
    if (!hostRunning || hostConfig.mode === 'off' || !hostConfig.advertiseMdns || boundPort === null) {
      await stopMdnsAdvertiser();
      return;
    }

    const capabilities = capabilitiesForMode(hostConfig.mode);
    const pairingOpen = isPairingOpen();
    if (mdnsAdvertiser !== null) {
      mdnsAdvertiser.update({
        instanceName: hostConfig.hostName,
        port: boundPort,
        capabilities,
        pairingOpen,
      });
      return;
    }

    const adv = new MdnsAdvertiser({
      hostId: identity.hostId,
      instanceName: hostConfig.hostName,
      port: boundPort,
      certFpPrefix: normalizeFingerprint(identity.certFingerprint256).slice(0, 16),
      capabilities,
      hardware: deviceKindLabel(deviceKind),
      pairingOpen,
      ...(opts.mdnsSocketFactory !== undefined ? { socketFactory: opts.mdnsSocketFactory } : {}),
      getAddresses: getReachableLanAddresses,
      ...(opts.mdnsGoodbyeDelayMs !== undefined ? { goodbyeDelayMs: opts.mdnsGoodbyeDelayMs } : {}),
    });

    try {
      await adv.start();
      if (disposed || !hostRunning || !store.getHostConfig().advertiseMdns) {
        await adv.stop().catch(() => {});
        return;
      }
      mdnsAdvertiser = adv;
    } catch {
      // Best-effort: host remains reachable via IP / pairing code even if mDNS fails.
      await adv.stop().catch(() => {});
    }
  };

  const stopHostServices = async (): Promise<void> => {
    clearPairingTimer();
    store?.cancelPairing();
    store?.clearPairRequests();
    await stopMdnsAdvertiser();
    const gw = gateway;
    gateway = null;
    hostRunning = false;
    closeHostTelemetryPort();
    if (gw !== null) {
      await gw.stop().catch(() => {});
    }
    closeHostTelemetryPort();
    notifyHostSharingChange(false);
    cloudflare?.sync();
  };

  const bindCandidateHostGateway = async (
    listenPort: number,
  ): Promise<{ ok: true; gateway: RemoteGateway } | { ok: false; error: string }> => {
    if (identity === null || store === null) {
      return { ok: false, error: 'Remote manager is not initialized.' };
    }

    const getOwnEngineState = opts.getEngineState;
    const gw = createRemoteGateway({
      identity,
      store: createObservedGatewayStore(store),
      getMode: getEffectiveHostMode,
      getHostName: () => store?.getHostConfig().hostName ?? localDeviceName,
      port: listenPort,
      host: bindHost,
      getInferenceTarget: opts.getInferenceTarget,
      ...(getOwnEngineState !== undefined
        ? { getEngineState: () => (activeMode === 'remote-engine' ? 'remote-engine' : getOwnEngineState()) }
        : {}),
      callRuntime: (request, stillAllowed) => requestHostControlApi(manageRuntimeCall(request), stillAllowed),
      openControlPort: opts.openHostControlPort,
      getEngineLive: () => readHostTelemetry('/api/runtime/live'),
      getEngineSeries: ({ from, to, bucketMs }) => {
        const qs = new URLSearchParams({
          from: String(from),
          to: String(to),
          bucketMs: String(bucketMs),
        }).toString();
        return readHostTelemetry(`/api/runtime/series?${qs}`);
      },
      onConnectionsChange: () => {
        if (gateway === gw) {
          emitState();
        }
      },
      ...(opts.wsOptions !== undefined ? { wsOptions: opts.wsOptions } : {}),
      getRelay: () => cloudflare?.getRelay() ?? null,
      getDeviceKind: () => deviceKind,
      getUi: readHostUi,
    });

    try {
      await gw.start();
    } catch (err) {
      return { ok: false, error: errorMessage(err) };
    }

    if (disposed) {
      await gw.stop().catch(() => {});
      return { ok: false, error: 'Remote manager has been disposed.' };
    }

    return { ok: true, gateway: gw };
  };

  const startHostGateway = async (): Promise<{ ok: true } | { ok: false; error: string }> => {
    if (identity === null || store === null) {
      return { ok: false, error: 'Remote manager is not initialized.' };
    }
    const hostConfig = store.getHostConfig();
    const listenPort = opts.gatewayPortOverride ?? hostConfig.port;

    const bound = await bindCandidateHostGateway(listenPort);
    if (!bound.ok) {
      hostRunning = false;
      hostError = bound.error;
      await stopMdnsAdvertiser();
      notifyHostSharingChange(false);
      return bound;
    }

    gateway = bound.gateway;
    hostRunning = true;
    hostError = null;
    readHostUi();
    notifyHostSharingChange(true);
    await reconcileMdnsAdvertiser();
    cloudflare?.sync();
    return { ok: true };
  };

  const createRemoteControlConnector = (bridge: RemoteControlBridge): ExternalRendererConnector => ({
    attachPort(port: RpcPort): () => void {
      if (disposed || controlBridge !== bridge || activeMode !== 'remote-control') {
        try {
          port.close();
        } catch {
          // Already closed.
        }
        return () => {};
      }
      const detach = bridge.attachRendererPort(port);
      bridge.pushLocalRemoteState(getState());
      return detach;
    },
  });

  const stopControlBridgeInternal = (): boolean => {
    const hadBridge = controlBridge !== null || activeMode === 'remote-control';
    const bridge = controlBridge;
    controlBridge = null;
    stopControlRefresh();

    if (bridge !== null) {
      bridge.stop();
    }
    return hadBridge;
  };

  const stopEngineProxyInternal = async (): Promise<void> => {
    const proxy = engineProxy;
    engineProxy = null;
    if (proxy !== null) {
      await proxy.stop().catch(() => {});
    }
  };

  const resetActiveToLocal = (): void => {
    activeMode = 'local';
    activeStatus = 'disconnected';
    activeHostId = null;
    activeHostName = null;
    activeHostAddress = null;
    activePqGroup = null;
    activeError = null;
    activeLocalProxyUrl = null;
    activeEngineOff = null;
  };

  /** A Remote Engine that the app start could not resume stays the chosen one, with why it is not up. */
  const showResumeFailure = (
    saved: SavedRemoteHost,
    address: string,
    message: string,
    engineOff: RemoteEngineOffReason | null,
  ): void => {
    activeMode = 'remote-engine';
    activeStatus = 'error';
    activeHostId = saved.hostId;
    activeHostName = saved.name;
    activeHostAddress = address;
    activePqGroup = null;
    activeError = message;
    activeLocalProxyUrl = null;
    activeEngineOff = engineOff;
  };

  const followHostReply = async (hostId: string, pairing: number, reply: RemotePingResponse): Promise<void> => {
    if (disposed || store === null || reply.hostId !== hostId || pairingOf(hostId) !== pairing) return;
    const before = store.getSavedHost(hostId)?.name;
    let relayWrite: Promise<boolean> = Promise.resolve(false);
    if (reply.relay !== undefined) {
      const forgets = forgetsOf(hostId);
      const write = store.setHostRelay(hostId, reply.relay, () => forgetsOf(hostId) === forgets);
      hostRelayPings.set(hostId, {
        pairing,
        written: write.then(
          () => true,
          () => false,
        ),
      });
      relayWrite = write.catch(() => false);
    }
    await store.renameSavedHost(hostId, reply.name).catch(() => false);
    const relayChanged = await relayWrite;
    const kindChanged =
      reply.deviceKind !== undefined &&
      pairingOf(hostId) === pairing &&
      (await store.setHostDeviceKind(hostId, reply.deviceKind).catch(() => false));
    const name = store.getSavedHost(hostId)?.name;
    if (disposed || name === undefined || (name === before && !relayChanged && !kindChanged)) return;
    if (activeHostId === hostId) activeHostName = name;
    emitState();
  };

  /** The pinned dial of one call to a paired Portato host, or null when `hostId` is not one this device can call. */
  const savedHostDial = (
    hostId: string,
  ): Pick<
    Parameters<typeof pingRemoteHost>[0],
    'host' | 'port' | 'certFingerprint256' | 'deviceToken' | 'labels' | 'via'
  > | null => {
    const saved = store?.getSavedHost(hostId);
    const token = store?.getHostToken(hostId) ?? null;
    if (saved?.kind !== 'portato' || saved.certFingerprint256 === undefined || token === null) return null;
    return {
      host: saved.host,
      port: saved.port,
      certFingerprint256: saved.certFingerprint256,
      deviceToken: token,
      labels: getDeviceLabels(),
      via: routeFor(hostId),
    };
  };

  const pingSavedHost = (hostId: string): Promise<void> | null => {
    const dial = savedHostDial(hostId);
    if (dial === null) return null;
    const pairing = pairingOf(hostId);
    return pingRemoteHost({ ...dial, timeoutMs: pairTimeoutMs }).then((reply) =>
      followHostReply(hostId, pairing, reply),
    );
  };

  const savedHostName = (hostId: string): string => store?.getSavedHost(hostId)?.name ?? 'the host';

  const notPaired = (hostName: string): ApiResponse =>
    failResponse(
      'E_FORBIDDEN',
      `${hostName} no longer accepts this ${deviceKindNoun(deviceKind)}. Pair them again.`,
      'not-paired',
    );

  const unknownOutcome = (hostName: string): ApiResponse =>
    failResponse('E_TIMEOUT', `${hostName} did not answer in time. The change may have been made.`, 'outcome-unknown');

  /** The host's refusal of a `/remote/manage/*` call, for a page of this device. */
  const hostApiRefusal = (
    hostName: string,
    request: RemoteHostApiRequest,
    status: number,
    parsed: unknown,
  ): ApiResponse => {
    const error = isRecord(parsed) && isRecord(parsed.error) ? parsed.error : {};
    const code = isApiErrorCode(error.code) ? error.code : null;
    // Only a host that knows the route gives a code with it: the runtime's own 404 is for a download that is gone.
    if ((status === 404 || status === 405) && code === null) {
      return failResponse(
        'E_UNAVAILABLE',
        `Update Portato on ${hostName} to manage its engine from here.`,
        'host-too-old',
      );
    }
    if (status === 401) return notPaired(hostName);
    if (status === 403 && code === null) {
      return failResponse('E_FORBIDDEN', `${hostName} is not sharing right now.`, 'sharing-off');
    }
    if (status === 429) {
      return failResponse('E_UNAVAILABLE', `${hostName} is busy. Try again in a moment.`, 'host-busy');
    }
    if (error.type === 'outcome_unknown' || (status === 502 && isMutation(request))) {
      return unknownOutcome(hostName);
    }
    if (error.type === 'panel_unavailable') {
      return failResponse(
        'E_UNAVAILABLE',
        `Portato on ${hostName} is not ready. Try again in a moment.`,
        'host-not-ready',
      );
    }
    if (error.reason === 'remote-engine-active') {
      return failResponse(
        'E_CONFLICT',
        engineOffMessage('host-uses-remote-engine', hostName),
        'host-uses-remote-engine',
      );
    }
    const message =
      error.reason === 'models-dir-unavailable'
        ? `The models folder on ${hostName} is not available. Connect its disk, then try again.`
        : typeof error.message === 'string' &&
            error.message.length > 0 &&
            error.message.length <= MAX_HOST_MESSAGE_CHARS
          ? error.message
          : `${hostName} refused this (HTTP ${String(status)}).`;
    const answer = failResponse(code ?? 'E_UNAVAILABLE', message);
    return !answer.ok && isReason(error.reason) ? { ...answer, reason: error.reason } : answer;
  };

  /** One call to a saved Portato host about its engine and models, connected or not. */
  const callManagedHost = async (
    hostId: string,
    request: RemoteHostApiRequest,
    signal?: AbortSignal,
  ): Promise<ApiResponse> => {
    const saved = store?.getSavedHost(hostId);
    if (saved === undefined) return failResponse('E_NOT_FOUND', `Saved host "${hostId}" not found.`);
    if (saved.kind !== 'portato') {
      return failResponse('E_BAD_REQUEST', `${saved.name} is not a Portato device, so it cannot be managed from here.`);
    }
    const dial = savedHostDial(hostId);
    if (dial === null) {
      return failResponse('E_FORBIDDEN', 'Saved device token is missing; please pair again.', 'not-paired');
    }

    let sent = false;
    let answer: Awaited<ReturnType<typeof requestManagedHost>>;
    try {
      answer = await requestManagedHost({
        ...dial,
        request,
        timeoutMs: HOST_API_TIMEOUT_MS,
        onSend: () => {
          sent = true;
        },
        ...(signal !== undefined ? { signal } : {}),
      });
    } catch (err) {
      const hostName = savedHostName(hostId);
      if (sent && isMutation(request)) return unknownOutcome(hostName);
      return failResponse('E_UNAVAILABLE', `Could not reach ${hostName}: ${errorMessage(err)}`, 'host-unreachable');
    }

    const hostName = savedHostName(hostId);
    let parsed: unknown;
    try {
      parsed = JSON.parse(answer.body.toString('utf8'));
    } catch {
      parsed = null;
    }
    if (answer.statusCode < 200 || answer.statusCode >= 300) {
      return hostApiRefusal(hostName, request, answer.statusCode, parsed);
    }
    const body = projectManageReply(request, parsed);
    if (body === null) {
      return isMutation(request)
        ? unknownOutcome(hostName)
        : failResponse('E_UNAVAILABLE', `${hostName} gave an answer this ${deviceKindNoun(deviceKind)} cannot read.`);
    }
    return okResponse(body, answer.statusCode);
  };

  const refreshSavedHostName = (hostId: string): void => {
    hostAskedAt.set(hostId, Date.now());
    if (hostNamePings.has(hostId)) {
      hostNamePingsAgain.add(hostId);
      return;
    }
    const ping = pingSavedHost(hostId);
    if (ping === null) return;
    hostNamePings.add(hostId);
    void ping
      .catch(() => {})
      .finally(() => {
        hostNamePings.delete(hostId);
        if (hostNamePingsAgain.delete(hostId) && !disposed) refreshSavedHostName(hostId);
      });
  };

  /**
   * Asks the host of the connection that is up again once the last ask is {@link HOST_REFRESH_MS} old: its reply is how
   * the client learns of a relay set up since, which it needs to reach the host once it leaves the LAN.
   */
  const refreshConnectedHost = (hostId: string): void => {
    if (disposed || activeHostId !== hostId || activeStatus !== 'connected') return;
    const askedAt = hostAskedAt.get(hostId);
    const now = Date.now();
    if (askedAt !== undefined && now >= askedAt && now - askedAt < HOST_REFRESH_MS) return;
    refreshSavedHostName(hostId);
  };

  const stopControlRefresh = (): void => {
    if (controlRefreshTimer !== null) clearTimeout(controlRefreshTimer);
    controlRefreshTimer = null;
  };

  /** Remote Control dials only to connect: while it stays up, this stands in for the Remote Engine's health polls. */
  const scheduleControlRefresh = (bridge: RemoteControlBridge, hostId: string): void => {
    stopControlRefresh();
    const left = (hostAskedAt.get(hostId) ?? Date.now()) + HOST_REFRESH_MS - Date.now();
    controlRefreshTimer = setTimeout(
      () => {
        controlRefreshTimer = null;
        if (disposed || controlBridge !== bridge) return;
        refreshConnectedHost(hostId);
        scheduleControlRefresh(bridge, hostId);
      },
      left > 0 && left <= HOST_REFRESH_MS ? left : HOST_REFRESH_MS,
    );
    controlRefreshTimer.unref();
  };

  const startRemoteEngineForHost = async (
    savedHost: SavedRemoteHost,
    token: string | null,
    gen: number,
    persistPreference: boolean,
    isBootResume: boolean,
  ): Promise<{ ok: true } | { ok: false; code: ApiErrorCode; message: string; engineOff?: RemoteEngineOffReason }> => {
    if (store === null) {
      return { ok: false, code: 'E_UNAVAILABLE', message: 'Remote manager is not initialized.' };
    }

    let target: RemoteEngineTarget;
    let displayAddress: string;
    if (savedHost.kind === 'portato') {
      if (
        typeof savedHost.certFingerprint256 !== 'string' ||
        savedHost.certFingerprint256.length === 0 ||
        token === null ||
        token.length === 0
      ) {
        return {
          ok: false,
          code: 'E_FORBIDDEN',
          message: 'Saved Portato host credentials are missing; please pair again.',
        };
      }
      target = {
        kind: 'portato',
        hostId: savedHost.hostId,
        hostName: savedHost.name,
        host: savedHost.host,
        port: savedHost.port,
        certFingerprint256: savedHost.certFingerprint256,
        deviceToken: token,
      };
      displayAddress = savedHostAddress(savedHost);
    } else {
      const baseUrl = savedHost.baseUrl ?? `http://${formatHostAddress(savedHost.host, savedHost.port)}`;
      target = {
        kind: 'mlx-serve',
        hostId: savedHost.hostId,
        hostName: savedHost.name,
        baseUrl,
        token,
      };
      displayAddress = baseUrl;
    }

    let proxy: RemoteEngineProxy;
    try {
      proxy = createRemoteEngineProxy({
        target,
        ...(opts.publishEndpoint !== undefined ? { publishEndpoint: opts.publishEndpoint } : {}),
        ...(opts.healthIntervalMs !== undefined ? { healthIntervalMs: opts.healthIntervalMs } : {}),
        ...(opts.probeTimeoutMs !== undefined ? { probeTimeoutMs: opts.probeTimeoutMs } : {}),
        getDeviceLabels,
        ...(savedHost.kind === 'portato'
          ? {
              getDeviceToken: () => store?.getHostToken(savedHost.hostId) ?? null,
              getRoute: () => routeFor(savedHost.hostId, () => engineProxy === proxy),
            }
          : {}),
        onStatus: (update) => {
          if (engineProxy !== proxy || disposed) return;
          const recovered = update.status === 'connected' && activeStatus !== 'connected';
          activeStatus = update.status;
          activePqGroup = update.pqGroup;
          activeError = update.error;
          activeLocalProxyUrl = update.localUrl;
          activeEngineOff = update.engineOff;
          emitState();
          if (recovered) refreshSavedHostName(savedHost.hostId);
        },
      });
    } catch (err) {
      const msg = errorMessage(err);
      if (isBootResume) {
        showResumeFailure(savedHost, displayAddress, msg, null);
        emitState();
      }
      return { ok: false, code: 'E_BAD_REQUEST', message: msg };
    }

    // Phase 1: probe candidate remote host WITHOUT touching the currently working engine
    // or publishing `inference.json`. If the probe fails, the working engine stays intact.
    try {
      await proxy.start({ deferPublish: true });
    } catch (err) {
      const msg = errorMessage(err);
      const engineOff = err instanceof RemoteEngineOffError ? err.reason : null;
      await proxy.stop().catch(() => {});
      if (disposed || gen !== connectGeneration) {
        return { ok: false, code: 'E_CONFLICT', message: 'Connection request was superseded.' };
      }
      if (isBootResume) {
        showResumeFailure(savedHost, displayAddress, msg, engineOff);
        emitState();
      }
      return {
        ok: false,
        code: 'E_UNAVAILABLE',
        message: msg,
        ...(engineOff !== null ? { engineOff } : {}),
      };
    }

    if (disposed || gen !== connectGeneration) {
      await proxy.stop().catch(() => {});
      return { ok: false, code: 'E_CONFLICT', message: 'Connection request was superseded.' };
    }

    // Phase 2: pause & drain any retiring proxy's background publisher BEFORE
    // atomically publishing `inference.json` for the verified candidate proxy.
    // The retiring proxy's loopback HTTP server and existing `inference.json` stay
    // 100% live while paused; if candidate publication fails or is superseded, the
    // retiring proxy resumes polling with zero endpoint loss.
    const prevProxy = engineProxy;
    if (prevProxy !== null) {
      await prevProxy.pausePublication();
      if (disposed || gen !== connectGeneration) {
        if (!disposed && engineProxy === prevProxy) {
          prevProxy.resumePublication();
        }
        await proxy.stop().catch(() => {});
        return { ok: false, code: 'E_CONFLICT', message: 'Connection request was superseded.' };
      }
    }

    try {
      await proxy.activatePublication();
    } catch (err) {
      const msg = errorMessage(err);
      await proxy.stop().catch(() => {});
      if (!disposed && engineProxy === prevProxy) {
        prevProxy?.resumePublication();
      }
      if (disposed || gen !== connectGeneration) {
        return { ok: false, code: 'E_CONFLICT', message: 'Connection request was superseded.' };
      }
      if (isBootResume) {
        showResumeFailure(savedHost, displayAddress, msg, null);
        emitState();
      }
      return { ok: false, code: 'E_UNAVAILABLE', message: msg };
    }

    if (disposed || gen !== connectGeneration) {
      await proxy.stop().catch(() => {});
      if (!disposed && engineProxy === prevProxy) {
        prevProxy?.resumePublication();
      }
      return { ok: false, code: 'E_CONFLICT', message: 'Connection request was superseded.' };
    }

    // Phase 3: publication committed — swap live state first, then retire the previous
    // control bridge, previous remote proxy, and local sidecar.
    const retiringProxy = engineProxy;
    const wasRemoteControl = stopControlBridgeInternal();
    engineProxy = proxy;
    // The connect ping at the end asks the host; the polls until then must not ask too.
    hostAskedAt.set(savedHost.hostId, Date.now());

    const snap = proxy.getSnapshot();
    activeMode = 'remote-engine';
    activeStatus = snap.status;
    activeHostId = savedHost.hostId;
    activeHostName = savedHost.name;
    activeHostAddress = displayAddress;
    activePqGroup = snap.pqGroup;
    activeError = snap.error;
    activeLocalProxyUrl = snap.localUrl;
    activeEngineOff = snap.engineOff;
    emitState();

    if (wasRemoteControl) {
      try {
        opts.restoreLocalRenderer();
      } catch {
        // Never let renderer restore faults interrupt a committed remote-engine switch.
      }
    }
    if (retiringProxy !== null) {
      await retiringProxy.stop().catch(() => {});
    }
    try {
      await opts.onRemoteEngineModeChange?.(true);
    } catch {
      // Best-effort local sidecar stop once the new remote proxy has published.
    }

    if (disposed || gen !== connectGeneration) {
      if (engineProxy === proxy) {
        engineProxy = null;
      }
      await proxy.stop().catch(() => {});
      return { ok: false, code: 'E_CONFLICT', message: 'Connection request was superseded.' };
    }

    if (engineProxy === proxy) {
      try {
        await proxy.republishNow();
      } catch {
        // Best-effort reclaim of inference.json after local sidecar teardown.
      }
      if (disposed || gen !== connectGeneration) {
        if (engineProxy === proxy) {
          engineProxy = null;
        }
        await proxy.stop().catch(() => {});
        return { ok: false, code: 'E_CONFLICT', message: 'Connection request was superseded.' };
      }
    }

    try {
      const latestSaved = store.getSavedHost(savedHost.hostId) ?? savedHost;
      try {
        await store.upsertSavedHost({ ...latestSaved, lastConnectedAt: Date.now() });
      } catch {
        // Best-effort bookkeeping: never fail a live connection or abort init() over a timestamp write.
      }
      if (persistPreference) {
        await store.setActivePreference({ mode: 'remote-engine', hostId: savedHost.hostId });
      }
    } finally {
      emitState();
    }
    refreshSavedHostName(savedHost.hostId);
    return { ok: true };
  };

  const handleDiscoveredPeersChange = async (peers: DiscoveredMdnsPeer[]): Promise<void> => {
    if (disposed || store === null) return;
    discoveredPeers = peers;

    for (const peer of peers) {
      if (disposed) return;
      const saved = store.getSavedHost(peer.hostId);
      if (saved === undefined || saved.kind !== 'portato' || peer.addresses.length === 0) continue;

      let persistPromise: Promise<boolean>;
      try {
        persistPromise = store.updateHostAddresses(peer.hostId, peer.addresses, peer.port);
      } catch {
        continue;
      }

      // Bonjour is unauthenticated: a different name only prompts the pinned ping, whose reply renames.
      if (peer.name !== saved.name || saved.deviceKind === undefined) refreshSavedHostName(peer.hostId);

      // `store.updateHostAddresses` mutates the in-memory savedHost before awaiting
      // disk persistence; sync active transport immediately so state never diverges.
      const updated = store.getSavedHost(peer.hostId);
      if (updated !== undefined && activeHostId === peer.hostId) {
        const nextDisplay = savedHostAddress(updated);
        if (nextDisplay !== activeHostAddress) {
          activeHostAddress = nextDisplay;
          if (activeMode === 'remote-engine' && engineProxy !== null) {
            try {
              engineProxy.updateTargetAddress(updated.host, updated.port);
            } catch {
              // Ignore invalid address update.
            }
          } else if (activeMode === 'remote-control' && controlBridge !== null) {
            try {
              controlBridge.updateAddress(updated.host, updated.port);
            } catch {
              // Ignore invalid address update.
            }
          }
        }
      }

      try {
        await persistPromise;
      } catch {
        // Ignore malformed mDNS port/address announcements from untrusted peers.
      }
    }

    if (!disposed) {
      emitState();
    }
  };

  // -------------------------------------------------------------------------
  // Action Handlers
  // -------------------------------------------------------------------------

  const announceNameToActiveHost = (): void => {
    if (activeMode === 'local' || activeStatus !== 'connected' || activeHostId === null) return;
    refreshSavedHostName(activeHostId);
  };

  const handleUpdateHost = async (payload: UpdateHostConfigRequest): Promise<ApiResponse> => {
    if (store === null || identity === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }

    if (payload.mode !== undefined && !isValidHostMode(payload.mode)) {
      return failResponse('E_BAD_REQUEST', 'Field "mode" must be "off", "inference", or "control".');
    }
    if (payload.port !== undefined && !isValidPort(payload.port, true)) {
      return failResponse('E_BAD_REQUEST', 'Field "port" must be an integer between 0 and 65535.');
    }
    if (
      payload.hostName !== undefined &&
      (typeof payload.hostName !== 'string' || payload.hostName.trim().length === 0)
    ) {
      return failResponse('E_BAD_REQUEST', 'Field "hostName" must be a non-empty string.');
    }
    if (payload.advertiseMdns !== undefined && typeof payload.advertiseMdns !== 'boolean') {
      return failResponse('E_BAD_REQUEST', 'Field "advertiseMdns" must be a boolean.');
    }

    const prevConfig = store.getHostConfig();
    const targetMode: HostSharingMode = payload.mode ?? prevConfig.mode;
    const targetPort: number = payload.port ?? prevConfig.port;
    const isRestrictiveDowngradeToInference =
      payload.mode === 'inference' && HOST_MODE_RANK[prevConfig.mode] > HOST_MODE_RANK['inference'];

    const enforceInferenceModeRestrictions = (): void => {
      store!.endComputerControlPairing();
      if (store!.getActivePairing() === null) {
        clearPairingTimer();
        mdnsAdvertiser?.update({ pairingOpen: false });
      }
      gateway?.disconnectControlSessions();
    };

    // Immediately enforce restrictive live controls BEFORE awaiting bind or disk
    // persistence so a failing bind or config.json write can never leave control
    // sessions or host sharing active.
    if (payload.mode === 'off') {
      liveModeCeiling = 'off';
      hostError = null;
      await stopHostServices();
    } else if (payload.mode === 'inference') {
      if (isRestrictiveDowngradeToInference && liveModeCeiling !== 'off') {
        liveModeCeiling = 'inference';
      }
      enforceInferenceModeRestrictions();
    }

    if (targetMode === 'off') {
      try {
        await store.updateHostConfig(payload);
      } catch (err) {
        emitState();
        if (err instanceof RangeError) {
          return failResponse('E_BAD_REQUEST', errorMessage(err));
        }
        return failResponse('E_INTERNAL', errorMessage(err));
      }
      if (store.getHostConfig().hostName !== prevConfig.hostName) announceNameToActiveHost();

      if (payload.mode !== undefined) {
        liveModeCeiling = null;
      }
      hostError = null;
      await stopHostServices();
      emitState();
      return okResponse(getState());
    }

    // Target mode is active ('inference' or 'control').
    // Bind any replacement gateway on the requested port FIRST (before stopping the
    // existing listener or persisting the new port) so an occupied port never tears
    // down a working listener.
    const hasRunningGateway = gateway !== null && hostRunning;
    const currentBoundPort = gateway?.getBoundPort() ?? null;
    const portChanged =
      opts.gatewayPortOverride === undefined &&
      (targetPort === 0 ? prevConfig.port !== 0 : currentBoundPort !== targetPort);
    const needsNewGateway = !hasRunningGateway || portChanged;

    let nextGateway: RemoteGateway | null = null;
    if (needsNewGateway) {
      const listenPort = opts.gatewayPortOverride ?? targetPort;
      const bound = await bindCandidateHostGateway(listenPort);
      if (disposed) {
        if (bound.ok) {
          await bound.gateway.stop().catch(() => {});
        }
        return failResponse('E_UNAVAILABLE', 'Remote manager has been disposed.');
      }
      if (!bound.ok) {
        hostError = bound.error;
        if (isRestrictiveDowngradeToInference) {
          try {
            await store.updateHostConfig({ mode: 'inference' });
            if (liveModeCeiling === 'inference') {
              liveModeCeiling = null;
            }
            if (hasRunningGateway) {
              await reconcileMdnsAdvertiser();
            }
          } catch {
            // Keep `liveModeCeiling = 'inference'` enforced if persisting the downgrade also fails.
          }
        }
        emitState();
        return failResponse('E_CONFLICT', bound.error);
      }
      nextGateway = bound.gateway;
    }

    let nextConfig;
    try {
      nextConfig = await store.updateHostConfig(payload);
    } catch (err) {
      if (nextGateway !== null) {
        await nextGateway.stop().catch(() => {});
      }
      emitState();
      if (err instanceof RangeError) {
        return failResponse('E_BAD_REQUEST', errorMessage(err));
      }
      return failResponse('E_INTERNAL', errorMessage(err));
    }

    if (disposed) {
      if (nextGateway !== null) {
        await nextGateway.stop().catch(() => {});
      }
      return failResponse('E_UNAVAILABLE', 'Remote manager has been disposed.');
    }
    if (nextConfig.hostName !== prevConfig.hostName) announceNameToActiveHost();

    if (payload.mode !== undefined) {
      liveModeCeiling = null;
    }

    // Always reconcile live permissions against `nextConfig.mode` (not just on
    // `prevConfig.mode -> nextConfig.mode` transitions) so every retry unconditionally
    // enforces restrictive mode rules.
    if (nextConfig.mode === 'inference') {
      enforceInferenceModeRestrictions();
    }

    if (nextGateway !== null) {
      const prevGateway = gateway;
      gateway = nextGateway;
      hostRunning = true;
      hostError = null;
      notifyHostSharingChange(true);
      if (prevGateway !== null) {
        await prevGateway.stop().catch(() => {});
      }
      if (disposed) {
        if (gateway === nextGateway) {
          gateway = null;
          hostRunning = false;
        }
        await nextGateway.stop().catch(() => {});
        return failResponse('E_UNAVAILABLE', 'Remote manager has been disposed.');
      }
    } else {
      hostError = null;
    }

    await reconcileMdnsAdvertiser();
    cloudflare?.sync();
    emitState();
    return okResponse(getState());
  };

  const handleStartPairing = async (payload: StartPairingRequest): Promise<ApiResponse> => {
    if (store === null || identity === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    if (!isValidScope(payload.scope)) {
      return failResponse('E_BAD_REQUEST', 'Pairing scope must be "inference" or "control".');
    }

    const hostConfig = store.getHostConfig();
    const boundPort = gateway?.getBoundPort() ?? null;
    if (!hostRunning || hostConfig.mode === 'off' || boundPort === null) {
      return failResponse('E_CONFLICT', 'Host sharing must be running before starting pairing.');
    }
    if (hostConfig.mode === 'inference' && payload.scope === 'control') {
      return failResponse('E_BAD_REQUEST', 'Control scope is not permitted when host mode is "inference".');
    }

    const session = store.startPairing({
      scope: payload.scope,
      hostId: identity.hostId,
      hostName: hostConfig.hostName,
      addresses: getLocalAddressesList(),
      port: boundPort,
      certFingerprint256: identity.certFingerprint256,
      shortCode: identity.shortCode,
      relay: cloudflare?.getRelay() ?? null,
    });

    mdnsAdvertiser?.update({ pairingOpen: isPairingOpen() });
    armPairingTimer(session.expiresAt);
    emitState();
    return okResponse(session);
  };

  const handleApprovePairRequest = (id: string, scope: RemoteScope): ApiResponse => {
    if (store === null || identity === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    const trimmed = typeof id === 'string' ? id.trim() : '';
    if (trimmed.length === 0) {
      return failResponse('E_BAD_REQUEST', 'Pair request ID is required.');
    }
    if (!isValidScope(scope)) {
      return failResponse('E_BAD_REQUEST', 'Pairing scope must be "inference" or "control".');
    }
    const mode = getEffectiveHostMode();
    const boundPort = gateway?.getBoundPort() ?? null;
    if (!hostRunning || mode === 'off' || boundPort === null) {
      return failResponse('E_CONFLICT', 'Host sharing must be running before approving a pair request.');
    }

    const result = store.approvePairRequest(trimmed, {
      scope: mode === 'control' || store.isMobilePairRequest(trimmed) ? scope : 'inference',
      hostId: identity.hostId,
      hostName: store.getHostConfig().hostName,
      addresses: getLocalAddressesList(),
      port: boundPort,
      certFingerprint256: identity.certFingerprint256,
      shortCode: identity.shortCode,
    });
    if (!result.ok) {
      return failResponse(result.status === 404 ? 'E_NOT_FOUND' : 'E_CONFLICT', result.error);
    }

    mdnsAdvertiser?.update({ pairingOpen: isPairingOpen() });
    armPairingTimer(result.session.expiresAt);
    emitState();
    return okResponse(result.session);
  };

  const handleDenyPairRequest = (id: string): ApiResponse => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    const trimmed = typeof id === 'string' ? id.trim() : '';
    if (trimmed.length === 0) {
      return failResponse('E_BAD_REQUEST', 'Pair request ID is required.');
    }
    const result = store.denyPairRequest(trimmed);
    if (!result.ok) {
      return failResponse(result.status === 404 ? 'E_NOT_FOUND' : 'E_CONFLICT', result.error);
    }
    if (store.getActivePairing() === null) {
      clearPairingTimer();
    }
    emitState();
    return okResponse(getState());
  };

  const handleCancelPairing = (): ApiResponse => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    store.cancelPairing();
    clearPairingTimer();
    mdnsAdvertiser?.update({ pairingOpen: false });
    emitState();
    return okResponse(getState());
  };

  const handleRevokeDevice = async (deviceId: string): Promise<ApiResponse> => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    const trimmed = typeof deviceId === 'string' ? deviceId.trim() : '';
    if (trimmed.length === 0) {
      return failResponse('E_BAD_REQUEST', 'Device ID is required.');
    }
    // `store.revokeDevice` removes the device, and the apps on it, from in-memory auth synchronously
    // before awaiting disk persistence. Disconnect active sessions immediately so a disk save failure
    // can never leave a revoked device connected.
    const endedIds = store.idsEndedWith(trimmed);
    const persistPromise = store.revokeDevice(trimmed);
    for (const id of endedIds) gateway?.disconnectDevice(id);
    let removed: boolean;
    try {
      removed = await persistPromise;
    } catch (err) {
      emitState();
      return failResponse('E_INTERNAL', `Device disconnected, but failed to persist revocation: ${errorMessage(err)}`);
    }
    if (!removed) {
      return failResponse('E_NOT_FOUND', `Paired device "${trimmed}" not found.`);
    }
    emitState();
    return okResponse(getState());
  };

  const savePairedHost = (
    pairResult: PairCompletionResult,
    otherRelay: RelayEndpoint | null,
    /** How to pair again when the saved address is not known to reach the host; null when it is. */
    pairAgain: (saved: SavedRemoteHost) => string | null,
    build: (existing: SavedRemoteHost | undefined) => SavedRemoteHost,
  ): Promise<SavedRemoteHost> => {
    const hostId = pairResult.hostId;
    const save = async (): Promise<SavedRemoteHost> => {
      if (store === null) throw new Error('Remote manager is not initialized.');
      const savedHost = build(store.getSavedHost(hostId));
      const pairing = nextPairing(hostId);
      const forgets = forgetsOf(hostId);
      await store.upsertSavedHost(savedHost, pairResult.deviceToken);
      const pairedRelay = pairResult.relay === undefined ? otherRelay : pairResult.relay;
      const ping = hostRelayPings.get(hostId);
      if ((pairedRelay !== null || pairResult.relay === null) && !(ping?.pairing === pairing && (await ping.written))) {
        await store
          .setHostRelay(hostId, pairedRelay, () => forgetsOf(hostId) === forgets)
          .catch(() => {
            const again = pairAgain(savedHost);
            throw new Error(
              again === null
                ? 'Portato could not update how to reach this device through Cloudflare.'
                : `Portato could not save how to reach this device. ${again}`,
            );
          });
      }
      return savedHost;
    };
    const saving = (hostSaves.get(hostId) ?? Promise.resolve()).then(save);
    const idle = saving.then(
      () => {},
      () => {},
    );
    hostSaves.set(hostId, idle);
    void idle.then(() => {
      if (hostSaves.get(hostId) === idle) hostSaves.delete(hostId);
    });
    return saving;
  };

  const handlePairHost = async (payload: PairHostRequest): Promise<ApiResponse> => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }

    if (payload.scope !== undefined && !isValidScope(payload.scope)) {
      return failResponse('E_BAD_REQUEST', 'Field "scope" must be "inference" or "control".');
    }

    const rawPairingCode = typeof payload.pairingCode === 'string' ? payload.pairingCode.trim() : '';
    if (rawPairingCode.length > 0) {
      const parsed = parsePairingCode(rawPairingCode);
      if (parsed === null) {
        return failResponse('E_BAD_REQUEST', 'Invalid pairing code.');
      }
      if (Date.now() >= parsed.expiresAt) {
        return failResponse('E_BAD_REQUEST', 'Pairing code has expired.');
      }
      if (payload.scope === 'control' && parsed.scope !== 'control') {
        return failResponse('E_BAD_REQUEST', 'Requested control scope exceeds the pairing code scope.');
      }

      const totalBudgetMs = Math.min(MAX_PAIR_BUDGET_MS, opts.maxPairBudgetMs ?? MAX_PAIR_BUDGET_MS);
      const deadline = Date.now() + totalBudgetMs;

      const discoveredMatch = discoveredPeers.find((peer) => peer.hostId === parsed.hostId);
      const codeRelay = parsed.relay ?? null;
      const listed = dedupeStrings([
        ...parsed.addresses,
        ...(discoveredMatch?.addresses ?? []),
        ...(typeof payload.host === 'string' ? [payload.host] : []),
      ]).slice(0, MAX_PAIR_CANDIDATES);
      if (listed.length === 0 && codeRelay === null) {
        return failResponse('E_BAD_REQUEST', 'Pairing code contains no reachable addresses.');
      }

      // Each address alone first, the relay once after: an address the relay stood in for is not known to work here.
      // A handshake an address fails says only that it is not the host; a failed relay leaves each address an equal
      // share of the time left, quickest to fail alone first so the time those do not use goes to slow ones, and its
      // error is the one shown.
      const tries: Array<{ addr: string; via: RemoteRoute }> = listed.map((addr) => ({
        addr,
        via: codeRelay === null ? routeVia(null) : probeVia,
      }));
      if (codeRelay !== null) tries.push({ addr: '', via: routeVia(codeRelay) });

      let matchedAddress: string | null = null;
      let pairResult: PairCompletionResult | null = null;
      let lastError: unknown = null;
      let relayError: unknown = null;
      let retriesLeft = 0;
      const failedIn = new Map<string, number>();
      const timedOut = (): ApiResponse =>
        relayError !== null
          ? mapPairingError(relayError)
          : failResponse('E_TIMEOUT', `Pairing timed out after ${String(totalBudgetMs)} ms.`);

      for (const { addr, via } of tries) {
        if (disposed) {
          return failResponse('E_UNAVAILABLE', 'Remote manager has been disposed.');
        }
        const remaining = deadline - Date.now();
        if (remaining <= 0) {
          return timedOut();
        }
        const share = retriesLeft > 0 ? Math.ceil(remaining / retriesLeft) : remaining;
        if (retriesLeft > 0) retriesLeft -= 1;
        const startedAt = Date.now();
        try {
          const labels = getDeviceLabels();
          pairResult = await pairWithRemoteHost({
            host: addr,
            port: parsed.port,
            pin: parsed.pin,
            deviceName: labels.name,
            ...(labels.hostId !== null ? { deviceHostId: labels.hostId } : {}),
            scope: payload.scope ?? parsed.scope,
            expectedShortCode: parsed.shortCode,
            expectedHostId: parsed.hostId,
            expectedFingerprint256: parsed.certFingerprint256,
            timeoutMs: Math.min(pairTimeoutMs, share),
            via,
          });
          matchedAddress = addr.length > 0 ? addr : (listed[0] ?? '');
          break;
        } catch (err) {
          lastError = relayError ?? err;
          failedIn.set(addr, Date.now() - startedAt);
          if (codeRelay !== null && via.relay === null && err instanceof PqTlsDialError) continue;
          if (isSecurityOrProtocolPairingError(err)) {
            return mapPairingError(err);
          }
          if (Date.now() >= deadline) {
            return timedOut();
          }
          if (via.relay !== null) {
            relayError = err;
            retriesLeft = listed.length;
            const quickestFirst = [...listed].sort((a, b) => (failedIn.get(a) ?? 0) - (failedIn.get(b) ?? 0));
            tries.push(...quickestFirst.map((again) => ({ addr: again, via: routeVia(null) })));
          }
        }
      }

      if (pairResult === null || matchedAddress === null) {
        return mapPairingError(lastError ?? new Error('Failed to reach remote host.'));
      }

      // Through the relay, the saved address is one the direct tries could not reach.
      const pairAgain = (): string | null => (pairResult.path === 'relay' ? 'Pair again with a new code.' : null);
      const savedHost = await savePairedHost(pairResult, codeRelay, pairAgain, (existing) => ({
        hostId: pairResult.hostId,
        name: pairResult.name,
        kind: 'portato',
        host: matchedAddress,
        port: matchedAddress.length > 0 ? parsed.port : 0,
        addresses: dedupeStrings([matchedAddress, ...listed]),
        certFingerprint256: pairResult.certFingerprint256,
        identityPubKeyPem: pairResult.identityPubKeyPem,
        shortCode: pairResult.shortCode,
        scope: pairResult.scope,
        pqVerified: true,
        lastConnectedAt: existing?.lastConnectedAt ?? null,
        addedAt: existing?.addedAt ?? Date.now(),
        ...savedDeviceKind(pairResult, existing),
        ...(existing?.relay !== undefined ? { relay: existing.relay } : {}),
        tokenLink: null,
      }));
      emitState();
      return okResponse(store.getSavedHost(savedHost.hostId) ?? savedHost);
    }

    const requestedHost = typeof payload.host === 'string' ? payload.host.trim() : '';
    const requestedRelay = parseCloudflareAddress(requestedHost, allowInsecureRelay(opts.cloudflare?.env));
    const pin = typeof payload.pin === 'string' ? payload.pin.trim() : '';
    const approved = outgoingPair;
    const matchesApproved = (entry: OutgoingPairEntry): boolean => {
      if (requestedHost.length === 0) return true;
      if (requestedRelay !== null) return entry.relay !== null && entry.relay.url === requestedRelay.url;
      return requestedHost === entry.host && (payload.port ?? entry.port) === entry.port;
    };
    const bound =
      approved !== null &&
      approved.view.status === 'approved' &&
      approved.host !== null &&
      approved.certFingerprint256 !== null &&
      matchesApproved(approved)
        ? approved
        : null;
    const relay = bound !== null ? bound.relay : requestedRelay;
    const host = bound?.host ?? (requestedRelay !== null ? '' : requestedHost);
    if (host.length === 0 && relay === null) {
      return failResponse('E_BAD_REQUEST', 'Either "pairingCode" or "host" and "pin" are required.');
    }
    if (pin.length === 0) {
      return failResponse('E_BAD_REQUEST', 'Pairing PIN is required.');
    }
    const normalizedShortCode =
      typeof payload.expectedShortCode === 'string' ? normalizeShortCode(payload.expectedShortCode) : null;
    if (normalizedShortCode === null) {
      return failResponse(
        'E_BAD_REQUEST',
        'Verification code (XXXX-XXXX) shown on the other device is required to pair safely.',
      );
    }
    const port = host.length === 0 ? 0 : (bound?.port ?? payload.port ?? DEFAULT_REMOTE_PORT);
    if (host.length > 0 && !isValidPort(port, false)) {
      return failResponse('E_BAD_REQUEST', 'Port must be an integer between 1 and 65535.');
    }

    const totalBudgetMs = Math.min(MAX_PAIR_BUDGET_MS, opts.maxPairBudgetMs ?? MAX_PAIR_BUDGET_MS);
    if (totalBudgetMs <= 0) {
      return failResponse('E_TIMEOUT', `Pairing timed out after ${String(totalBudgetMs)} ms.`);
    }

    let pairResult: PairCompletionResult;
    try {
      const labels = getDeviceLabels();
      pairResult = await pairWithRemoteHost({
        host,
        port,
        pin,
        deviceName: labels.name,
        ...(labels.hostId !== null ? { deviceHostId: labels.hostId } : {}),
        ...(payload.scope !== undefined ? { scope: payload.scope } : {}),
        expectedShortCode: normalizedShortCode,
        timeoutMs: Math.min(pairTimeoutMs, totalBudgetMs),
        via: routeVia(relay),
        ...(bound !== null
          ? {
              requestSecret: bound.secret,
              expectedFingerprint256: bound.certFingerprint256!,
              ...(bound.view.hostId !== null ? { expectedHostId: bound.view.hostId } : {}),
            }
          : {}),
      });
    } catch (err) {
      return mapPairingError(err);
    }

    const pairAgain = (saved: SavedRemoteHost): string | null =>
      saved.host.length > 0 ? null : 'Send a new request to pair again.';
    const savedHost = await savePairedHost(pairResult, relay, pairAgain, (existing) => {
      const discoveredMatch = discoveredPeers.find((peer) => peer.hostId === pairResult.hostId);
      const knownAddresses = dedupeStrings([
        host,
        ...(discoveredMatch?.addresses ?? []),
        ...(existing?.addresses ?? []),
      ]);
      const savedAddress =
        host.length > 0
          ? { host, port }
          : discoveredMatch !== undefined && knownAddresses.length > 0
            ? { host: knownAddresses[0]!, port: discoveredMatch.port }
            : existing !== undefined && existing.host.length > 0
              ? { host: existing.host, port: existing.port }
              : { host: '', port: 0 };
      return {
        hostId: pairResult.hostId,
        name: pairResult.name,
        kind: 'portato',
        host: savedAddress.host,
        port: savedAddress.port,
        addresses: knownAddresses,
        certFingerprint256: pairResult.certFingerprint256,
        identityPubKeyPem: pairResult.identityPubKeyPem,
        shortCode: pairResult.shortCode,
        scope: pairResult.scope,
        pqVerified: true,
        lastConnectedAt: existing?.lastConnectedAt ?? null,
        addedAt: existing?.addedAt ?? Date.now(),
        ...savedDeviceKind(pairResult, existing),
        ...(existing?.relay !== undefined ? { relay: existing.relay } : {}),
        tokenLink: null,
      };
    });
    if (bound !== null && outgoingPair === bound) {
      bound.view.savedHostId = savedHost.hostId;
      setOutgoingPairStatus(bound, 'paired', null);
    }
    emitState();
    return okResponse(store.getSavedHost(savedHost.hostId) ?? savedHost);
  };

  const setOutgoingPairStatus = (entry: OutgoingPairEntry, status: OutgoingPairStatus, error: string | null): void => {
    entry.view.status = status;
    entry.view.error = error;
    if (!isOutgoingPairPolling(status)) {
      entry.poll?.abort();
      entry.poll = null;
    }
    if (status === 'paired' && entry.clearTimer === null) {
      entry.clearTimer = setTimeout(() => {
        entry.clearTimer = null;
        if (outgoingPair === entry) {
          outgoingPair = null;
          emitState();
        }
      }, OUTGOING_PAIR_CLEAR_MS);
      entry.clearTimer.unref();
    }
    emitState();
  };

  const releaseOutgoingPair = (entry: OutgoingPairEntry): void => {
    entry.poll?.abort();
    entry.poll = null;
    if (entry.clearTimer !== null) {
      clearTimeout(entry.clearTimer);
      entry.clearTimer = null;
    }
  };

  /** Best effort: the host also drops an unanswered request after its TTL. */
  const withdrawOutgoingPair = async (entry: OutgoingPairEntry): Promise<void> => {
    if (!entry.posted || entry.host === null || entry.certFingerprint256 === null) return;
    try {
      await cancelRemotePairRequest({
        host: entry.host,
        port: entry.port,
        certFingerprint256: entry.certFingerprint256,
        requestSecret: entry.secret,
        timeoutMs: pairTimeoutMs,
        via: routeVia(entry.relay),
      });
    } catch {
      // The host may be gone; nothing else to withdraw.
    }
  };

  const pollOutgoingPair = async (entry: OutgoingPairEntry): Promise<void> => {
    let failures = 0;
    while (!disposed && outgoingPair === entry && isOutgoingPairPolling(entry.view.status)) {
      const controller = new AbortController();
      entry.poll = controller;
      let result: RemotePairRequestStatusResponse;
      try {
        result = await pollRemotePairRequest({
          host: entry.host!,
          port: entry.port,
          certFingerprint256: entry.certFingerprint256!,
          requestSecret: entry.secret,
          waitSeconds: MAX_PAIR_REQUEST_WAIT_S,
          knownStatus: entry.view.status === 'approved' ? 'approved' : 'pending',
          timeoutMs: MAX_PAIR_REQUEST_WAIT_S * 1000 + PAIR_REQUEST_POLL_SLACK_MS,
          signal: controller.signal,
          via: routeVia(entry.relay),
        });
      } catch (err) {
        if (entry.poll === controller) entry.poll = null;
        if (disposed || outgoingPair !== entry || !isOutgoingPairPolling(entry.view.status)) return;
        const statusCode = err instanceof RemoteGatewayHttpError ? err.statusCode : null;
        if (statusCode === 404) {
          setOutgoingPairStatus(entry, 'error', pairRequestFailureText(err, entry.view.hostName));
          return;
        }
        failures += 1;
        const retryable = statusCode === null || statusCode === 429 || statusCode >= 500;
        if (!retryable || failures >= MAX_PAIR_REQUEST_POLL_FAILURES) {
          setOutgoingPairStatus(entry, 'error', pairRequestFailureText(err, entry.view.hostName));
          return;
        }
        await sleep(PAIR_REQUEST_POLL_RETRY_MS);
        continue;
      }
      if (entry.poll === controller) entry.poll = null;
      if (disposed || outgoingPair !== entry || !isOutgoingPairPolling(entry.view.status)) return;
      failures = 0;

      const answered: PairRequestStatus = result.status;
      if (answered === 'pending') continue;
      if (answered === 'approved') {
        if (entry.view.status !== 'approved') {
          entry.view.pinExpiresAt = result.pinExpiresAt;
          setOutgoingPairStatus(entry, 'approved', null);
        }
        continue;
      }
      // `paired` is recorded by the pair-host call that made it, with the saved host id.
      if (answered === 'paired') return;
      setOutgoingPairStatus(entry, answered, null);
      return;
    }
  };

  const handleRequestPair = async (payload: RequestPairRequest): Promise<ApiResponse> => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    if (!isOutgoingPairId(payload.id)) {
      return failResponse('E_BAD_REQUEST', 'Field "id" must be a non-empty string.');
    }
    if (outgoingPair !== null && isOutgoingPairOpen(outgoingPair.view.status)) {
      return failResponse('E_CONFLICT', 'A pair request is already open. Cancel it first.');
    }

    const hostId = typeof payload.hostId === 'string' ? payload.hostId.trim() : '';
    let candidates: string[];
    let port: number;
    let hostName: string;
    let relay: RelayEndpoint | null = null;
    if (hostId.length > 0) {
      const peer = discoveredPeers.find((candidate) => candidate.hostId === hostId);
      if (peer === undefined) {
        return failResponse('E_NOT_FOUND', `Device "${hostId}" is not nearby.`);
      }
      candidates = dedupeStrings(peer.addresses).slice(0, MAX_PAIR_CANDIDATES);
      port = peer.port;
      hostName = peer.name;
    } else {
      const host = typeof payload.host === 'string' ? payload.host.trim() : '';
      if (host.length === 0) {
        return failResponse('E_BAD_REQUEST', 'Either "hostId" or "host" is required.');
      }
      relay = parseCloudflareAddress(host, allowInsecureRelay(opts.cloudflare?.env));
      candidates = [relay !== null ? '' : host];
      port = relay !== null ? 0 : (payload.port ?? DEFAULT_REMOTE_PORT);
      hostName = relay !== null ? relayHostName(relay.url) : host;
    }
    if (relay === null && !isValidPort(port, false)) {
      return failResponse('E_BAD_REQUEST', 'Port must be an integer between 1 and 65535.');
    }
    if (candidates.length === 0) {
      return failResponse('E_BAD_REQUEST', `${hostName} has no reachable address.`);
    }

    if (outgoingPair !== null) {
      releaseOutgoingPair(outgoingPair);
    }
    const entry: OutgoingPairEntry = {
      view: {
        id: payload.id,
        hostId: hostId.length > 0 ? hostId : null,
        hostName,
        address: relay !== null ? hostName : formatHostAddress(candidates[0]!, port),
        status: 'requesting',
        pinExpiresAt: null,
        error: null,
        savedHostId: null,
      },
      port,
      relay,
      host: null,
      certFingerprint256: null,
      secret: randomBytes(16).toString('hex'),
      posted: false,
      poll: null,
      clearTimer: null,
    };
    outgoingPair = entry;
    emitState();

    const totalBudgetMs = Math.min(MAX_PAIR_BUDGET_MS, opts.maxPairBudgetMs ?? MAX_PAIR_BUDGET_MS);
    const deadline = Date.now() + totalBudgetMs;
    let accepted: RemotePairRequestAccepted | null = null;
    let lastError: unknown = null;
    for (const addr of candidates) {
      if (disposed || outgoingPair !== entry || entry.view.status !== 'requesting') break;
      const remaining = deadline - Date.now();
      if (remaining <= 0) {
        lastError = new Error(`Pair request timed out after ${String(totalBudgetMs)} ms.`);
        break;
      }
      try {
        const labels = getDeviceLabels();
        accepted = await requestRemotePairing({
          host: addr,
          port,
          deviceName: labels.name,
          ...(labels.hostId !== null ? { deviceHostId: labels.hostId } : {}),
          requestSecret: entry.secret,
          ...(hostId.length > 0 ? { expectedHostId: hostId } : {}),
          timeoutMs: Math.min(pairTimeoutMs, remaining),
          via: routeVia(relay),
          onSend: (certFingerprint256) => {
            entry.host = addr;
            entry.certFingerprint256 = certFingerprint256;
            entry.posted = true;
          },
        });
        break;
      } catch (err) {
        lastError = err;
        if (isSecurityOrProtocolPairingError(err)) break;
      }
    }

    if (disposed || outgoingPair !== entry || entry.view.status !== 'requesting') {
      await withdrawOutgoingPair(entry);
      return okResponse({ ...entry.view });
    }
    if (accepted === null || entry.host === null) {
      const err = lastError ?? new Error('Failed to reach the remote host.');
      const text = pairRequestFailureText(err, entry.view.hostName);
      setOutgoingPairStatus(entry, 'error', text);
      void withdrawOutgoingPair(entry);
      return mapPairingError(err, text);
    }

    entry.view.hostId = accepted.hostId;
    entry.view.hostName = accepted.name;
    entry.view.address = entry.host.length > 0 ? formatHostAddress(entry.host, port) : entry.view.address;
    setOutgoingPairStatus(entry, 'waiting', null);
    void pollOutgoingPair(entry).catch((err: unknown) => {
      if (!disposed && outgoingPair === entry && isOutgoingPairOpen(entry.view.status)) {
        setOutgoingPairStatus(entry, 'error', pairRequestFailureText(err, entry.view.hostName));
      }
    });
    return okResponse({ ...entry.view });
  };

  const handleCancelPairRequest = async (id: string): Promise<ApiResponse> => {
    const entry = outgoingPair;
    if (entry !== null && entry.view.id === id && isOutgoingPairOpen(entry.view.status)) {
      setOutgoingPairStatus(entry, 'cancelled', null);
      await withdrawOutgoingPair(entry);
    }
    return okResponse(getState());
  };

  const handleClearPairRequest = async (id: string): Promise<ApiResponse> => {
    const entry = outgoingPair;
    if (entry !== null && entry.view.id === id) {
      const wasOpen = isOutgoingPairOpen(entry.view.status);
      if (wasOpen) entry.view.status = 'cancelled';
      outgoingPair = null;
      releaseOutgoingPair(entry);
      emitState();
      if (wasOpen) await withdrawOutgoingPair(entry);
    }
    return okResponse(getState());
  };

  const handleAddManualHost = async (payload: AddManualServerRequest): Promise<ApiResponse> => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    const name = typeof payload.name === 'string' ? payload.name.trim() : '';
    const rawUrl = typeof payload.url === 'string' ? payload.url.trim() : '';
    if (name.length === 0 || name.length > MAX_HOST_NAME_LENGTH) {
      return failResponse('E_BAD_REQUEST', 'Server name must be between 1 and 128 characters.');
    }
    if (rawUrl.length === 0) {
      return failResponse('E_BAD_REQUEST', 'Server URL is required.');
    }

    let parsed: URL;
    try {
      parsed = new URL(rawUrl);
    } catch {
      return failResponse('E_BAD_REQUEST', 'Server URL is not a valid URL.');
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return failResponse('E_BAD_REQUEST', 'Server URL must use http:// or https://.');
    }
    if (parsed.hostname.length === 0) {
      return failResponse('E_BAD_REQUEST', 'Server URL must include a hostname.');
    }
    if (parsed.username.length > 0 || parsed.password.length > 0) {
      return failResponse('E_BAD_REQUEST', 'Server URL must not embed credentials; pass "token" instead.');
    }

    const defaultPort = parsed.protocol === 'https:' ? 443 : 80;
    const port = parsed.port.length > 0 ? Number(parsed.port) : defaultPort;
    if (!isValidPort(port, false)) {
      return failResponse('E_BAD_REQUEST', 'Server URL contains an invalid port.');
    }

    const bareHost =
      parsed.hostname.startsWith('[') && parsed.hostname.endsWith(']') ? parsed.hostname.slice(1, -1) : parsed.hostname;
    const normalizedPath = parsed.pathname === '/' ? '' : parsed.pathname.replace(/\/+$/, '');
    const normalizedBaseUrl = `${parsed.protocol}//${parsed.host}${normalizedPath}`;

    const token =
      typeof payload.token === 'string' && payload.token.trim().length > 0 ? payload.token.trim() : undefined;

    const savedHost: SavedRemoteHost = {
      hostId: `mlx-serve-${randomUUID()}`,
      name,
      kind: 'mlx-serve',
      host: bareHost,
      port,
      addresses: [bareHost],
      baseUrl: normalizedBaseUrl,
      scope: 'inference',
      pqVerified: false,
      lastConnectedAt: null,
      addedAt: Date.now(),
      tokenLink: null,
    };

    await store.upsertSavedHost(savedHost, token);
    emitState();
    return okResponse(savedHost);
  };

  /**
   * Sets or clears where an mlx serve server's token lives in 1Password. A connection already up keeps the token it
   * has; the next connect reads the new link, or the token saved on this Mac when there is none.
   */
  const handleSetTokenLink = async (hostId: unknown, rawLink: unknown): Promise<ApiResponse> => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    const link = readRemoteTokenLink(rawLink);
    if (typeof hostId !== 'string' || hostId.length === 0 || link === 'invalid') {
      return failResponse('E_BAD_REQUEST', 'Name a saved server and where its token lives in 1Password.');
    }
    const saved = store.getSavedHost(hostId);
    if (saved === undefined) {
      return failResponse('E_NOT_FOUND', `Saved host "${hostId}" not found.`);
    }
    if (saved.kind !== 'mlx-serve') {
      return failResponse('E_BAD_REQUEST', 'Only an mlx serve server takes a token from 1Password.');
    }
    let set: boolean;
    try {
      set = await store.setSavedHostTokenLink(hostId, link);
    } catch (err) {
      emitState();
      return failResponse('E_INTERNAL', `Failed to save the token link: ${errorMessage(err)}`);
    }
    if (!set) return failResponse('E_NOT_FOUND', `Saved host "${hostId}" not found.`);
    stopMovedTokenRead();
    emitState();
    return okResponse(getState());
  };

  /** A server's token link, read from 1Password, what 1Password answered, and the `performance.now()` it is good until. */
  interface LinkedTokenRead {
    link: RemoteTokenLink;
    read: TokenRead;
    until: number;
  }

  /**
   * Reads the token link of `payload`'s server within what is left until `until` (`performance.now()`); past it asks
   * 1Password nothing. Null when the read was stopped: a later connect request, the manager's dispose, or the server's
   * link moved or went ({@link stopMovedTokenRead}).
   */
  const readTokenLink = async (
    payload: ConnectRemoteRequest,
    link: RemoteTokenLink,
    until: number,
  ): Promise<LinkedTokenRead | null> => {
    const call = opts.onePassword;
    if (call === undefined) return { link, read: { code: 'failed' }, until };
    const waitMs = until - performance.now();
    if (waitMs <= 0) return { link, read: { code: 'timed-out' }, until };
    const current = { payload, link, stop: new AbortController() };
    tokenRead = current;
    const read = await readLinkedToken(call, link, waitMs, current.stop.signal);
    if (tokenRead === current) tokenRead = null;
    return current.stop.signal.aborted ? null : { link, read, until };
  };

  /** Stops the token read a connect waits on once its server's link is no longer the one it reads. */
  const stopMovedTokenRead = (): void => {
    if (tokenRead === null) return;
    const link = connectTokenLink(tokenRead.payload);
    if (link === null || !sameTokenLink(link, tokenRead.link)) tokenRead.stop.abort();
  };

  /** The token link of the server a remote-engine connect names, as saved now; null for any other connect. */
  const connectTokenLink = (payload: ConnectRemoteRequest): RemoteTokenLink | null => {
    const hostId = payload.mode === 'remote-engine' && typeof payload.hostId === 'string' ? payload.hostId.trim() : '';
    const saved = hostId === '' ? undefined : store?.getSavedHost(hostId);
    return saved?.kind === 'mlx-serve' ? saved.tokenLink : null;
  };

  /**
   * The token a connect sends: the linked one as `early` read it before the connect queued, while the 2 minutes from the
   * connect's arrival last, or `'link-moved'` when the link is not the one read (the connect leaves the queue to read
   * it); the one saved on this Mac when there is no link.
   */
  const engineTokenOf = (
    savedHost: SavedRemoteHost,
    early: LinkedTokenRead | null,
  ): { ok: true; token: string | null } | { ok: false; response: ApiResponse } | 'link-moved' => {
    const link: RemoteTokenLink | null = savedHost.kind === 'mlx-serve' ? savedHost.tokenLink : null;
    if (link === null) return { ok: true, token: store?.getHostToken(savedHost.hostId) ?? null };
    if (early === null || !sameTokenLink(early.link, link)) return 'link-moved';
    const { read } = early;
    if ('token' in read && performance.now() < early.until) return { ok: true, token: read.token };
    const failure: TokenLinkFailure =
      'token' in read
        ? { code: 'E_TIMEOUT', message: TOKEN_LINK_TEXT.late, reason: 'timed-out' }
        : tokenLinkFailure(read.code);
    return {
      ok: false,
      response: {
        ok: false,
        code: failure.code,
        status: STATUS_BY_CODE[failure.code],
        message: failure.message,
        reason: failure.reason,
      },
    };
  };

  const disconnectToLocalInternal = async (): Promise<Error | null> => {
    if (store === null) return null;
    connectGeneration += 1;
    const wasRemoteControl = stopControlBridgeInternal();
    let persistError: Error | null = null;
    try {
      await stopEngineProxyInternal();
      resetActiveToLocal();
      try {
        await store.setActivePreference({ mode: 'local', hostId: null });
      } catch (err) {
        persistError = err instanceof Error ? err : new Error(errorMessage(err));
      }
    } finally {
      if (wasRemoteControl) {
        try {
          opts.restoreLocalRenderer();
        } catch {
          // Never allow renderer restore errors to skip local engine recovery.
        }
      }
      try {
        await opts.onRemoteEngineModeChange?.(false);
      } catch {
        // Best-effort local sidecar recovery.
      }
    }
    return persistError;
  };

  const handleForgetHost = async (hostId: string): Promise<ApiResponse> => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    const trimmed = typeof hostId === 'string' ? hostId.trim() : '';
    if (trimmed.length === 0) {
      return failResponse('E_BAD_REQUEST', 'Host ID is required.');
    }
    const existing = store.getSavedHost(trimmed);
    if (existing === undefined) {
      return failResponse('E_NOT_FOUND', `Saved host "${trimmed}" not found.`);
    }

    let disconnectPersistError: Error | null = null;
    if (activeHostId === trimmed && activeMode !== 'local') {
      disconnectPersistError = await disconnectToLocalInternal();
    }

    const dial = savedHostDial(trimmed);
    const relay = store.getHostRelay(trimmed);
    if (engineStart?.hostId === trimmed) engineStart.stop.abort();
    nextPairing(trimmed);
    hostForgets.set(trimmed, forgetsOf(trimmed) + 1);
    try {
      await store.removeSavedHost(trimmed);
    } catch (err) {
      emitState();
      return failResponse('E_INTERNAL', `Failed to persist host removal: ${errorMessage(err)}`);
    }
    remoteDialer.forget(trimmed);
    // Not awaited: the host can be away. It then keeps its row for this device until the next pairing replaces it.
    if (dial !== null) {
      void unpairFromRemoteHost({ ...dial, via: routeVia(relay), timeoutMs: pairTimeoutMs }).catch(() => {});
    }
    stopMovedTokenRead();
    emitState();
    if (disconnectPersistError !== null) {
      return failResponse(
        'E_INTERNAL',
        `Host removed, but failed to persist active preference: ${disconnectPersistError.message}`,
      );
    }
    return okResponse(getState());
  };

  const handleConnect = async (
    payload: ConnectRemoteRequest,
    early: LinkedTokenRead | null,
  ): Promise<ApiResponse | 'link-moved'> => {
    if (store === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }
    if (!isValidActiveMode(payload.mode)) {
      return failResponse('E_BAD_REQUEST', 'Connection mode must be "local", "remote-engine", or "remote-control".');
    }

    if (payload.mode === 'local') {
      const persistError = await disconnectToLocalInternal();
      emitState();
      if (persistError !== null) {
        return failResponse(
          'E_INTERNAL',
          `Returned to local mode, but failed to persist active preference: ${persistError.message}`,
        );
      }
      return okResponse(getState());
    }

    const hostId = typeof payload.hostId === 'string' ? payload.hostId.trim() : '';
    if (hostId.length === 0) {
      return failResponse('E_BAD_REQUEST', 'Field "hostId" is required for remote connections.');
    }

    const savedHost = store.getSavedHost(hostId);
    if (savedHost === undefined) {
      return failResponse('E_NOT_FOUND', `Saved host "${hostId}" not found.`);
    }

    if (payload.mode === 'remote-engine') {
      const engineToken = engineTokenOf(savedHost, early);
      if (engineToken === 'link-moved') return engineToken;
      const gen = ++connectGeneration;
      if (!engineToken.ok) return engineToken.response;
      const res = await startRemoteEngineForHost(savedHost, engineToken.token, gen, true, false);
      if (!res.ok) {
        return failResponse(res.code, res.message, res.engineOff);
      }
      return okResponse(getState());
    }

    // Mode 1: remote-control
    const token = store.getHostToken(hostId);
    if (
      savedHost.kind !== 'portato' ||
      savedHost.scope !== 'control' ||
      typeof savedHost.certFingerprint256 !== 'string' ||
      savedHost.certFingerprint256.length === 0
    ) {
      return failResponse('E_FORBIDDEN', 'Remote Control requires a paired Portato host with control scope.');
    }
    if (token === null || token.length === 0) {
      return failResponse('E_FORBIDDEN', 'Saved device token is missing; please pair again.');
    }

    const gen = ++connectGeneration;
    const statusBox: { latest: RemoteControlBridgeStatusUpdate | null } = { latest: null };
    const paths: ControlPaths = { dialed: null, connected: null };

    const bridge = createRemoteControlBridge({
      host: savedHost.host,
      port: savedHost.port,
      certFingerprint256: savedHost.certFingerprint256,
      deviceToken: token,
      rendererPort: null,
      handleLocalRemoteCall: handleLocalRemoteApiCall,
      initialLocalRemoteState: getState(),
      ...(opts.reconnectBaseMs !== undefined ? { reconnectBaseMs: opts.reconnectBaseMs } : {}),
      ...(opts.reconnectMaxMs !== undefined ? { reconnectMaxMs: opts.reconnectMaxMs } : {}),
      connectTimeoutMs: pairTimeoutMs,
      ...(opts.wsOptions !== undefined ? { wsOptions: opts.wsOptions } : {}),
      getDeviceLabels,
      getDeviceToken: () => store?.getHostToken(savedHost.hostId) ?? null,
      getRoute: () =>
        routeFor(
          savedHost.hostId,
          () => controlBridge === bridge,
          (path) => {
            paths.dialed = path;
          },
        ),
      onStatus: (update) => {
        statusBox.latest = update;
        if (update.status === 'connected') paths.connected = paths.dialed;
        if (controlBridge !== bridge || disposed) return;
        activeStatus = update.status;
        activePqGroup = update.pqGroup;
        activeError = update.error;
        emitState();
      },
      onReconnected: () => {
        if (disposed || controlBridge !== bridge || activeMode !== 'remote-control') return;
        opts.attachRemoteControlRenderer(createRemoteControlConnector(bridge));
        refreshSavedHostName(savedHost.hostId);
      },
    });

    try {
      await bridge.start();
    } catch (err) {
      bridge.stop();
      return mapControlConnectError(err);
    }

    if (disposed || gen !== connectGeneration) {
      bridge.stop();
      return failResponse('E_CONFLICT', 'Connection request was superseded.');
    }

    // Best-effort lastConnectedAt bookkeeping: never fail a live connection over a timestamp write.
    try {
      const latestSaved = store.getSavedHost(savedHost.hostId) ?? savedHost;
      await store.upsertSavedHost({ ...latestSaved, lastConnectedAt: Date.now() });
    } catch {
      // Best-effort bookkeeping only.
    }

    // Persist active preference before tearing down any currently working session so a disk
    // write error leaves the previous session untouched.
    try {
      await store.setActivePreference({ mode: 'remote-control', hostId: savedHost.hostId });
    } catch (err) {
      bridge.stop();
      return failResponse('E_INTERNAL', errorMessage(err));
    }

    if (disposed || gen !== connectGeneration) {
      bridge.stop();
      return failResponse('E_CONFLICT', 'Connection request was superseded.');
    }

    // Tear down any previous remote session cleanly before attaching the new bridge.
    stopControlBridgeInternal();
    await stopEngineProxyInternal();

    controlBridge = bridge;
    controlPaths = paths;

    const finalStatus = statusBox.latest;
    activeMode = 'remote-control';
    activeStatus = finalStatus?.status ?? 'connected';
    activeHostId = savedHost.hostId;
    activeHostName = savedHost.name;
    activeHostAddress = savedHostAddress(savedHost);
    activePqGroup = finalStatus?.pqGroup ?? PQ_TLS_GROUP;
    activeError = finalStatus?.error ?? null;
    activeLocalProxyUrl = null;
    activeEngineOff = null;

    const nextState = getState();
    bridge.pushLocalRemoteState(nextState);
    opts.attachRemoteControlRenderer(createRemoteControlConnector(bridge));
    emitState();
    refreshSavedHostName(savedHost.hostId);
    scheduleControlRefresh(bridge, savedHost.hostId);
    return okResponse(nextState);
  };

  /**
   * Starts the engine of the Portato host a `connect` names and waits until it serves; null to go on and connect. It
   * waits outside the connect queue, as a token read does, so a later connect, a Forget and a quit end the wait.
   */
  const startHostEngine = async (payload: ConnectRemoteRequest, request: number): Promise<ApiResponse | null> => {
    const hostId = typeof payload.hostId === 'string' ? payload.hostId.trim() : '';
    const saved = store?.getSavedHost(hostId);
    if (payload.startEngine !== true || payload.mode !== 'remote-engine' || (saved && saved.kind !== 'portato')) {
      return failResponse('E_BAD_REQUEST', 'Field "startEngine" is for a Remote Engine connect to a Portato device.');
    }
    // `handleConnect` answers for a host that is missing or has no token.
    if (saved === undefined || savedHostDial(hostId) === null) return null;

    const stop = new AbortController();
    engineStart = { hostId, stop };
    const superseded = (): boolean => disposed || request !== connectRequests || stop.signal.aborted;
    const supersededAnswer = (): ApiResponse => failResponse('E_CONFLICT', 'Connection request was superseded.');
    const off = (reason: RemoteEngineOffReason): ApiResponse =>
      failResponse('E_UNAVAILABLE', engineOffMessage(reason, savedHostName(hostId)), reason);
    try {
      const before = await pingForEngine(hostId);
      if (superseded()) return supersededAnswer();
      if (before !== null && 'refused' in before) return before.refused;
      if (before?.running === true) return null;

      const started = await callManagedHost(hostId, { method: 'POST', path: 'engine/start' }, stop.signal);
      if (superseded()) return supersededAnswer();
      if (!started.ok) {
        if (started.reason === 'host-uses-remote-engine') return off('host-uses-remote-engine');
        // A start whose answer was lost may still have been made: the pings below tell.
        if (started.reason !== 'outcome-unknown') return started;
      }

      const startedAt = performance.now();
      let reason: RemoteEngineOffReason = 'engine-starting';
      let sawStarting = false;
      for (;;) {
        await sleep(ENGINE_START_POLL_MS, stop.signal);
        if (superseded()) return supersededAnswer();
        if (store?.getSavedHost(hostId) === undefined) {
          return failResponse('E_NOT_FOUND', `Saved host "${hostId}" not found.`);
        }
        const now = await pingForEngine(hostId);
        if (superseded()) return supersededAnswer();
        if (now !== null && 'refused' in now) return now.refused;
        if (now?.running === true) return null;
        const waited = performance.now() - startedAt;
        if (now !== null) {
          reason = now.reason;
          if (reason === 'engine-starting') sawStarting = true;
          else if (sawStarting || (reason !== 'engine-stopped' && waited >= ENGINE_START_SETTLE_MS)) return off(reason);
        }
        if (waited >= ENGINE_START_WAIT_MS) return off(reason);
      }
    } finally {
      if (engineStart?.stop === stop) engineStart = null;
    }
  };

  /** What a ping says of a host's engine; null when no answer came, which a wait may outlast. */
  const pingForEngine = async (
    hostId: string,
  ): Promise<{ running: boolean; reason: RemoteEngineOffReason } | { refused: ApiResponse } | null> => {
    const dial = savedHostDial(hostId);
    if (dial === null) return null;
    try {
      const reply = await pingRemoteHost({ ...dial, timeoutMs: pairTimeoutMs });
      return { running: reply.engineRunning, reason: engineOffReason(reply.engine) };
    } catch (err) {
      return err instanceof RemoteGatewayHttpError && err.statusCode === 401
        ? { refused: notPaired(savedHostName(hostId)) }
        : null;
    }
  };

  /**
   * A connect, in arrival order. A server whose token is linked has it read from 1Password outside the connect queue,
   * again whenever the link moved meanwhile, all within one 2-minute wait from arrival, so a wait for Touch ID holds no
   * Forget or other connect behind it; a connect request that arrives meanwhile supersedes this one, which then sends
   * the server nothing. A read nobody waits for any more is stopped, so the helper reads no item for it.
   */
  const handleConnectRequest = async (payload: ConnectRemoteRequest): Promise<ApiResponse> => {
    const request = ++connectRequests;
    tokenRead?.stop.abort();
    engineStart?.stop.abort();
    if (payload.startEngine !== undefined) {
      const refused = await startHostEngine(payload, request);
      if (refused !== null) return refused;
    }
    const until = performance.now() + TOKEN_LINK_WAIT_MS;
    let early: LinkedTokenRead | null = null;
    for (;;) {
      const link = connectTokenLink(payload);
      if (link !== null && (early === null || !sameTokenLink(early.link, link))) {
        early = await readTokenLink(payload, link, until);
        if (disposed || request !== connectRequests) {
          return failResponse('E_CONFLICT', 'Connection request was superseded.');
        }
        continue;
      }
      const read = early;
      const answer = await enqueueConnectOp(async () => {
        if ((read !== null || payload.startEngine !== undefined) && (disposed || request !== connectRequests)) {
          return failResponse('E_CONFLICT', 'Connection request was superseded.');
        }
        return handleConnect(payload, read);
      });
      if (answer !== 'link-moved') return answer;
    }
  };

  const handleAction = async (request: RemoteActionRequest): Promise<ApiResponse> => {
    if (disposed) {
      return failResponse('E_UNAVAILABLE', 'Remote manager has been disposed.');
    }
    if (!initialized || store === null || identity === null) {
      return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    }

    try {
      switch (request.action) {
        case 'get-state':
          return okResponse(getState());

        case 'discover':
          mdnsBrowser?.refresh();
          return okResponse(getState());

        case 'update-host':
          return await enqueueHostOp(() => handleUpdateHost(request.payload));

        case 'start-pairing':
          return await enqueueHostOp(() => handleStartPairing(request.payload));

        case 'cancel-pairing':
          return await enqueueHostOp(async () => handleCancelPairing());

        case 'approve-pair-request':
          return await enqueueHostOp(async () => handleApprovePairRequest(request.id, request.scope));

        case 'deny-pair-request':
          return await enqueueHostOp(async () => handleDenyPairRequest(request.id));

        case 'request-pair':
          return await handleRequestPair(request.payload);

        case 'cancel-pair-request':
          return await handleCancelPairRequest(request.id);

        case 'clear-pair-request':
          return await handleClearPairRequest(request.id);

        case 'revoke-device':
          return await enqueueHostOp(() => handleRevokeDevice(request.deviceId));

        case 'pair-host':
          return await handlePairHost(request.payload);

        case 'add-manual-host':
          return await handleAddManualHost(request.payload);

        case 'forget-host':
          return await enqueueConnectOp(() => handleForgetHost(request.hostId));

        case 'set-token-link':
          return await handleSetTokenLink(request.hostId, request.link);

        case 'connect':
          return await handleConnectRequest(request.payload);

        case 'host-api': {
          const parsed = parseManageRequest(request.method, request.path, 'body' in request ? request.body : undefined);
          if (parsed === null || typeof request.hostId !== 'string') {
            return failResponse('E_BAD_REQUEST', 'This call cannot be sent to a paired device.');
          }
          return await callManagedHost(request.hostId, parsed);
        }

        case 'remote-engine-live': {
          if (activeMode !== 'remote-engine') {
            return failResponse('E_CONFLICT', 'Remote engine is not active.');
          }
          if (request.hostId !== undefined && request.hostId !== activeHostId) {
            return failResponse('E_CONFLICT', 'Active remote host changed.');
          }
          const proxy = engineProxy;
          const expectedHostId = activeHostId;
          if (proxy !== null) {
            const live = await proxy.fetchEngineLive();
            if (
              disposed ||
              activeMode !== 'remote-engine' ||
              engineProxy !== proxy ||
              activeHostId !== expectedHostId
            ) {
              return failResponse('E_CONFLICT', 'Active remote host changed.');
            }
            return okResponse(live);
          }
          return okResponse({
            now: Date.now(),
            status: activeStatus === 'connecting' ? 'starting' : 'unresponsive',
            supervisor: null,
            processes: [],
          });
        }

        case 'remote-engine-series': {
          if (activeMode !== 'remote-engine') {
            return failResponse('E_CONFLICT', 'Remote engine is not active.');
          }
          if (request.hostId !== undefined && request.hostId !== activeHostId) {
            return failResponse('E_CONFLICT', 'Active remote host changed.');
          }
          const { from, to, bucketMs } = request;
          if (
            typeof from !== 'number' ||
            typeof to !== 'number' ||
            typeof bucketMs !== 'number' ||
            !Number.isSafeInteger(from) ||
            !Number.isSafeInteger(to) ||
            !Number.isSafeInteger(bucketMs) ||
            from < 0 ||
            to < 0 ||
            bucketMs < 1 ||
            from > to ||
            (to - from) / bucketMs > MAX_ENGINE_SERIES_BUCKETS
          ) {
            return failResponse(
              'E_BAD_REQUEST',
              'Fields "from", "to", and "bucketMs" must be valid integers within the 2000-bucket limit.',
            );
          }
          const proxy = engineProxy;
          const expectedHostId = activeHostId;
          if (proxy !== null) {
            try {
              const series = await proxy.fetchEngineSeries({ from, to, bucketMs });
              if (
                disposed ||
                activeMode !== 'remote-engine' ||
                engineProxy !== proxy ||
                activeHostId !== expectedHostId
              ) {
                return failResponse('E_CONFLICT', 'Active remote host changed.');
              }
              return okResponse(series);
            } catch (err) {
              if (
                disposed ||
                activeMode !== 'remote-engine' ||
                engineProxy !== proxy ||
                activeHostId !== expectedHostId
              ) {
                return failResponse('E_CONFLICT', 'Active remote host changed.');
              }
              return failResponse('E_UNAVAILABLE', errorMessage(err));
            }
          }
          return okResponse({
            range: { from, to },
            bucketMs,
            points: [],
            procs: [],
            loads: [],
            sched: [],
          });
        }

        case 'cloudflare-set-up':
        case 'cloudflare-set-up-token':
        case 'cloudflare-sign-in':
        case 'cloudflare-retry':
        case 'cloudflare-pick-account':
        case 'cloudflare-cancel':
        case 'cloudflare-turn-off':
        case 'cloudflare-address':
          return await handleCloudflareAction(request);

        default:
          return failResponse('E_BAD_REQUEST', 'Unknown remote action.');
      }
    } catch (err) {
      return failResponse('E_INTERNAL', errorMessage(err));
    }
  };

  const handleCloudflareAction = async (
    request: Extract<RemoteActionRequest, { action: `cloudflare-${string}` }>,
  ): Promise<ApiResponse> => {
    const relay = cloudflare;
    if (relay === null) return failResponse('E_UNAVAILABLE', 'Remote manager is not initialized.');
    if (request.action === 'cloudflare-address') {
      const address = relay.getAddress();
      return address === null
        ? failResponse('E_NOT_FOUND', `Cloudflare is not set up on this ${deviceKindNoun(deviceKind)}.`)
        : okResponse({ address });
    }
    try {
      switch (request.action) {
        case 'cloudflare-set-up':
          await relay.setUp();
          break;
        case 'cloudflare-sign-in':
          await relay.signIn();
          break;
        case 'cloudflare-set-up-token':
          await relay.setUpWithToken(request.token);
          break;
        case 'cloudflare-retry':
          await relay.retry();
          break;
        case 'cloudflare-pick-account':
          await relay.pickAccount(request.accountId);
          break;
        case 'cloudflare-cancel':
          relay.cancel();
          break;
        case 'cloudflare-turn-off':
          await relay.turnOff();
          break;
      }
    } catch (err) {
      emitState();
      return failResponse('E_BAD_REQUEST', errorMessage(err));
    }
    emitState();
    return okResponse(getState());
  };

  const handleLocalRemoteApiCall = async (call: ApiCall): Promise<ApiResponse> => {
    return await dispatchLocalRemoteCall(call, handleAction);
  };

  // -------------------------------------------------------------------------
  // Public Lifecycle
  // -------------------------------------------------------------------------

  return {
    push: pushSender,

    init(): Promise<RemoteState> {
      if (disposed) {
        return Promise.reject(new Error('Remote manager has been disposed'));
      }
      if (initPromise !== null) {
        return initPromise;
      }
      if (initialized) {
        return Promise.resolve(getState());
      }

      let promise: Promise<RemoteState> | null = null;
      promise = (async () => {
        try {
          const hadConfigFile = await fileExists(join(opts.remoteDir, 'config.json'));

          const loadedIdentity = await loadOrCreateHostIdentity(opts.remoteDir, localDeviceName);
          const loadedStore = await openRemoteStore({
            dir: opts.remoteDir,
            secretBox: opts.secretBox,
            ...(opts.pairingTtlMs !== undefined ? { pairingTtlMs: opts.pairingTtlMs } : {}),
            ...(opts.pairRequestTtlMs !== undefined ? { pairRequestTtlMs: opts.pairRequestTtlMs } : {}),
            ...(opts.writePrivateFile !== undefined ? { writePrivateFile: opts.writePrivateFile } : {}),
          });

          identity = loadedIdentity;
          store = loadedStore;
          if (disposed) {
            return getState();
          }
          const hostIdentity = loadedIdentity;
          cloudflare = createCloudflareRelay({
            store: loadedStore,
            hostId: () => hostIdentity.hostId,
            sharingOn: () => hostRunning && getEffectiveHostMode() !== 'off',
            acceptConnection: (stream, meta) => {
              if (gateway === null) stream.destroy();
              else gateway.acceptConnection(stream, meta);
            },
            openExternal:
              opts.openExternal ??
              (() => Promise.reject(new Error('This build cannot open the browser for Cloudflare sign-in.'))),
            clientId: opts.cloudflareClientId ?? null,
            ...(opts.focusApp !== undefined ? { focusApp: opts.focusApp } : {}),
            onChange: () => emitState(),
            deviceKind,
            ...(opts.relayConnectSocket !== undefined ? { connectSocket: opts.relayConnectSocket } : {}),
            ...opts.cloudflare,
          });
          initialized = true;
          unsubscribePairRequests = loadedStore.subscribePairRequests(handlePairRequestsChange);

          if (!hadConfigFile && opts.deviceName !== undefined && opts.deviceName.trim().length > 0) {
            try {
              await store.updateHostConfig({ hostName: localDeviceName });
            } catch {
              // Best-effort initial host name write; store is already loaded in memory.
            }
          }

          if (disposed) {
            return getState();
          }

          // Start mDNS discovery browser (best-effort so restricted machines still work).
          const browser = new MdnsBrowser({
            selfHostId: identity.hostId,
            ...(opts.mdnsSocketFactory !== undefined ? { socketFactory: opts.mdnsSocketFactory } : {}),
            ...(opts.mdnsQueryIntervalMs !== undefined ? { queryIntervalMs: opts.mdnsQueryIntervalMs } : {}),
            ...(opts.mdnsSweepIntervalMs !== undefined ? { sweepIntervalMs: opts.mdnsSweepIntervalMs } : {}),
          });
          browser.on('change', (peers) => {
            void enqueueDiscoveryOp(() => handleDiscoveredPeersChange(peers));
          });
          try {
            await browser.start();
            if (disposed) {
              await browser.stop().catch(() => {});
            } else {
              mdnsBrowser = browser;
              discovering = true;
            }
          } catch {
            await browser.stop().catch(() => {});
            mdnsBrowser = null;
            discovering = false;
          }

          if (disposed) {
            return getState();
          }

          // Resume host sharing if enabled in persisted config.
          if (store.getHostConfig().mode !== 'off') {
            try {
              await startHostGateway();
            } catch (err) {
              hostRunning = false;
              hostError = errorMessage(err);
            }
          }

          if (disposed) {
            return getState();
          }

          // Auto-resume ONLY Mode 2 (remote-engine) on boot — never auto-enter
          // Mode 1 (remote-control) so an unreachable host never traps boot. A server whose
          // token comes from 1Password is not resumed: reading it may ask for Touch ID at app start.
          const pref = store.getActivePreference();
          if (pref.mode === 'remote-engine' && pref.hostId !== null) {
            const savedHost = store.getSavedHost(pref.hostId);
            if (savedHost !== undefined && savedHost.tokenLink === null) {
              const token = store.getHostToken(savedHost.hostId);
              const gen = ++connectGeneration;
              const fallbackAddress =
                savedHost.kind === 'mlx-serve'
                  ? (savedHost.baseUrl ?? formatHostAddress(savedHost.host, savedHost.port))
                  : savedHostAddress(savedHost);
              try {
                const res = await startRemoteEngineForHost(savedHost, token, gen, false, true);
                if (!res.ok && !disposed && gen === connectGeneration) {
                  showResumeFailure(savedHost, fallbackAddress, res.message, res.engineOff ?? null);
                }
              } catch (err) {
                if (!disposed && gen === connectGeneration) {
                  showResumeFailure(savedHost, fallbackAddress, errorMessage(err), null);
                }
              }
            }
          }

          const snapshot = getState();
          emitState();
          return snapshot;
        } finally {
          if (initPromise === promise) {
            initPromise = null;
          }
        }
      })();

      initPromise = promise;
      return promise;
    },

    getState,

    handleAction,

    handleLocalRemoteApiCall,

    getRemoteEngineSnapshot(): RemoteEngineSnapshot | null {
      if (activeMode !== 'remote-engine') {
        return null;
      }
      if (engineProxy !== null) {
        const snap = engineProxy.getSnapshot();
        return {
          active: true,
          hostId: activeHostId,
          hostName: activeHostName,
          hostAddress: activeHostAddress,
          ...snap,
        };
      }
      return {
        active: true,
        hostId: activeHostId,
        hostName: activeHostName,
        hostAddress: activeHostAddress,
        localUrl: activeLocalProxyUrl,
        localToken: null,
        status: activeStatus,
        pqGroup: activePqGroup,
        modelsCount: 0,
        error: activeError,
        engineOff: activeEngineOff,
      };
    },

    attachRemoteControlPort(port: RpcPort): boolean {
      if (disposed || controlBridge === null || activeMode !== 'remote-control') {
        return false;
      }
      controlBridge.attachRendererPort(port);
      controlBridge.pushLocalRemoteState(getState());
      return true;
    },

    refreshNetwork(): void {
      if (disposed || !initialized) return;
      if (mdnsAdvertiser !== null) {
        mdnsAdvertiser.update({});
      }
      if (mdnsBrowser !== null) {
        mdnsBrowser.refresh();
      }
      emitState();
    },

    beginQuit(): void {
      cloudflare?.beginQuit();
    },

    dispose(): Promise<void> {
      if (disposePromise !== null) return disposePromise;
      disposed = true;
      connectGeneration += 1;
      tokenRead?.stop.abort();
      engineStart?.stop.abort();
      clearPairingTimer();
      if (pairRequestTimer !== null) {
        clearTimeout(pairRequestTimer);
        pairRequestTimer = null;
      }
      unsubscribePairRequests?.();
      unsubscribePairRequests = null;
      const pushesEnded = pushSender.dispose();
      if (outgoingPair !== null) {
        releaseOutgoingPair(outgoingPair);
      }

      const cloudflareDrained = cloudflare?.dispose();
      disposePromise = (async () => {
        stopControlBridgeInternal();
        await stopEngineProxyInternal();
        remoteDialer.close();
        await stopMdnsAdvertiser();
        closeHostTelemetryPort();

        const browser = mdnsBrowser;
        mdnsBrowser = null;
        discovering = false;
        if (browser !== null) {
          await browser.stop().catch(() => {});
        }

        const gw = gateway;
        gateway = null;
        hostRunning = false;
        if (gw !== null) {
          await gw.stop().catch(() => {});
        }
        closeHostTelemetryPort();

        notifyHostSharingChange(false);

        await pushesEnded;
        if (store !== null) {
          await store.flush().catch(() => {});
        }
        await cloudflareDrained;
      })();

      return disposePromise;
    },
  };
}
