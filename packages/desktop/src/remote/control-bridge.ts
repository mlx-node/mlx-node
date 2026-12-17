/**
 * Mode 1 (Remote Control) MessagePort <-> Post-Quantum WSS bridge.
 *
 * Runs inside Electron MAIN on the client machine (e.g. MacBook Air) when the
 * user connects to a paired Mac Studio in Remote Control mode.
 *
 * Bridges MAIN's end of the renderer's `RpcPort` to Mac Studio's
 * `wss://<host>:<port>/remote/rpc` over PQ TLS 1.3 (`X25519MLKEM768` + pinned
 * leaf certificate SHA-256 fingerprint + paired device bearer token):
 *
 * 1. Local `/api/remote/*` calls (except `/api/remote/fs`) are intercepted and
 *    answered locally via `handleLocalRemoteCall` — NEVER sent to Mac Studio —
 *    so the host switcher and "Back to This Mac" work even when offline.
 * 2. `/api/remote/fs` IS forwarded to Mac Studio so the client can browse the
 *    remote host's filesystem. `/api/onepassword*` is refused here with 403 and
 *    never forwarded: its calls carry this Mac's 1Password account ids.
 * 3. Inbound `{ kind: 'live', event: { type: 'remote', ... } }` events from
 *    Mac Studio are suppressed; local `RemoteState` updates are injected into
 *    every active renderer `watch` (`topic: 'live'`) stream via
 *    `pushLocalRemoteState` and replayed when new watches open.
 * 4. Unexpected WebSocket drops never close `rendererPort`: in-flight `GET`
 *    calls and never-forwarded calls fail fast with `503 E_UNAVAILABLE`,
 *    already-sent non-`GET` calls fail fast with `504 E_TIMEOUT` (uncertain
 *    outcome), and exponential backoff reconnects automatically.
 *
 * Strictly native-addon-free and type-only with respect to `@mlx-node/dashboard`.
 */

import type {
  ApiCall,
  ApiResponse,
  RemoteConnectionStatus,
  RemoteState,
  RpcPort,
  RpcReply,
  RpcRequest,
} from '@mlx-node/dashboard';

import { dialVerifiedPqTls, hostHeaderFor, type RemoteRoute } from './dial.js';
import { deviceAuthHeaders, type DeviceLabels } from './gateway.js';
import { connectWebSocket, createWsRpcPort, type RemoteWebSocket, type WsOptions } from './ws.js';

export interface RemoteControlBridgeStatusUpdate {
  status: RemoteConnectionStatus;
  pqGroup: string | null;
  error: string | null;
}

export interface RemoteControlBridgeOptions {
  host: string;
  port: number;
  certFingerprint256: string;
  deviceToken: string;
  rendererPort?: RpcPort | null;
  handleLocalRemoteCall: (call: ApiCall) => Promise<ApiResponse>;
  initialLocalRemoteState?: RemoteState;
  /** Initial reconnect delay in ms. Defaults to `1_000`. */
  reconnectBaseMs?: number;
  /** Maximum exponential backoff delay in ms. Defaults to `15_000`. */
  reconnectMaxMs?: number;
  /** WebSocket connect/upgrade timeout in ms. */
  connectTimeoutMs?: number;
  wsOptions?: WsOptions;
  onStatus?: (status: RemoteControlBridgeStatusUpdate) => void;
  onReconnected?: () => void;
  /** Read for every connect and reconnect. */
  getDeviceLabels?: () => DeviceLabels;
  /** Read for every connect and reconnect: a new pairing ends `deviceToken`. */
  getDeviceToken?: () => string | null;
  /** Read for every connect and reconnect; without it every connection is direct. */
  getRoute?: () => RemoteRoute | null;
}

export interface RemoteControlBridge {
  start(): Promise<void>;
  reconnectNow(): void;
  updateAddress(host: string, port: number): void;
  pushLocalRemoteState(state: RemoteState): void;
  attachRendererPort(port: RpcPort): () => void;
  stop(): void;
}

const DEFAULT_RECONNECT_BASE_MS = 1_000;
const DEFAULT_RECONNECT_MAX_MS = 15_000;
const REMOTE_RPC_PATH = '/remote/rpc';

const DISCONNECTED_RESPONSE: ApiResponse = {
  ok: false,
  code: 'E_UNAVAILABLE',
  status: 503,
  message: 'Disconnected from remote host.',
};

const INTERRUPTED_MUTATION_RESPONSE: ApiResponse = {
  ok: false,
  code: 'E_TIMEOUT',
  status: 504,
  message: 'Connection interrupted while this request was in flight. Check whether it already ran before retrying.',
};

const SWITCHED_HOSTS_MUTATION_RESPONSE: ApiResponse = {
  ok: false,
  code: 'E_TIMEOUT',
  status: 504,
  message: 'Switched hosts while this request was in flight. Check whether it already ran before retrying.',
};

interface SubscriptionRecord {
  remoteId: number;
  request: RpcRequest;
  isLiveWatch: boolean;
}

interface PortState {
  port: RpcPort;
  epoch: number;
  detachListener: () => void;
  detachAttachment: () => void;
  retired: boolean;
  closed: boolean;
  closeWhenDrained: boolean;
  inFlightLocalCalls: number;
  localCalls: Set<number>;
  remoteCallIds: Map<number, number>;
  subscriptions: Map<number, SubscriptionRecord>;
  liveWatchLocalIds: Set<number>;
}

interface RemoteCallEntry {
  portState: PortState;
  epoch: number;
  localId: number;
  method: string;
}

interface RemoteSubscriptionEntry {
  portState: PortState;
  epoch: number;
  localId: number;
  isLiveWatch: boolean;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

const DEFAULT_CONNECT_TIMEOUT_MS = 15_000;

function validateHostAndPort(host: string, port: number, relayOnlyAllowed: boolean): void {
  if (relayOnlyAllowed && host === '' && port === 0) return;
  if (typeof host !== 'string' || host.trim().length === 0) {
    throw new Error('Remote host must be a non-empty string');
  }
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new RangeError(`Remote port must be an integer between 1 and 65535, got ${String(port)}`);
  }
}

function isLocalRemotePath(callPath: string): boolean {
  let pathname: string;
  try {
    pathname = new URL(callPath, 'http://localhost').pathname;
  } catch {
    return false;
  }
  if (!pathname.startsWith('/api/remote/')) return false;
  // Remote folder browsing MUST reach Mac Studio.
  if (pathname === '/api/remote/fs' || pathname === '/api/remote/fs/') return false;
  return true;
}

/** `/api/onepassword*`, split as the host's remote scope splits it. */
function isOnePasswordPath(callPath: string): boolean {
  let pathname: string;
  try {
    pathname = new URL(callPath, 'http://localhost').pathname;
  } catch {
    return false;
  }
  const segments = pathname.split('/').filter((segment) => segment.length > 0);
  return segments[0] === 'api' && segments[1] === 'onepassword';
}

const ONEPASSWORD_REFUSED: ApiResponse = {
  ok: false,
  code: 'E_FORBIDDEN',
  status: 403,
  message: '1Password can only be set up on the Mac you are using.',
};

/** Local structural validator matching `@mlx-node/dashboard`'s `isRpcRequest` (keeps MAIN addon-free). */
function isRpcRequestMessage(value: unknown): value is RpcRequest {
  if (typeof value !== 'object' || value === null) return false;
  const msg = value as {
    kind?: unknown;
    id?: unknown;
    call?: unknown;
    jobId?: unknown;
    topic?: unknown;
    scope?: unknown;
    conversationId?: unknown;
  };
  if (typeof msg.id !== 'number') return false;
  switch (msg.kind) {
    case 'call':
      return (
        typeof msg.call === 'object' &&
        msg.call !== null &&
        typeof (msg.call as { method?: unknown }).method === 'string' &&
        typeof (msg.call as { path?: unknown }).path === 'string'
      );
    case 'cancel':
      return true;
    case 'subscribe':
      return typeof msg.jobId === 'string';
    case 'watch':
      return msg.topic === 'live';
    case 'chat':
      return (
        msg.scope === 'host' ||
        (msg.scope === 'conversation' && typeof msg.conversationId === 'string' && msg.conversationId !== '')
      );
    case 'systemone':
      return typeof msg.jobId === 'string' && msg.jobId !== '';
    case 'images':
    case 'unsubscribe':
      return true;
    default:
      return false;
  }
}

/** Local structural validator matching `@mlx-node/dashboard`'s `isRpcReply`. */
function isRpcReplyMessage(value: unknown): value is RpcReply {
  if (typeof value !== 'object' || value === null) return false;
  const msg = value as { kind?: unknown; id?: unknown; response?: unknown; event?: unknown };
  if (typeof msg.id !== 'number') return false;
  switch (msg.kind) {
    case 'response':
      return typeof msg.response === 'object' && msg.response !== null;
    case 'event':
    case 'live':
    case 'chat':
    case 'systemone':
    case 'images':
      return typeof msg.event === 'object' && msg.event !== null;
    default:
      return false;
  }
}

function isRemoteLiveEvent(event: unknown): boolean {
  return typeof event === 'object' && event !== null && (event as { type?: unknown }).type === 'remote';
}

function safePost(port: RpcPort, message: unknown): void {
  try {
    port.postMessage(message);
  } catch {
    // Peer closed or rejected structured clone; nothing further to deliver.
  }
}

function safeClosePort(port: RpcPort): void {
  try {
    port.close();
  } catch {
    // Already closed.
  }
}

function makeInternalFailure(err: unknown): ApiResponse {
  return {
    ok: false,
    code: 'E_INTERNAL',
    status: 500,
    message: errorMessage(err),
  };
}

export function createRemoteControlBridge(opts: RemoteControlBridgeOptions): RemoteControlBridge {
  validateHostAndPort(opts.host, opts.port, opts.getRoute !== undefined);
  const reconnectBaseMs = opts.reconnectBaseMs ?? DEFAULT_RECONNECT_BASE_MS;
  const reconnectMaxMs = opts.reconnectMaxMs ?? DEFAULT_RECONNECT_MAX_MS;
  if (!Number.isFinite(reconnectBaseMs) || reconnectBaseMs < 0) {
    throw new RangeError('reconnectBaseMs must be a non-negative number');
  }
  if (!Number.isFinite(reconnectMaxMs) || reconnectMaxMs < reconnectBaseMs) {
    throw new RangeError('reconnectMaxMs must be >= reconnectBaseMs');
  }

  let currentHost = opts.host;
  let currentPort = opts.port;

  let stopped = false;
  let hasConnectedOnce = false;
  let connectAttemptId = 0;
  let reconnectAttempt = 0;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let initialStartPromise: Promise<void> | null = null;

  let remoteWs: RemoteWebSocket | null = null;
  let remotePort: RpcPort | null = null;
  let detachRemotePort: (() => void) | null = null;

  let latestLocalRemoteState: RemoteState | null = opts.initialLocalRemoteState ?? null;
  let activePortState: PortState | null = null;
  let portGeneration = 0;
  let nextRemoteId = 1;

  const remoteCallsByRemoteId = new Map<number, RemoteCallEntry>();
  const remoteSubsByRemoteId = new Map<number, RemoteSubscriptionEntry>();

  const emitStatus = (update: RemoteControlBridgeStatusUpdate): void => {
    try {
      opts.onStatus?.(update);
    } catch {
      // Never let a caller status listener break transport dispatch.
    }
  };

  const isRemoteOpen = (): boolean => remoteWs !== null && remoteWs.readyState === 'open' && remotePort !== null;

  const sendToRemote = (request: RpcRequest): boolean => {
    if (!isRemoteOpen() || remotePort === null) return false;
    try {
      remotePort.postMessage(request);
      return true;
    } catch {
      // Underlying WebSocket closing; its close handler drains pending calls.
      return false;
    }
  };

  const maybeCloseRetiredPort = (portState: PortState): void => {
    if (!portState.retired || !portState.closeWhenDrained || portState.closed) return;
    if (portState.inFlightLocalCalls > 0 || portState.remoteCallIds.size > 0) return;
    portState.closed = true;
    safeClosePort(portState.port);
  };

  const clearReconnectTimer = (): void => {
    if (reconnectTimer !== null) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  };

  const failAllInFlightRemoteCalls = (reason: 'disconnect' | 'stop' = 'disconnect'): void => {
    if (remoteCallsByRemoteId.size === 0) return;
    const entries = [...remoteCallsByRemoteId.entries()];
    remoteCallsByRemoteId.clear();
    for (const [remoteId, entry] of entries) {
      if (entry.portState.remoteCallIds.get(entry.localId) === remoteId) {
        entry.portState.remoteCallIds.delete(entry.localId);
      }
      if (
        entry.portState === activePortState &&
        entry.epoch === activePortState.epoch &&
        !entry.portState.retired &&
        !entry.portState.closed
      ) {
        const response =
          entry.method === 'GET'
            ? DISCONNECTED_RESPONSE
            : reason === 'stop'
              ? SWITCHED_HOSTS_MUTATION_RESPONSE
              : INTERRUPTED_MUTATION_RESPONSE;
        safePost(entry.portState.port, {
          kind: 'response',
          id: entry.localId,
          response,
        });
      }
      maybeCloseRetiredPort(entry.portState);
    }
  };

  const cancelAllRemoteCallsOnPort = (portState: PortState, notifyRemote: boolean): void => {
    if (portState.remoteCallIds.size === 0) return;
    const remoteIds = [...portState.remoteCallIds.values()];
    portState.remoteCallIds.clear();
    for (const remoteId of remoteIds) {
      remoteCallsByRemoteId.delete(remoteId);
      if (notifyRemote) {
        sendToRemote({ kind: 'cancel', id: remoteId });
      }
    }
  };

  const releaseSubscriptionOnPort = (portState: PortState, localId: number, notifyRemote: boolean): void => {
    const existing = portState.subscriptions.get(localId);
    if (existing === undefined) return;
    portState.subscriptions.delete(localId);
    if (existing.isLiveWatch) {
      portState.liveWatchLocalIds.delete(localId);
    }
    remoteSubsByRemoteId.delete(existing.remoteId);
    if (notifyRemote) {
      sendToRemote({ kind: 'unsubscribe', id: existing.remoteId });
    }
  };

  const releaseAllSubscriptionsOnPort = (portState: PortState, notifyRemote: boolean): void => {
    if (portState.subscriptions.size === 0 && portState.liveWatchLocalIds.size === 0) return;
    const subs = [...portState.subscriptions.values()];
    portState.subscriptions.clear();
    portState.liveWatchLocalIds.clear();
    for (const sub of subs) {
      remoteSubsByRemoteId.delete(sub.remoteId);
      if (notifyRemote) {
        sendToRemote({ kind: 'unsubscribe', id: sub.remoteId });
      }
    }
  };

  const retirePortState = (
    portState: PortState,
    options: { closePort: boolean; notifyRemote: boolean; portClosedByPeer?: boolean },
  ): void => {
    const wasRetired = portState.retired;
    if (options.portClosedByPeer === true) {
      portState.closed = true;
      portState.localCalls.clear();
    }
    portState.retired = true;
    if (options.closePort) {
      portState.closeWhenDrained = true;
    }
    if (activePortState === portState) {
      activePortState = null;
      portGeneration += 1;
    }
    if (!wasRetired) {
      portState.detachListener();
      releaseAllSubscriptionsOnPort(portState, options.notifyRemote);
      cancelAllRemoteCallsOnPort(portState, options.notifyRemote);
    }
    maybeCloseRetiredPort(portState);
  };

  const retireCurrentRenderer = (closePreviousPort: boolean, notifyRemote = true): void => {
    if (activePortState === null) return;
    retirePortState(activePortState, { closePort: closePreviousPort, notifyRemote });
  };

  const pushStateToWatch = (portState: PortState, localId: number, state: RemoteState): void => {
    if (portState.closed || portState.retired) return;
    safePost(portState.port, {
      kind: 'live',
      id: localId,
      event: { type: 'remote', state },
    });
  };

  const replayActiveSubscriptionsToRemote = (): void => {
    if (!isRemoteOpen() || activePortState === null || activePortState.closed || activePortState.retired) return;
    for (const sub of activePortState.subscriptions.values()) {
      sendToRemote({ ...sub.request, id: sub.remoteId });
    }
  };

  const handleRendererRequest = (portState: PortState, raw: unknown): void => {
    if (stopped || portState.retired || portState.closed) return;
    if (!isRpcRequestMessage(raw)) return;

    switch (raw.kind) {
      case 'call': {
        const localId = raw.id;
        if (isOnePasswordPath(raw.call.path)) {
          safePost(portState.port, { kind: 'response', id: localId, response: ONEPASSWORD_REFUSED });
          return;
        }
        if (isLocalRemotePath(raw.call.path)) {
          const targetPort = portState.port;
          portState.localCalls.add(localId);
          portState.inFlightLocalCalls += 1;
          void Promise.resolve()
            .then(() => opts.handleLocalRemoteCall(raw.call))
            .then(
              (response) => {
                portState.localCalls.delete(localId);
                portState.inFlightLocalCalls -= 1;
                if (!portState.closed) {
                  safePost(targetPort, { kind: 'response', id: localId, response });
                }
                maybeCloseRetiredPort(portState);
              },
              (err: unknown) => {
                portState.localCalls.delete(localId);
                portState.inFlightLocalCalls -= 1;
                if (!portState.closed) {
                  safePost(targetPort, { kind: 'response', id: localId, response: makeInternalFailure(err) });
                }
                maybeCloseRetiredPort(portState);
              },
            );
          return;
        }

        // Duplicate id on the same port: discard prior remote mapping first.
        const priorRemoteId = portState.remoteCallIds.get(localId);
        if (priorRemoteId !== undefined) {
          portState.remoteCallIds.delete(localId);
          remoteCallsByRemoteId.delete(priorRemoteId);
          sendToRemote({ kind: 'cancel', id: priorRemoteId });
        }

        if (!isRemoteOpen()) {
          safePost(portState.port, { kind: 'response', id: localId, response: DISCONNECTED_RESPONSE });
          return;
        }

        const remoteId = nextRemoteId++;
        portState.remoteCallIds.set(localId, remoteId);
        remoteCallsByRemoteId.set(remoteId, {
          portState,
          epoch: portState.epoch,
          localId,
          method: raw.call.method.toUpperCase(),
        });
        if (!sendToRemote({ kind: 'call', id: remoteId, call: raw.call })) {
          portState.remoteCallIds.delete(localId);
          remoteCallsByRemoteId.delete(remoteId);
          safePost(portState.port, { kind: 'response', id: localId, response: DISCONNECTED_RESPONSE });
        }
        return;
      }

      case 'cancel': {
        const localId = raw.id;
        if (portState.localCalls.has(localId)) {
          // Local `/api/remote/*` cancellation never crosses to Mac Studio.
          return;
        }
        const remoteId = portState.remoteCallIds.get(localId);
        if (remoteId !== undefined) {
          sendToRemote({ kind: 'cancel', id: remoteId });
        }
        return;
      }

      case 'watch':
      case 'subscribe':
      case 'chat':
      case 'systemone':
      case 'images': {
        const localId = raw.id;
        releaseSubscriptionOnPort(portState, localId, true);

        const remoteId = nextRemoteId++;
        const isLiveWatch = raw.kind === 'watch';
        portState.subscriptions.set(localId, { remoteId, request: raw, isLiveWatch });
        remoteSubsByRemoteId.set(remoteId, { portState, epoch: portState.epoch, localId, isLiveWatch });

        if (isLiveWatch) {
          portState.liveWatchLocalIds.add(localId);
          if (latestLocalRemoteState !== null) {
            pushStateToWatch(portState, localId, latestLocalRemoteState);
          }
        }

        sendToRemote({ ...raw, id: remoteId });
        return;
      }

      case 'unsubscribe': {
        releaseSubscriptionOnPort(portState, raw.id, true);
        return;
      }
    }
  };

  const attachPortInternal = (port: RpcPort): (() => void) => {
    if (stopped) {
      safeClosePort(port);
      return () => {};
    }
    if (
      activePortState !== null &&
      activePortState.port === port &&
      !activePortState.retired &&
      !activePortState.closed
    ) {
      return activePortState.detachAttachment;
    }

    retireCurrentRenderer(true);

    const epoch = ++portGeneration;
    const state: PortState = {
      port,
      epoch,
      detachListener: () => {},
      detachAttachment: () => {},
      retired: false,
      closed: false,
      closeWhenDrained: false,
      inFlightLocalCalls: 0,
      localCalls: new Set(),
      remoteCallIds: new Map(),
      subscriptions: new Map(),
      liveWatchLocalIds: new Set(),
    };

    const detachAttachment = (): void => {
      if (state.retired) return;
      retirePortState(state, { closePort: true, notifyRemote: true });
    };
    state.detachAttachment = detachAttachment;

    activePortState = state;
    const detachListener = port.listen({
      onMessage(data: unknown): void {
        handleRendererRequest(state, data);
      },
      onClose(): void {
        retirePortState(state, { closePort: false, notifyRemote: true, portClosedByPeer: true });
      },
    });
    if (state.retired || state.closed) {
      detachListener();
    } else {
      state.detachListener = detachListener;
    }

    return detachAttachment;
  };

  const handleRemoteMessage = (raw: unknown): void => {
    if (stopped) return;
    if (!isRpcReplyMessage(raw)) return;

    if (raw.kind === 'response') {
      const entry = remoteCallsByRemoteId.get(raw.id);
      if (entry === undefined) return;
      remoteCallsByRemoteId.delete(raw.id);
      if (entry.portState.remoteCallIds.get(entry.localId) === raw.id) {
        entry.portState.remoteCallIds.delete(entry.localId);
      }
      if (
        entry.portState === activePortState &&
        entry.epoch === activePortState.epoch &&
        !entry.portState.retired &&
        !entry.portState.closed
      ) {
        safePost(entry.portState.port, {
          kind: 'response',
          id: entry.localId,
          response: raw.response,
        });
      }
      maybeCloseRetiredPort(entry.portState);
      return;
    }

    // Suppress remote host's own `remote` LiveEvents so Mac Studio never overwrites
    // the local client's host switcher / connection state.
    if (raw.kind === 'live' && isRemoteLiveEvent(raw.event)) {
      return;
    }

    const sub = remoteSubsByRemoteId.get(raw.id);
    if (
      sub === undefined ||
      sub.portState !== activePortState ||
      sub.epoch !== activePortState.epoch ||
      sub.portState.retired ||
      sub.portState.closed
    ) {
      return;
    }
    safePost(sub.portState.port, { ...raw, id: sub.localId });
  };

  const detachCurrentRemoteTransport = (terminateSocket: boolean): void => {
    const prevDetach = detachRemotePort;
    const prevWs = remoteWs;
    detachRemotePort = null;
    remotePort = null;
    remoteWs = null;
    prevDetach?.();
    if (prevWs !== null) {
      if (terminateSocket) {
        prevWs.terminate();
      } else if (prevWs.readyState === 'open') {
        prevWs.close(1000, 'Client disconnected');
      }
    }
  };

  const scheduleReconnect = (reason: string): void => {
    if (stopped) return;
    clearReconnectTimer();
    const exp = Math.min(reconnectAttempt, 30);
    const delayMs = Math.min(reconnectBaseMs * 2 ** exp, reconnectMaxMs);
    reconnectAttempt += 1;

    emitStatus({
      status: 'reconnecting',
      pqGroup: null,
      error: reason,
    });

    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      if (stopped) return;
      void connectAttempt(true);
    }, delayMs);
    reconnectTimer.unref();
  };

  const connectAttempt = async (isReconnect: boolean): Promise<void> => {
    if (stopped) return;
    clearReconnectTimer();
    const attemptId = ++connectAttemptId;

    const host = currentHost;
    const port = currentPort;
    let verifiedPqGroup: string | null = null;

    let ws: RemoteWebSocket;
    try {
      const startedAt = Date.now();
      const timeoutMs = opts.connectTimeoutMs ?? DEFAULT_CONNECT_TIMEOUT_MS;
      const dialed = await dialVerifiedPqTls({
        host,
        port,
        expectedFingerprint256: opts.certFingerprint256,
        timeoutMs,
        via: opts.getRoute?.() ?? null,
      });
      verifiedPqGroup = dialed.pqGroup;
      if (stopped || attemptId !== connectAttemptId) {
        dialed.socket.destroy();
        return;
      }
      const hostHeader = hostHeaderFor(host, port, 443);
      const connected = await connectWebSocket({
        host: hostHeader,
        port: port === 0 ? 443 : port,
        path: REMOTE_RPC_PATH,
        tls: false,
        socket: dialed.socket,
        headers: {
          Host: hostHeader,
          ...deviceAuthHeaders(opts.getDeviceToken?.() ?? opts.deviceToken, opts.getDeviceLabels?.() ?? null),
        },
        timeoutMs: timeoutMs > 0 ? Math.max(1, timeoutMs - (Date.now() - startedAt)) : 0,
        wsOptions: opts.wsOptions,
      });
      ws = connected.ws;
    } catch (err) {
      if (stopped || attemptId !== connectAttemptId) return;
      const msg = errorMessage(err);
      if (isReconnect || hasConnectedOnce) {
        scheduleReconnect(msg);
        return;
      }
      emitStatus({ status: 'error', pqGroup: null, error: msg });
      throw err;
    }

    if (stopped || attemptId !== connectAttemptId) {
      ws.terminate();
      return;
    }

    const wsPort = createWsRpcPort(ws);
    remoteWs = ws;
    remotePort = wsPort;

    let lastCloseReason = 'Remote connection closed';
    const onWsError = (err: Error): void => {
      lastCloseReason = err.message;
    };
    const onWsClose = (code: number, reason: string): void => {
      if (reason.length > 0) {
        lastCloseReason = reason;
      } else if (code !== 1000) {
        lastCloseReason = `Remote WebSocket closed (code ${String(code)})`;
      }
    };
    ws.on('error', onWsError);
    ws.once('close', onWsClose);

    const detachWs = wsPort.listen({
      onMessage(data: unknown): void {
        if (remoteWs !== ws || stopped) return;
        handleRemoteMessage(data);
      },
      onClose(): void {
        ws.off('error', onWsError);
        ws.off('close', onWsClose);
        if (remoteWs !== ws) return;
        detachRemotePort = null;
        remoteWs = null;
        remotePort = null;
        failAllInFlightRemoteCalls();
        if (!stopped) {
          scheduleReconnect(lastCloseReason);
        }
      },
    });

    detachRemotePort = () => {
      ws.off('error', onWsError);
      ws.off('close', onWsClose);
      detachWs();
    };

    const wasReconnect = hasConnectedOnce || isReconnect;
    hasConnectedOnce = true;
    reconnectAttempt = 0;

    emitStatus({
      status: 'connected',
      pqGroup: verifiedPqGroup,
      error: null,
    });

    if (wasReconnect) {
      const genBeforeCallback = portGeneration;
      try {
        opts.onReconnected?.();
      } catch {
        // Never allow reconnect hooks to break live bridge state.
      }
      if (!stopped && remoteWs === ws && portGeneration === genBeforeCallback) {
        replayActiveSubscriptionsToRemote();
      }
    } else {
      replayActiveSubscriptionsToRemote();
    }
  };

  // Attach initial rendererPort immediately when supplied so local `/api/remote/*`
  // calls and local RemoteState live watches work even before or during handshake.
  if (opts.rendererPort != null) {
    attachPortInternal(opts.rendererPort);
  }

  return {
    start(): Promise<void> {
      if (stopped) {
        return Promise.reject(new Error('Remote control bridge has already been stopped'));
      }
      if (initialStartPromise !== null) {
        return initialStartPromise;
      }
      emitStatus({ status: 'connecting', pqGroup: null, error: null });
      const promise = connectAttempt(false).catch((err: unknown) => {
        initialStartPromise = null;
        throw err;
      });
      initialStartPromise = promise;
      return promise;
    },

    reconnectNow(): void {
      if (stopped) return;
      clearReconnectTimer();
      reconnectAttempt = 0;
      detachCurrentRemoteTransport(true);
      failAllInFlightRemoteCalls();
      hasConnectedOnce = true;
      emitStatus({ status: 'reconnecting', pqGroup: null, error: null });
      void connectAttempt(true);
    },

    updateAddress(host: string, port: number): void {
      validateHostAndPort(host, port, opts.getRoute !== undefined);
      currentHost = host;
      currentPort = port;
      // If we are currently waiting on a reconnect backoff timer, retry immediately
      // against the updated Bonjour/DHCP address.
      if (!stopped && reconnectTimer !== null && remoteWs === null) {
        clearReconnectTimer();
        reconnectAttempt = 0;
        void connectAttempt(true);
      }
    },

    pushLocalRemoteState(state: RemoteState): void {
      latestLocalRemoteState = state;
      if (stopped || activePortState === null || activePortState.closed || activePortState.retired) {
        return;
      }
      for (const localId of activePortState.liveWatchLocalIds) {
        pushStateToWatch(activePortState, localId, state);
      }
    },

    attachRendererPort(port: RpcPort): () => void {
      return attachPortInternal(port);
    },

    stop(): void {
      if (stopped) return;
      stopped = true;
      connectAttemptId += 1;
      clearReconnectTimer();

      detachCurrentRemoteTransport(true);
      failAllInFlightRemoteCalls('stop');

      retireCurrentRenderer(true, false);
      remoteSubsByRemoteId.clear();

      emitStatus({ status: 'disconnected', pqGroup: null, error: null });
    },
  };
}
