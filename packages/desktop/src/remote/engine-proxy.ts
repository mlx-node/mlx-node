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

import type { RemoteConnectionStatus, RuntimeLive, RuntimeProcessLive, RuntimeSeries } from '@mlx-node/dashboard';
import {
  publishDesktopEndpoint,
  type DesktopEndpoint,
  type DesktopEndpointModel,
  type DesktopEndpointReasoningEffort,
} from '@mlx-node/server/host/desktop-endpoint';

import { deviceAuthHeaders, type DeviceLabels } from './gateway.js';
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
  /** Read for every request to a Portato host. */
  getDeviceLabels?: () => DeviceLabels;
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
  fetchEngineLive(): Promise<RuntimeLive>;
  fetchEngineSeries(query: { from: number; to: number; bucketMs: number }): Promise<RuntimeSeries>;
  getSnapshot(): RemoteEngineProxySnapshot;
  stop(): Promise<void>;
}

type RuntimeLiveModel = RuntimeProcessLive['models'][number];
type RuntimeLiveLoad = RuntimeProcessLive['loading'][number];
type RuntimeLiveTurn = RuntimeProcessLive['turns'][number];
type RuntimeLiveGovernor = NonNullable<RuntimeProcessLive['governor']>;
type RuntimeHealth = RuntimeProcessLive['health'];
type RuntimeGovernorPressure = RuntimeLiveGovernor['pressure'];
type EngineStatus = RuntimeLive['status'];
type HostKind = RuntimeProcessLive['host'];
type HostFormFactor = NonNullable<RuntimeProcessLive['formFactor']>;
type LiveLoadPhase = RuntimeLiveLoad['phase'];
type LiveDispatch = RuntimeLiveTurn['dispatch'];
type LiveTurnPhase = NonNullable<RuntimeLiveTurn['phase']>;

const DEFAULT_HEALTH_INTERVAL_MS = 10_000;
const DEFAULT_PROBE_TIMEOUT_MS = 10_000;
const ENGINE_LIVE_TIMEOUT_MS = 5_000;
const ENGINE_SERIES_TIMEOUT_MS = 10_000;
const MAX_LIVE_PROCESSES = 32;
const MAX_LIVE_MODELS = 256;
const MAX_LIVE_TURNS = 256;
const MAX_LIVE_LOADING = 256;
const MAX_SERIES_BUCKETS = 2000;
const MAX_SERIES_POINTS = 2001;
const MAX_SERIES_PROCS = 500;
const MAX_SERIES_LOADS = 5000;
const MAX_SERIES_SCHED = 500;
const MAX_PROBE_BODY_BYTES = 16 * 1024 * 1024;
const BEARER_PREFIX = 'bearer ';

const VALID_ENGINE_STATUSES: ReadonlySet<string> = new Set<EngineStatus>([
  'running',
  'loading',
  'starting',
  'restarting',
  'failed',
  'untrusted',
  'unresponsive',
  'stopped',
]);
const VALID_PROCESS_STATUSES: ReadonlySet<string> = new Set<RuntimeProcessLive['status']>([
  'running',
  'unresponsive',
  'dead',
]);
const VALID_HOST_KINDS: ReadonlySet<string> = new Set<HostKind>(['serve', 'launch', 'desktop', 'embedded']);
const VALID_FORM_FACTORS: ReadonlySet<string> = new Set<HostFormFactor>(['laptop', 'desktop']);
const VALID_LOAD_PHASES: ReadonlySet<string> = new Set<LiveLoadPhase>(['weights', 'kernels']);
const VALID_TURN_DISPATCHES: ReadonlySet<string> = new Set<LiveDispatch>(['start', 'continue', 'continue_tool']);
const VALID_TURN_PHASES: ReadonlySet<string> = new Set<LiveTurnPhase>([
  'queued',
  'slot',
  'prepare',
  'prefill',
  'decode',
]);
const VALID_RUNTIME_HEALTH: ReadonlySet<string> = new Set<RuntimeHealth>(['ok', 'loading', 'degraded', 'error']);
const VALID_GOVERNOR_PRESSURES: ReadonlySet<string> = new Set<RuntimeGovernorPressure>([
  'normal',
  'warning',
  'critical',
]);
const MEM_KEYS = ['active', 'peak', 'cache', 'wiredLimit', 'rss'] as const;
const WORK_MS_KEYS = ['loading', 'waiting', 'prepare', 'prefill', 'decode', 'running'] as const;
const COUNTER_KEYS = ['ok', 'error', 'cancelled', 'rejected', 'outputTokens', 'loads'] as const;
const SERIES_POINT_NUM_KEYS = [
  't',
  'samples',
  'busyMs',
  'okTurns',
  'errorTurns',
  'cancelledTurns',
  'outTokens',
  'rejected',
  'rateOutTokens',
  'rateOutMs',
  'ratePrefillTokens',
  'ratePrefillMs',
] as const;
const SERIES_POINT_NULLABLE_KEYS = [
  'memActiveAvg',
  'memActiveMax',
  'memPeakMax',
  'memCacheAvg',
  'rssMax',
  'inFlightAvg',
  'inFlightMax',
  'queuedMax',
] as const;
const SCHED_SNAPSHOT_NUM_KEYS = [
  'ts',
  'blockCapacity',
  'allocatedBlocks',
  'freeBlocks',
  'reclaimableBlocks',
  'watermarkBlocks',
  'reservedBlocks',
  'memoryCapacityBytes',
  'maxBatchOccupancy',
] as const;
const SCHED_COUNTER_KEYS = [
  'globalSteps',
  'admitted',
  'completed',
  'preemptions',
  'preemptionsRecompute',
  'preemptionsSsd',
  'admissionDeferredBlocks',
  'admissionDeferredState',
  'rowsAllocEvicted',
  'ssdRestoreBytes',
  'ssdRestoreWaitMs',
  'turns',
] as const;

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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function nonNegFiniteOrZero(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0;
}

function nonNegFiniteOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

function nonNegIntOrZero(value: unknown): number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : 0;
}

function emptySeries(from: number, to: number, bucketMs: number): RuntimeSeries {
  return {
    range: { from, to },
    bucketMs,
    points: [],
    procs: [],
    loads: [],
    sched: [],
  };
}

function unresponsiveRuntimeLive(currentStatus: RemoteConnectionStatus): RuntimeLive {
  return {
    now: Date.now(),
    status: currentStatus === 'connecting' ? 'starting' : 'unresponsive',
    supervisor: null,
    processes: [],
  };
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isFiniteNumberOrNull(value: unknown): value is number | null {
  return value === null || isFiniteNumber(value);
}

function hasFiniteNumberKeys(record: Record<string, unknown>, keys: readonly string[]): boolean {
  for (const key of keys) {
    if (!isFiniteNumber(record[key])) return false;
  }
  return true;
}

function parseOptionalNullableFinite(value: unknown): number | null | undefined {
  if (value === undefined || value === null) return null;
  return isFiniteNumber(value) ? value : undefined;
}

function parseOptionalNullableNonNegFinite(value: unknown): number | null | undefined {
  if (value === undefined || value === null) return null;
  return isFiniteNumber(value) && value >= 0 ? value : undefined;
}

function parseOptionalNullableString(value: unknown): string | null | undefined {
  if (value === undefined || value === null) return null;
  return typeof value === 'string' ? value : undefined;
}

function parseOptionalNullableBool(value: unknown): boolean | null | undefined {
  if (value === undefined || value === null) return null;
  return typeof value === 'boolean' ? value : undefined;
}

function parseLiveColdCapture(value: unknown): RuntimeProcessLive['coldCapture'] | undefined {
  if (value === undefined || value === null) return null;
  if (!isRecord(value) || !isFiniteNumber(value.blocks) || !isFiniteNumber(value.ms)) return undefined;
  return { blocks: value.blocks, ms: value.ms };
}

function parseLiveGovernorPayload(value: unknown): RuntimeLiveGovernor | null | undefined {
  if (value === undefined || value === null) return null;
  if (!isRecord(value)) return undefined;
  if (typeof value.pressure !== 'string' || !VALID_GOVERNOR_PRESSURES.has(value.pressure)) return undefined;
  if (typeof value.hostPressure !== 'string' || !VALID_GOVERNOR_PRESSURES.has(value.hostPressure)) return undefined;
  if (typeof value.growthAllowed !== 'boolean') return undefined;
  const hostSpareBytes = parseOptionalNullableNonNegFinite(value.hostSpareBytes);
  const hostHeadroomBytes = parseOptionalNullableNonNegFinite(value.hostHeadroomBytes);
  if (hostSpareBytes === undefined || hostHeadroomBytes === undefined) return undefined;
  if (
    !isFiniteNumber(value.hostSpareReserveBytes) ||
    value.hostSpareReserveBytes < 0 ||
    !isFiniteNumber(value.publicationsRefused) ||
    value.publicationsRefused < 0 ||
    !isFiniteNumber(value.diskStatePublications) ||
    value.diskStatePublications < 0 ||
    !isFiniteNumber(value.deniedReservations) ||
    value.deniedReservations < 0 ||
    !isFiniteNumber(value.metalOutOfMemory) ||
    value.metalOutOfMemory < 0
  ) {
    return undefined;
  }
  return {
    pressure: value.pressure as RuntimeGovernorPressure,
    hostPressure: value.hostPressure as RuntimeGovernorPressure,
    growthAllowed: value.growthAllowed,
    hostSpareBytes,
    hostSpareReserveBytes: value.hostSpareReserveBytes,
    hostHeadroomBytes,
    publicationsRefused: value.publicationsRefused,
    diskStatePublications: value.diskStatePublications,
    deniedReservations: value.deniedReservations,
    metalOutOfMemory: value.metalOutOfMemory,
  };
}

function parseLiveModelPool(value: unknown): RuntimeLiveModel['pool'] | undefined {
  if (value === undefined || value === null) return null;
  if (
    !isRecord(value) ||
    !isFiniteNumber(value.at) ||
    !isFiniteNumber(value.blockCapacity) ||
    !isFiniteNumber(value.allocatedBlocks) ||
    !isFiniteNumber(value.freeBlocks) ||
    !isFiniteNumber(value.reclaimableBlocks)
  ) {
    return undefined;
  }
  return {
    at: value.at,
    blockCapacity: value.blockCapacity,
    allocatedBlocks: value.allocatedBlocks,
    freeBlocks: value.freeBlocks,
    reclaimableBlocks: value.reclaimableBlocks,
  };
}

function parseLiveModelExperts(value: unknown): RuntimeLiveModel['experts'] | undefined {
  if (value === undefined || value === null) return null;
  if (
    !isRecord(value) ||
    !isFiniteNumber(value.inMemory) ||
    !isFiniteNumber(value.total) ||
    value.inMemory < 0 ||
    value.total < 0 ||
    typeof value.streaming !== 'boolean'
  ) {
    return undefined;
  }
  return {
    inMemory: value.inMemory,
    total: value.total,
    streaming: value.streaming,
  };
}

function parseLiveLoadPayload(value: unknown): RuntimeLiveLoad | null {
  if (
    !isRecord(value) ||
    typeof value.model !== 'string' ||
    !isFiniteNumber(value.startedAt) ||
    typeof value.phase !== 'string' ||
    !VALID_LOAD_PHASES.has(value.phase)
  ) {
    return null;
  }
  const stepsDone = parseOptionalNullableFinite(value.stepsDone);
  const steps = parseOptionalNullableFinite(value.steps);
  if (stepsDone === undefined || steps === undefined) return null;
  return {
    model: value.model,
    startedAt: value.startedAt,
    phase: value.phase as LiveLoadPhase,
    stepsDone,
    steps,
  };
}

function parseLiveModelPayload(value: unknown): RuntimeLiveModel | null {
  if (
    !isRecord(value) ||
    typeof value.name !== 'string' ||
    typeof value.modelType !== 'string' ||
    !isFiniteNumber(value.ctxWindow) ||
    !isFiniteNumber(value.maxConcurrent) ||
    !isFiniteNumber(value.inFlight) ||
    !isFiniteNumber(value.queued) ||
    typeof value.paged !== 'boolean'
  ) {
    return null;
  }
  const loadedAt = parseOptionalNullableFinite(value.loadedAt);
  const loadMs = parseOptionalNullableFinite(value.loadMs);
  const queueLimit = parseOptionalNullableFinite(value.queueLimit);
  const images = parseOptionalNullableBool(value.images);
  const pool = parseLiveModelPool(value.pool);
  const experts = parseLiveModelExperts(value.experts);
  if (
    loadedAt === undefined ||
    loadMs === undefined ||
    queueLimit === undefined ||
    images === undefined ||
    pool === undefined ||
    experts === undefined
  ) {
    return null;
  }
  return {
    name: value.name,
    modelType: value.modelType,
    ctxWindow: value.ctxWindow,
    paged: value.paged,
    maxConcurrent: value.maxConcurrent,
    loadedAt,
    loadMs,
    inFlight: value.inFlight,
    queued: value.queued,
    queueLimit,
    pool,
    experts,
    images,
  };
}

function parseLiveTurnPayload(value: unknown): RuntimeLiveTurn | null {
  if (
    !isRecord(value) ||
    typeof value.traceId !== 'string' ||
    typeof value.model !== 'string' ||
    !isFiniteNumber(value.startedAt) ||
    typeof value.stream !== 'boolean'
  ) {
    return null;
  }
  const modelId = parseOptionalNullableString(value.modelId);
  const ctxWindow = parseOptionalNullableFinite(value.ctxWindow);
  if (modelId === undefined || ctxWindow === undefined) return null;

  let dispatch: LiveDispatch;
  if (value.dispatch === undefined) {
    dispatch = 'start';
  } else if (typeof value.dispatch === 'string' && VALID_TURN_DISPATCHES.has(value.dispatch)) {
    dispatch = value.dispatch as LiveDispatch;
  } else {
    return null;
  }

  let phase: LiveTurnPhase | null;
  if (value.phase === undefined || value.phase === null) {
    phase = null;
  } else if (typeof value.phase === 'string' && VALID_TURN_PHASES.has(value.phase)) {
    phase = value.phase as LiveTurnPhase;
  } else {
    return null;
  }

  let slotReason: 'exclusive' | null;
  if (value.slotReason === undefined || value.slotReason === null) {
    slotReason = null;
  } else if (value.slotReason === 'exclusive') {
    slotReason = 'exclusive';
  } else if (typeof value.slotReason === 'string') {
    // Forward-compatible with newer granular slot reasons: degrade unknown strings to null.
    slotReason = null;
  } else {
    return null;
  }

  const waitMs = parseOptionalNullableFinite(value.waitMs);
  const slotMs = parseOptionalNullableFinite(value.slotMs);
  const prepareMs = parseOptionalNullableFinite(value.prepareMs);
  const prefillElapsedMs = parseOptionalNullableFinite(value.prefillElapsedMs);
  const decodeElapsedMs = parseOptionalNullableFinite(value.decodeElapsedMs);
  const promptTokens = parseOptionalNullableFinite(value.promptTokens);
  const cachedTokens = parseOptionalNullableFinite(value.cachedTokens);
  const prefillTotal = parseOptionalNullableFinite(value.prefillTotal);
  const prefillDone = parseOptionalNullableFinite(value.prefillDone);
  const generatedTokens = parseOptionalNullableFinite(value.generatedTokens);
  if (
    waitMs === undefined ||
    slotMs === undefined ||
    prepareMs === undefined ||
    prefillElapsedMs === undefined ||
    decodeElapsedMs === undefined ||
    promptTokens === undefined ||
    cachedTokens === undefined ||
    prefillTotal === undefined ||
    prefillDone === undefined ||
    generatedTokens === undefined
  ) {
    return null;
  }

  return {
    traceId: value.traceId,
    model: value.model,
    modelId,
    ctxWindow,
    startedAt: value.startedAt,
    stream: value.stream,
    dispatch,
    phase,
    waitMs,
    slotMs,
    slotReason,
    prepareMs,
    prefillElapsedMs,
    decodeElapsedMs,
    promptTokens,
    cachedTokens,
    prefillTotal,
    prefillDone,
    generatedTokens,
    clientSession: null,
  };
}

function validateRuntimeLivePayload(value: unknown): RuntimeLive | null {
  if (!isRecord(value)) return null;
  if (!isFiniteNumber(value.now)) return null;
  if (typeof value.status !== 'string' || !VALID_ENGINE_STATUSES.has(value.status)) return null;
  if (!Array.isArray(value.processes) || value.processes.length > MAX_LIVE_PROCESSES) return null;

  const sanitizedProcesses: RuntimeProcessLive[] = [];
  for (const proc of value.processes) {
    if (!isRecord(proc)) return null;
    if (
      !isFiniteNumber(proc.pid) ||
      !isFiniteNumber(proc.startedAt) ||
      !isFiniteNumber(proc.ts) ||
      !isFiniteNumber(proc.intervalMs) ||
      !isFiniteNumber(proc.port) ||
      !isFiniteNumber(proc.ageMs)
    ) {
      return null;
    }
    if (
      typeof proc.host !== 'string' ||
      !VALID_HOST_KINDS.has(proc.host) ||
      typeof proc.version !== 'string' ||
      typeof proc.status !== 'string' ||
      !VALID_PROCESS_STATUSES.has(proc.status) ||
      typeof proc.health !== 'string' ||
      !VALID_RUNTIME_HEALTH.has(proc.health)
    ) {
      return null;
    }

    let formFactor: HostFormFactor | null;
    if (proc.formFactor === undefined || proc.formFactor === null) {
      formFactor = null;
    } else if (typeof proc.formFactor === 'string' && VALID_FORM_FACTORS.has(proc.formFactor)) {
      formFactor = proc.formFactor as HostFormFactor;
    } else {
      return null;
    }

    const persistPagedCache = parseOptionalNullableBool(proc.persistPagedCache);
    const coldCapture = parseLiveColdCapture(proc.coldCapture);
    const governor = parseLiveGovernorPayload(proc.governor);
    if (persistPagedCache === undefined || coldCapture === undefined || governor === undefined) {
      return null;
    }

    if (!isRecord(proc.mem) || !hasFiniteNumberKeys(proc.mem, MEM_KEYS)) return null;
    if (!isRecord(proc.work) || !isRecord(proc.work.ms) || !hasFiniteNumberKeys(proc.work.ms, WORK_MS_KEYS)) {
      return null;
    }
    if (!isRecord(proc.rates) || !isFiniteNumber(proc.rates.windowMs)) return null;
    const outputTps = parseOptionalNullableFinite(proc.rates.outputTps);
    const prefillTps = parseOptionalNullableFinite(proc.rates.prefillTps);
    if (outputTps === undefined || prefillTps === undefined) return null;

    if (!isRecord(proc.counters) || !hasFiniteNumberKeys(proc.counters, COUNTER_KEYS)) return null;
    if (!Array.isArray(proc.loading) || proc.loading.length > MAX_LIVE_LOADING) return null;
    const loading: RuntimeLiveLoad[] = [];
    for (const rawLoad of proc.loading) {
      const parsedLoad = parseLiveLoadPayload(rawLoad);
      if (parsedLoad === null) return null;
      loading.push(parsedLoad);
    }

    if (!Array.isArray(proc.models) || proc.models.length > MAX_LIVE_MODELS) return null;
    const models: RuntimeLiveModel[] = [];
    for (const rawModel of proc.models) {
      const parsedModel = parseLiveModelPayload(rawModel);
      if (parsedModel === null) return null;
      models.push(parsedModel);
    }

    if (!Array.isArray(proc.turns) || proc.turns.length > MAX_LIVE_TURNS) return null;
    const turns: RuntimeLiveTurn[] = [];
    for (const rawTurn of proc.turns) {
      const parsedTurn = parseLiveTurnPayload(rawTurn);
      if (parsedTurn === null) return null;
      turns.push(parsedTurn);
    }

    sanitizedProcesses.push({
      pid: proc.pid,
      startedAt: proc.startedAt,
      ts: proc.ts,
      intervalMs: proc.intervalMs,
      host: proc.host as HostKind,
      version: proc.version,
      port: proc.port,
      status: proc.status as RuntimeProcessLive['status'],
      ageMs: proc.ageMs,
      formFactor,
      persistPagedCache,
      coldCapture,
      health: proc.health as RuntimeHealth,
      mem: {
        active: proc.mem.active as number,
        peak: proc.mem.peak as number,
        cache: proc.mem.cache as number,
        wiredLimit: proc.mem.wiredLimit as number,
        rss: proc.mem.rss as number,
      },
      governor,
      work: {
        ms: {
          loading: proc.work.ms.loading as number,
          waiting: proc.work.ms.waiting as number,
          prepare: proc.work.ms.prepare as number,
          prefill: proc.work.ms.prefill as number,
          decode: proc.work.ms.decode as number,
          running: proc.work.ms.running as number,
        },
      },
      rates: {
        windowMs: proc.rates.windowMs,
        outputTps,
        prefillTps,
      },
      loading,
      counters: {
        ok: proc.counters.ok as number,
        error: proc.counters.error as number,
        cancelled: proc.counters.cancelled as number,
        rejected: proc.counters.rejected as number,
        outputTokens: proc.counters.outputTokens as number,
        loads: proc.counters.loads as number,
      },
      models,
      turns,
    });
  }

  return {
    now: value.now,
    status: value.status as EngineStatus,
    supervisor: null,
    processes: sanitizedProcesses,
  };
}

function isValidSchedSnapshot(value: unknown): boolean {
  if (!isRecord(value)) return false;
  return hasFiniteNumberKeys(value, SCHED_SNAPSHOT_NUM_KEYS) && isFiniteNumberOrNull(value.turns);
}

function validateSeriesQuery(query: { from: number; to: number; bucketMs: number }): void {
  const { from, to, bucketMs } = query;
  if (
    !Number.isSafeInteger(from) ||
    !Number.isSafeInteger(to) ||
    !Number.isSafeInteger(bucketMs) ||
    from < 0 ||
    to < 0 ||
    bucketMs < 1 ||
    from > to ||
    (to - from) / bucketMs > MAX_SERIES_BUCKETS
  ) {
    throw new RangeError(
      `Invalid engine series query: expected non-negative safe integers with from <= to, bucketMs >= 1, and at most ${String(MAX_SERIES_BUCKETS)} buckets`,
    );
  }
}

function validateRuntimeSeriesPayload(
  value: unknown,
  query: { from: number; to: number; bucketMs: number },
): RuntimeSeries {
  if (!isRecord(value) || !isRecord(value.range)) {
    throw new Error('Remote host returned malformed runtime series payload');
  }
  if (value.range.from !== query.from || value.range.to !== query.to || value.bucketMs !== query.bucketMs) {
    throw new Error(
      `Remote /remote/engine/series response range (${String(value.range.from)}..${String(value.range.to)}, bucketMs=${String(value.bucketMs)}) does not match requested query (${String(query.from)}..${String(query.to)}, bucketMs=${String(query.bucketMs)})`,
    );
  }
  if (
    !Array.isArray(value.points) ||
    !Array.isArray(value.procs) ||
    !Array.isArray(value.loads) ||
    !Array.isArray(value.sched)
  ) {
    throw new Error('Remote host returned malformed runtime series payload');
  }
  if (value.points.length > MAX_SERIES_POINTS) {
    throw new Error(
      `Remote /remote/engine/series response points (${String(value.points.length)}) exceeds limit (${String(MAX_SERIES_POINTS)})`,
    );
  }
  if (value.procs.length > MAX_SERIES_PROCS) {
    throw new Error(
      `Remote /remote/engine/series response procs (${String(value.procs.length)}) exceeds limit (${String(MAX_SERIES_PROCS)})`,
    );
  }
  if (value.loads.length > MAX_SERIES_LOADS) {
    throw new Error(
      `Remote /remote/engine/series response loads (${String(value.loads.length)}) exceeds limit (${String(MAX_SERIES_LOADS)})`,
    );
  }
  if (value.sched.length > MAX_SERIES_SCHED) {
    throw new Error(
      `Remote /remote/engine/series response sched (${String(value.sched.length)}) exceeds limit (${String(MAX_SERIES_SCHED)})`,
    );
  }

  for (const point of value.points) {
    if (!isRecord(point)) {
      throw new Error('Remote host returned malformed runtime series payload');
    }
    if (!hasFiniteNumberKeys(point, SERIES_POINT_NUM_KEYS)) {
      throw new Error('Remote host returned malformed runtime series payload');
    }
    for (const key of SERIES_POINT_NULLABLE_KEYS) {
      if (!isFiniteNumberOrNull(point[key])) {
        throw new Error('Remote host returned malformed runtime series payload');
      }
    }
    if (!isRecord(point.phaseMs) || !hasFiniteNumberKeys(point.phaseMs, WORK_MS_KEYS)) {
      throw new Error('Remote host returned malformed runtime series payload');
    }
  }

  for (const proc of value.procs) {
    if (
      !isRecord(proc) ||
      typeof proc.procKey !== 'string' ||
      !isFiniteNumber(proc.pid) ||
      !isFiniteNumber(proc.startedAt) ||
      !isFiniteNumber(proc.firstTs) ||
      !isFiniteNumber(proc.lastTs)
    ) {
      throw new Error('Remote host returned malformed runtime series payload');
    }
  }

  for (const load of value.loads) {
    if (
      !isRecord(load) ||
      !isFiniteNumber(load.ts) ||
      typeof load.procKey !== 'string' ||
      typeof load.model !== 'string' ||
      typeof load.ok !== 'boolean'
    ) {
      throw new Error('Remote host returned malformed runtime series payload');
    }
  }

  for (const schedItem of value.sched) {
    if (
      !isRecord(schedItem) ||
      typeof schedItem.procKey !== 'string' ||
      typeof schedItem.model !== 'string' ||
      !isValidSchedSnapshot(schedItem.latest) ||
      !Array.isArray(schedItem.snapshots) ||
      !isRecord(schedItem.delta) ||
      !hasFiniteNumberKeys(schedItem.delta, SCHED_COUNTER_KEYS) ||
      !Array.isArray(schedItem.delta.occupancy)
    ) {
      throw new Error('Remote host returned malformed runtime series payload');
    }
    for (const snap of schedItem.snapshots) {
      if (!isValidSchedSnapshot(snap)) {
        throw new Error('Remote host returned malformed runtime series payload');
      }
    }
    for (const occ of schedItem.delta.occupancy) {
      if (!isRecord(occ) || !isFiniteNumber(occ.occupancy) || !isFiniteNumber(occ.steps)) {
        throw new Error('Remote host returned malformed runtime series payload');
      }
    }
  }

  return value as unknown as RuntimeSeries;
}

function parseGovernorFromHealth(gov: unknown): RuntimeLiveGovernor | null {
  if (!isRecord(gov)) return null;
  const host = gov.host;
  const counters = gov.counters;
  if (!isRecord(host) || !isRecord(counters)) return null;
  if (typeof gov.pressure !== 'string' || !VALID_GOVERNOR_PRESSURES.has(gov.pressure)) return null;
  if (typeof host.system_pressure !== 'string' || !VALID_GOVERNOR_PRESSURES.has(host.system_pressure)) return null;
  if (typeof host.growth_allowed !== 'boolean') return null;
  const measured = host.measured === true;
  const dflash2 = isRecord(gov.dflash2_states) ? gov.dflash2_states : null;
  return {
    pressure: gov.pressure as RuntimeGovernorPressure,
    hostPressure: host.system_pressure as RuntimeGovernorPressure,
    growthAllowed: host.growth_allowed,
    hostSpareBytes: measured ? nonNegFiniteOrNull(host.spare) : null,
    hostSpareReserveBytes: nonNegFiniteOrZero(host.spare_reserve),
    hostHeadroomBytes: measured ? nonNegFiniteOrNull(host.headroom) : null,
    publicationsRefused: nonNegFiniteOrZero(counters.publications_refused),
    diskStatePublications: dflash2 !== null ? nonNegFiniteOrZero(dflash2.disk_state_publications) : 0,
    deniedReservations: nonNegFiniteOrZero(gov.denied_reservations),
    metalOutOfMemory: nonNegFiniteOrZero(counters.metal_out_of_memory),
  };
}

function extractModelCtxHints(payload: unknown): Map<string, number> {
  const hints = new Map<string, number>();
  if (!isRecord(payload)) return hints;
  const rawList = Array.isArray(payload.data) ? payload.data : Array.isArray(payload.models) ? payload.models : [];
  for (const rawItem of rawList) {
    if (!isRecord(rawItem)) continue;
    const rawId = typeof rawItem.id === 'string' ? rawItem.id : typeof rawItem.name === 'string' ? rawItem.name : '';
    const id = rawId.trim();
    if (id.length === 0) continue;
    const ctx = rawItem.context_window ?? rawItem.max_model_len ?? rawItem.context_length;
    if (typeof ctx === 'number' && Number.isFinite(ctx) && ctx > 0) {
      hints.set(id, ctx);
    }
  }
  return hints;
}

function parseErrorMessageFromBody(body: string, fallback: string): string {
  if (body.length === 0) return fallback;
  try {
    const parsed: unknown = JSON.parse(body);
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
  authHeaders: Record<string, string>,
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
  return { ...out, ...authHeaders };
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
  let latestProbedModels: DesktopEndpointModel[] | null = null;
  let cachedModelCtxHints = new Map<string, number>();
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
        deviceAuthHeaders(opts.target.deviceToken, opts.getDeviceLabels?.() ?? null),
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
      upstreamToken === null ? {} : { authorization: `Bearer ${upstreamToken}` },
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
    timeoutOverrideMs?: number,
  ): Promise<{ statusCode: number; body: string; pqGroup: string | null }> => {
    if (stopped || externalSignal?.aborted) {
      throw new Error('Remote engine proxy stopped');
    }

    const effectiveTimeoutMs = timeoutOverrideMs ?? probeTimeoutMs;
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
        timeoutMs: effectiveTimeoutMs,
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

        if (effectiveTimeoutMs > 0) {
          timeoutTimer = setTimeout(() => {
            finish(new Error(`Remote probe ${path} timed out after ${String(effectiveTimeoutMs)} ms`));
          }, effectiveTimeoutMs);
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
    latestProbedModels = models;
    cachedModelCtxHints = extractModelCtxHints(parsed);
    const negotiatedGroup =
      opts.target.kind === 'portato' ? (modelsRes.pqGroup ?? healthRes.pqGroup ?? PQ_TLS_GROUP) : null;
    return { models, pqGroup: negotiatedGroup };
  };

  const getRemotePort = (): number => {
    if (opts.target.kind === 'portato') {
      return currentPortatoPort;
    }
    const baseUrl = currentMlxBaseUrl!;
    const defaultPort = baseUrl.protocol === 'https:' ? 443 : 80;
    return baseUrl.port.length > 0 ? Number(baseUrl.port) : defaultPort;
  };

  const synthesizeRuntimeLiveFromHealth = async (timeoutMs: number): Promise<RuntimeLive> => {
    try {
      let healthRes = await probeUpstreamGet('/health', undefined, timeoutMs);
      if (healthRes.statusCode === 404) {
        healthRes = await probeUpstreamGet('/v1/health', undefined, timeoutMs);
      }
      if (healthRes.statusCode < 200 || healthRes.statusCode >= 300) {
        return unresponsiveRuntimeLive(status);
      }

      let parsedHealth: unknown;
      try {
        parsedHealth = JSON.parse(healthRes.body);
      } catch {
        return unresponsiveRuntimeLive(status);
      }
      if (!isRecord(parsedHealth)) {
        return unresponsiveRuntimeLive(status);
      }

      const now = Date.now();
      const rawHealthStatus = parsedHealth.status;
      const healthStatus: RuntimeHealth =
        typeof rawHealthStatus === 'string' && VALID_RUNTIME_HEALTH.has(rawHealthStatus)
          ? (rawHealthStatus as RuntimeHealth)
          : 'ok';
      const engineStatus: EngineStatus =
        healthStatus === 'loading' ? 'loading' : healthStatus === 'error' ? 'failed' : 'running';

      const pid =
        typeof parsedHealth.pid === 'number' && Number.isInteger(parsedHealth.pid) && parsedHealth.pid >= 0
          ? parsedHealth.pid
          : 0;
      const uptimeMs = nonNegFiniteOrZero(parsedHealth.uptimeMs);
      const startedAtTs = Math.max(0, now - uptimeMs);

      const residentNames: string[] = [];
      if (isRecord(parsedHealth.models) && Array.isArray(parsedHealth.models.resident)) {
        const seenResident = new Set<string>();
        for (const item of parsedHealth.models.resident) {
          if (typeof item === 'string' && item.length > 0 && !seenResident.has(item)) {
            seenResident.add(item);
            residentNames.push(item);
          }
        }
      }

      let cachedModels = lastPublishedModels ?? latestProbedModels ?? initialProbeResult?.models ?? null;
      const cachedNames = new Set((cachedModels ?? []).map((m) => m.name));
      const needsModelsFetch =
        cachedModels === null ||
        (residentNames.length > 0 && (cachedModels.length === 0 || residentNames.some((n) => !cachedNames.has(n))));
      if (needsModelsFetch) {
        try {
          const modelsRes = await probeUpstreamGet('/v1/models', undefined, timeoutMs);
          if (modelsRes.statusCode >= 200 && modelsRes.statusCode < 300) {
            const parsedModels: unknown = JSON.parse(modelsRes.body);
            const converted = convertRemoteModelsPayload(parsedModels, opts.target.hostId);
            cachedModels = converted;
            latestProbedModels = converted;
            const freshHints = extractModelCtxHints(parsedModels);
            for (const [k, v] of freshHints.entries()) {
              cachedModelCtxHints.set(k, v);
            }
          }
        } catch {
          // Keep synthesis resilient if /v1/models is temporarily unavailable.
        }
      }

      const modelMetaByName = new Map<string, DesktopEndpointModel>();
      for (const entry of cachedModels ?? []) {
        modelMetaByName.set(entry.name, entry);
      }

      const kvMap = isRecord(parsedHealth.kv) ? parsedHealth.kv : null;
      const workObj = isRecord(parsedHealth.work) ? parsedHealth.work : null;
      const queueObj = isRecord(parsedHealth.queue) ? parsedHealth.queue : null;
      const lastLoadObj = isRecord(parsedHealth.lastLoad) ? parsedHealth.lastLoad : null;
      const govObj = isRecord(parsedHealth.memory_governor) ? parsedHealth.memory_governor : null;

      const govCharged = govObj !== null ? nonNegFiniteOrNull(govObj.charged) : null;
      const govLimit = govObj !== null ? nonNegFiniteOrNull(govObj.limit) : null;
      const governor = parseGovernorFromHealth(govObj);

      const workInFlight = workObj !== null ? nonNegIntOrZero(workObj.inFlight) : 0;
      const queueDepth = queueObj !== null ? nonNegIntOrZero(queueObj.depth) : 0;
      const queueLimit =
        queueObj !== null &&
        typeof queueObj.limit === 'number' &&
        Number.isInteger(queueObj.limit) &&
        queueObj.limit >= 0
          ? queueObj.limit
          : null;

      const schedulerByModel = new Map<string, { inFlight: number; queued: number }>();
      if (govObj !== null && Array.isArray(govObj.scheduler)) {
        for (const rawSched of govObj.scheduler) {
          if (!isRecord(rawSched) || typeof rawSched.model !== 'string' || rawSched.model.length === 0) continue;
          const schedInFlight =
            nonNegIntOrZero(rawSched.prefilling) +
            nonNegIntOrZero(rawSched.decoding) +
            nonNegIntOrZero(rawSched.waiting_resources) +
            nonNegIntOrZero(rawSched.waiting_prefix);
          const schedQueued = nonNegIntOrZero(rawSched.queued);
          const prev = schedulerByModel.get(rawSched.model);
          if (prev === undefined) {
            schedulerByModel.set(rawSched.model, { inFlight: schedInFlight, queued: schedQueued });
          } else {
            prev.inFlight += schedInFlight;
            prev.queued += schedQueued;
          }
        }
      }

      const models: RuntimeLiveModel[] = residentNames.map((name) => {
        const meta = modelMetaByName.get(name);
        const kvEntry = kvMap !== null && isRecord(kvMap[name]) ? kvMap[name] : null;
        const kvCtx = kvEntry !== null ? nonNegFiniteOrNull(kvEntry.maximum_context_tokens) : null;
        const ctxWindow = kvCtx ?? cachedModelCtxHints.get(name) ?? 0;
        const sched = schedulerByModel.get(name);

        let loadedAt: number | null = null;
        let loadMs: number | null = null;
        if (
          lastLoadObj !== null &&
          lastLoadObj.ok === true &&
          lastLoadObj.label === name &&
          typeof lastLoadObj.startedAt === 'number' &&
          Number.isFinite(lastLoadObj.startedAt) &&
          typeof lastLoadObj.finishedAt === 'number' &&
          Number.isFinite(lastLoadObj.finishedAt)
        ) {
          loadedAt = lastLoadObj.finishedAt;
          loadMs = Math.max(0, lastLoadObj.finishedAt - lastLoadObj.startedAt);
        }

        return {
          name,
          modelType: meta?.modelType ?? '',
          ctxWindow,
          paged: false,
          maxConcurrent: 1,
          loadedAt,
          loadMs,
          inFlight: sched?.inFlight ?? 0,
          queued: sched?.queued ?? 0,
          queueLimit,
          pool: null,
          experts: null,
          images: typeof meta?.images === 'boolean' ? meta.images : null,
        };
      });

      if (models.length > 0) {
        const totalInFlight = models.reduce((sum, m) => sum + m.inFlight, 0);
        const totalQueued = models.reduce((sum, m) => sum + m.queued, 0);
        if (workInFlight > 0 && totalInFlight === 0) {
          models[0]!.inFlight = workInFlight;
        }
        if (queueDepth > 0 && totalQueued === 0) {
          models[0]!.queued = queueDepth;
        }
      }

      const proc: RuntimeProcessLive = {
        pid,
        startedAt: startedAtTs,
        ts: now,
        intervalMs: 1000,
        host: 'serve',
        version: '',
        port: getRemotePort(),
        status: 'running',
        ageMs: 0,
        formFactor: null,
        persistPagedCache: null,
        coldCapture: null,
        health: healthStatus,
        mem: {
          active: govCharged ?? 0,
          peak: govCharged ?? 0,
          cache: 0,
          wiredLimit: govLimit ?? 0,
          rss: 0,
        },
        governor,
        work: {
          ms: { loading: 0, waiting: 0, prepare: 0, prefill: 0, decode: 0, running: 0 },
        },
        rates: { windowMs: 10_000, outputTps: null, prefillTps: null },
        loading: [],
        counters: { ok: 0, error: 0, cancelled: 0, rejected: 0, outputTokens: 0, loads: 0 },
        models,
        turns: [],
      };

      return {
        now,
        status: engineStatus,
        supervisor: null,
        processes: [proc],
      };
    } catch {
      return unresponsiveRuntimeLive(status);
    }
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
        latestProbedModels = null;
        cachedModelCtxHints = new Map();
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

    async fetchEngineLive(): Promise<RuntimeLive> {
      const timeoutMs = probeTimeoutMs > 0 ? Math.min(probeTimeoutMs, ENGINE_LIVE_TIMEOUT_MS) : ENGINE_LIVE_TIMEOUT_MS;
      if (opts.target.kind === 'mlx-serve') {
        return await synthesizeRuntimeLiveFromHealth(timeoutMs);
      }

      try {
        const res = await probeUpstreamGet('/remote/engine/live', undefined, timeoutMs);
        if (res.statusCode === 200) {
          let parsed: unknown;
          try {
            parsed = JSON.parse(res.body);
          } catch {
            return unresponsiveRuntimeLive(status);
          }
          return validateRuntimeLivePayload(parsed) ?? unresponsiveRuntimeLive(status);
        }
        if (res.statusCode === 404) {
          return await synthesizeRuntimeLiveFromHealth(timeoutMs);
        }
        return unresponsiveRuntimeLive(status);
      } catch {
        return unresponsiveRuntimeLive(status);
      }
    },

    async fetchEngineSeries({ from, to, bucketMs }): Promise<RuntimeSeries> {
      const query = { from, to, bucketMs };
      validateSeriesQuery(query);
      if (opts.target.kind === 'mlx-serve') {
        return emptySeries(from, to, bucketMs);
      }

      const timeoutMs =
        probeTimeoutMs > 0 ? Math.min(probeTimeoutMs, ENGINE_SERIES_TIMEOUT_MS) : ENGINE_SERIES_TIMEOUT_MS;
      const qs = new URLSearchParams({
        from: String(from),
        to: String(to),
        bucketMs: String(bucketMs),
      }).toString();

      const res = await probeUpstreamGet(`/remote/engine/series?${qs}`, undefined, timeoutMs);
      if (res.statusCode === 404) {
        return emptySeries(from, to, bucketMs);
      }
      if (res.statusCode !== 200) {
        throw new Error(
          parseErrorMessageFromBody(
            res.body,
            `Remote /remote/engine/series failed with HTTP ${String(res.statusCode)}`,
          ),
        );
      }

      let parsed: unknown;
      try {
        parsed = JSON.parse(res.body);
      } catch (err) {
        throw new Error(`Remote /remote/engine/series returned invalid JSON: ${errorMessage(err)}`, { cause: err });
      }
      return validateRuntimeSeriesPayload(parsed, query);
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
