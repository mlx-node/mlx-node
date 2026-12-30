/**
 * `TurnTraceModel` — the `SessionCapableModel` wrapper that produces one
 * {@link MetricsTraceRecord} per dispatched inference turn: `ok`, `error` or
 * `cancelled`.
 *
 * Installed once per `SessionRegistry` — the single allocation point of every
 * `ChatSession` the serve process hands out — so it sits on ALL of the
 * registry's native dispatch surface at once: `chatSessionStart` /
 * `chatSessionContinue` / `chatSessionContinueTool` and the three streaming
 * variants, for both `/v1/responses` and `/v1/messages`, streaming or not,
 * warm hit or cold replay. There is deliberately no endpoint-level hook:
 * the endpoints hand work to the session and only learn the wire shape
 * afterwards; the model call is the one place the final `ChatResult` /
 * terminal `ChatStreamEvent` exists before the turn is committed. The
 * endpoints stamp request timing on the config (`turnMeta`).
 *
 * Turn boundaries: the cold-tier counters are process-wide and cumulative, so
 * the baseline is snapshotted INSIDE the wrapped call (the actual dispatch
 * moment) and diffed when the turn completes successfully. A turn that
 * throws, aborts, or ends on `finishReason: 'error'` records no cold fields —
 * but it still ADVANCES the shared watermarks ({@link TurnTraceModel.discardTurn}),
 * so its counter increments are consumed rather than inherited by the next
 * successful turn's delta. That advance is floored at the oldest LIVE turn's
 * baseline: a failure finishing mid-overlap consumes only up to what a
 * survivor will still see, never the survivor's own increments. On
 * continuously batched models
 * (`maxConcurrentSequences() > 1`) two turns can overlap in native flight:
 * each turn then reports the counter advance since the PREVIOUS record's
 * high-water mark ({@link TurnWatermarks}), so attribution between
 * overlapping turns is approximate while the deltas still sum to the
 * counter's real advance — the dashboard SUMs these columns.
 */

import { createHash, randomUUID, type Hash } from 'node:crypto';

import type {
  ChatConfig,
  ChatMessage,
  ChatResult,
  ChatStreamProgress,
  ColdCacheStats,
  ColdSidecarStats,
  MemoryGovernorStatus,
  PerformanceMetrics,
  ProcessMemoryStats,
  PromptParts,
  TurnGovernorCounters,
} from '@mlx-node/core';
import * as core from '@mlx-node/core';
import {
  isMediaHeldRestartError,
  mtpAutoDefaultAllowed,
  type ChatStreamControl,
  type ChatStreamEvent,
  type SessionCapableModel,
} from '@mlx-node/lm/chat-session';
import { canonicalCacheRoot, COLD_TIER_STATE_FAMILIES } from '@mlx-node/lm/cold-tier';

import { contextSizesDir, writeContextSizes } from './context-sizes.js';
import {
  CLIENT_CALLS,
  clientSessionId,
  enumOf,
  MetricsTrace,
  metricsEnvDisabled,
  nonNegInt,
  PREFIX_MATCH_SOURCES,
  procKeyOf,
  RESIDENCY_DELTA_FIELDS,
  safeErrorCode,
  STATE_TIER_MODES,
  type ClientCall,
  type ResidencyDeltaField,
  type MetricsTraceInput,
  type TurnBudgetFrom,
  type TurnConfigRecord,
  type TurnDispatch,
  type TurnEndpoint,
  type TurnErrorKind,
  type TurnFailPhase,
  type TurnGovDeltaRecord,
  type TurnMemRecord,
} from './metrics-trace.js';
import {
  readPipelineStats,
  readResidency,
  type PipelineStats,
  type ResidencySnapshot,
  type TurnProgressSnapshot,
} from './native-progress.js';
import { reasoningOutcomeOf, type NativeReasoningOutcome } from './native-thinking.js';
import type { PerfMetricsRegistry } from './perf-metrics-registry.js';
import { resolveServerTuningForUsage, type MeasuredPrefill } from './timing.js';
import { WORK, type LaneMark, type WorkLedger } from './work-ledger.js';

/** Read the process-wide cold-tier snapshot; the native addon may be absent (unit tests). */
function safeColdStats(): ColdCacheStats | undefined {
  try {
    return typeof core.coldCacheStats === 'function' ? core.coldCacheStats() : undefined;
  } catch {
    return undefined;
  }
}

/**
 * Read the process-wide sidecar counters. Separate from {@link safeColdStats}
 * because it reads a different native struct that has no `enabled` gate: the
 * counters live in a plain static, not in the tier, so they are valid even
 * when the tier never opened — which is exactly the case a run with zero
 * sidecars needs distinguished.
 */
function safeSidecarStats(): ColdSidecarStats | undefined {
  try {
    return typeof core.coldSidecarStats === 'function' ? core.coldSidecarStats() : undefined;
  } catch {
    return undefined;
  }
}

/** Process-wide memory-governor state publication counters tracked per turn. */
export interface GovernorTurnStats {
  publicationsRefused: number;
  diskStatePublications: number;
}

/** True when the native addon exports `memoryGovernorCounters()` (guarded for partial test mocks). */
function hasCoreMemoryGovernorCounters(): boolean {
  try {
    return typeof core.memoryGovernorCounters === 'function';
  } catch {
    return false;
  }
}

/** Read narrow, zero-syscall memory-governor counters once; null when absent or inactive. */
function safeMemoryGovernorCounters(): TurnGovernorCounters | null {
  try {
    if (typeof core.memoryGovernorCounters !== 'function') return null;
    return core.memoryGovernorCounters() ?? null;
  } catch {
    return null;
  }
}

/** Read the full process-wide memory-governor status once (fallback when `memoryGovernorCounters` is unavailable). */
function safeMemoryGovernorStatus(): MemoryGovernorStatus | null {
  try {
    if (typeof core.memoryGovernorStatus !== 'function') return null;
    return core.memoryGovernorStatus() ?? null;
  } catch {
    return null;
  }
}

/** Process-wide memory reader; the native addon may be absent (unit tests). */
function safeMemory(): { activeBytes: number; peakBytes: number; cacheBytes: number } | undefined {
  try {
    if (typeof core.getMemorySnapshot !== 'function') return undefined;
    const snapshot = core.getMemorySnapshot();
    return { activeBytes: snapshot.activeBytes, peakBytes: snapshot.peakBytes, cacheBytes: snapshot.cacheBytes };
  } catch {
    return undefined;
  }
}

/** True when `proc_pid_rusage()` actually measured the process (non-zero footprint vs unsupported `(0, 0, 0)` sentinel). */
function hasMeasuredRusage(stats: ProcessMemoryStats | null | undefined): boolean {
  return (
    stats != null &&
    typeof stats.physFootprint === 'number' &&
    Number.isFinite(stats.physFootprint) &&
    stats.physFootprint > 0
  );
}

/** OS-level process memory reader (always-on, best-effort). */
function safeProcessMemory(): ProcessMemoryStats | null {
  try {
    const read = (core as { processMemoryStats?: () => ProcessMemoryStats }).processMemoryStats;
    if (typeof read !== 'function') return null;
    const stats = read();
    if (!stats || typeof stats !== 'object') return null;
    const hasHostPressure =
      (typeof stats.swapUsed === 'number' && Number.isFinite(stats.swapUsed) && stats.swapUsed >= 0) ||
      (typeof stats.memorystatusLevel === 'number' &&
        Number.isFinite(stats.memorystatusLevel) &&
        stats.memorystatusLevel >= 0);
    if (!hasMeasuredRusage(stats) && !hasHostPressure) return null;
    return stats;
  } catch {
    return null;
  }
}

/**
 * Extract a short allowlisted error tag from a thrown error without ever
 * copying arbitrary message text that might include user data.
 */
export function errorCodeOf(err: unknown): string | undefined {
  if (typeof err !== 'object' || err === null) return undefined;
  const record = err as { code?: unknown; name?: unknown; message?: unknown };
  const fromCode = safeErrorCode(record.code);
  if (fromCode !== undefined) return fromCode;
  const fromName = safeErrorCode(record.name);
  if (fromName !== undefined && fromName !== 'Error') return fromName;
  if (typeof record.message === 'string') {
    const msg = record.message;
    if (/metal.*out\s*of\s*memory|MetalOutOfMemory/i.test(msg)) return 'MetalOutOfMemory';
    if (/capacity\s*exhausted|CapacityExhausted/i.test(msg)) return 'CapacityExhausted';
    if (/context\s*length\s*exceeded|ContextLengthExceeded|prompt.*too\s*long|exceeds.*context/i.test(msg)) {
      return 'ContextLengthExceeded';
    }
    if (/timed?\s*out|TimeoutError|ETIMEDOUT/i.test(msg)) return 'TimeoutError';
    if (/abort(ed)?|AbortError/i.test(msg)) return 'AbortError';
    if (/out\s*of\s*memory|cudaErrorMemoryAllocation|\bOOM\b/i.test(msg)) return 'OutOfMemory';
    if (/model\s*thread.*(panic|dead|exited|unhealthy)/i.test(msg)) return 'ModelThreadDead';
  }
  return fromName;
}

/** Request timing the serve endpoints stamp on the dispatched config. */
export interface TurnRequestMeta {
  endpoint: TurnEndpoint;
  queueMs?: number;
  loadWaitMs?: number;
  resolveMs?: number;
  preDispatchMs?: number;
  /** The handler's own full-history context preflight, outside `durationMs`. */
  preflightMs?: number;
  /** Handler entry time (ms since epoch), for the post-pre-dispatch host handoff. */
  handlerStartedAt?: number;
  /** Set when the turn has a thinking budget: the request's own, or the server's option. */
  thinkingBudgetFrom?: TurnBudgetFrom;
}

/** Identity of the model a binding was created for. */
export interface ModelIdentity {
  modelId: string;
  modelType: string;
  contextWindow: number;
  /** Packaging variant (e.g. `'4bit'`, `'Q4_K_M'`). */
  variant?: string;
  /** Checkpoint format (`'gguf'` | `'mlx'`). */
  format?: 'gguf' | 'mlx';
}

/** Process-wide, monotonic. Read by the runtime sampler. */
export interface TurnCounters {
  ok: number;
  error: number;
  cancelled: number;
  outputTokens: number;
}

const COUNTERS: TurnCounters = { ok: 0, error: 0, cancelled: 0, outputTokens: 0 };

export function turnCounters(): Readonly<TurnCounters> {
  return { ...COUNTERS };
}

let edgeListener: (() => void) | null = null;

/** One listener (the sampler). Called on every turn begin and settle. */
export function setTurnEdgeListener(listener: (() => void) | null): void {
  edgeListener = listener;
}

function notifyEdge(): void {
  const listener = edgeListener;
  if (listener === null) return;
  try {
    listener();
  } catch {
    // A broken listener must never break inference.
  }
}

/** Notify the runtime sampler of a non-chat turn edge (e.g. System One). */
export function notifyTurnEdge(): void {
  notifyEdge();
}

/** Credit a non-chat turn (e.g. System One) to the process-wide turn counters and nudge the sampler. */
export function recordExternalTurn(outcome: 'ok' | 'error' | 'cancelled', outputTokens = 0): void {
  if (outcome === 'ok') COUNTERS.ok += 1;
  else if (outcome === 'cancelled') COUNTERS.cancelled += 1;
  else COUNTERS.error += 1;
  if (typeof outputTokens === 'number' && Number.isFinite(outputTokens) && outputTokens > 0) {
    COUNTERS.outputTokens += Math.floor(outputTokens);
  }
  notifyEdge();
}

/** One turn of this model in native flight. */
export interface LiveTurn {
  traceId: string;
  /** Alias the client asked for. */
  model: string;
  /** Checkpoint name from the binding's identity; null without one. */
  modelId: string | null;
  /** The wrapper's resolved window; null when unknown. */
  ctxWindow: number | null;
  startedAt: number;
  stream: boolean;
  dispatch: TurnDispatch;
  progress: TurnProgressSnapshot | null;
  /** The session the request named ({@link clientSessionOf}); null when it named none. */
  clientSession: string | null;
  /** Allowlisted client source the request named ({@link clientSourceOf}); omitted when absent. */
  clientSource?: ClientSource;
}

/**
 * Where a failed stream stopped. Native sets the phase to `done` BEFORE it
 * sends an error or the terminal chunk, so on `done` the surviving timers say
 * how far the turn got. Before a prefill, time in `slot` wins over time in
 * `prepare`: only a lane or memory wait puts a turn in `slot`, and the
 * scheduler's own refusal comes from there, while every scheduled turn spends
 * some time in `prepare`.
 */
export function failPhaseOf(snap: TurnProgressSnapshot | null): TurnFailPhase | undefined {
  if (snap === null) return undefined;
  if (snap.phase !== 'done') return snap.phase;
  if (snap.decodeElapsedMs !== undefined) return 'decode';
  if (snap.prefillElapsedMs !== undefined) return 'prefill';
  if (snap.slotMs !== undefined && snap.slotMs > 0) return 'slot';
  if (snap.prepareMs !== undefined && snap.prepareMs > 0) return 'prepare';
  return 'queued';
}

/** The frozen prefill window of a finished stream, or undefined when native did not measure one. */
export function measuredPrefillOf(snap: TurnProgressSnapshot | null | undefined): MeasuredPrefill | undefined {
  if (snap === null || snap === undefined) return undefined;
  const tokens = snap.prefillTotal;
  const ms = snap.prefillElapsedMs;
  // Without `prefillTotal` the clock counts from `begin_turn`, and without
  // `decodeElapsedMs` the window is still running: neither is a prefill window.
  if (tokens === undefined || ms === undefined || snap.decodeElapsedMs === undefined) return undefined;
  if (!Number.isInteger(tokens) || tokens <= 0 || !Number.isFinite(ms) || ms <= 0) return undefined;
  return { prefillMs: ms, prefillTokens: tokens };
}

/**
 * Keeps the last native progress snapshot readable after the stream bridge
 * clears its reader (`packages/lm/src/stream.ts` sets `read = null` in its
 * `finally`, while the native handle is still alive), and forwards every
 * reader and stop to the caller's control: `ChatSession.stop` calls the
 * caller's `stop`, so a stop that is not forwarded never reaches native.
 * `stopped` is set when native accepts one: `ChatSession` then reports the
 * turn with no tool calls, whatever native decoded.
 */
class TraceControl implements ChatStreamControl {
  private reader: (() => ChatStreamProgress | null) | null = null;
  private stopper: (() => boolean) | null = null;
  last: ChatStreamProgress | null = null;
  stopped = false;
  constructor(private readonly outer: ChatStreamControl | undefined) {}
  get read(): (() => ChatStreamProgress | null) | null {
    return this.reader;
  }
  set read(next: (() => ChatStreamProgress | null) | null) {
    if (next === null && this.reader !== null) {
      try {
        this.last = this.reader();
      } catch {
        // The handle may already be gone; keep the previous capture.
      }
    }
    this.reader = next;
    if (this.outer !== undefined) this.outer.read = next;
  }
  get stop(): (() => boolean) | null {
    return this.stopper;
  }
  set stop(next: (() => boolean) | null) {
    this.stopper = next;
    if (this.outer === undefined) return;
    this.outer.stop =
      next === null
        ? null
        : (): boolean => {
            const sent = next();
            if (sent) this.stopped = true;
            return sent;
          };
  }
}

/**
 * `ChatConfig` plus the trace-only fields the serve endpoints stamp per
 * request: the registry name the request resolved through, and the request
 * timing (`turnMeta`). The napi object
 * boundary drops unknown props, so carrying it on the config costs nothing
 * — and it is the only per-request handle a shared model wrapper has:
 * aliased registrations reuse one `SessionRegistry`, so the registration
 * name alone cannot attribute a turn to the alias the client asked for.
 * Never written by model code; read only here.
 */
export interface TracedChatConfig extends ChatConfig {
  modelAlias?: string;
  turnMeta?: TurnRequestMeta;
  /** The client's own session id ({@link clientSessionOf}): the Control Panel finds a conversation's turns by it. */
  clientSession?: string;
  /** Set with `clientSession` ({@link stampClient}). */
  clientCall?: ClientCall;
  /** The agent's prompt index; `turn` calls only. */
  clientTurn?: number;
  /** Allowlisted client source ({@link clientSourceOf}), stamped independently of `clientSession`. */
  clientSource?: ClientSource;
}

type RequestHeaders = Record<string, string | string[] | undefined> | undefined;

/** The request header an agent names its session in. */
export const CLIENT_SESSION_HEADER = 'x-grok-session-id';
/** Sent on the agent's main turns only. */
export const CLIENT_TURN_HEADER = 'x-grok-turn-idx';
export const CLIENT_REQUEST_HEADER = 'x-grok-req-id';
/** Optional per-request header identifying an allowlisted client source (e.g. `delegate`). */
export const CLIENT_SOURCE_HEADER = 'x-mlx-client';
/** Allowlisted client sources tagged on live turns. */
export type ClientSource = 'delegate';
/** Optional per-request header enabling opt-in native perf metrics (`1` or `true`). */
export const PERF_METRICS_HEADER = 'x-mlx-perf-metrics';
const COMPACT_REQUEST_PREFIX = 'xai-compact-';
const CLIENT_TURN_DIGITS_MAX = 15;

/** The session a request names in {@link CLIENT_SESSION_HEADER}, in the id shape only ({@link clientSessionId}). */
export function clientSessionOf(headers: RequestHeaders): string | undefined {
  const value = headers?.[CLIENT_SESSION_HEADER];
  return typeof value === 'string' ? clientSessionId(value.trim()) : undefined;
}

/** The allowlisted client source a request names in {@link CLIENT_SOURCE_HEADER}, or undefined. */
export function clientSourceOf(headers: RequestHeaders): ClientSource | undefined {
  const raw = headers?.[CLIENT_SOURCE_HEADER];
  const value = typeof raw === 'string' ? raw : Array.isArray(raw) && raw.length === 1 ? raw[0] : undefined;
  if (typeof value !== 'string') return undefined;
  return value.trim().toLowerCase() === 'delegate' ? 'delegate' : undefined;
}

function perfMetricsHeaderOn(headers: RequestHeaders): boolean {
  const raw = headers?.[PERF_METRICS_HEADER];
  const value = typeof raw === 'string' ? raw : Array.isArray(raw) ? raw[0] : undefined;
  if (typeof value !== 'string') return false;
  const normalized = value.trim().toLowerCase();
  return normalized === '1' || normalized === 'true';
}

/** A turn index of ASCII digits only; undefined otherwise. */
function clientTurnOf(value: string | string[] | undefined): number | undefined {
  if (typeof value !== 'string') return undefined;
  const text = value.trim();
  if (text.length === 0 || text.length > CLIENT_TURN_DIGITS_MAX) return undefined;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 48 || c > 57) return undefined;
  }
  const turn = Number(text);
  return Number.isSafeInteger(turn) ? turn : undefined;
}

/** Stamp the agent's session, its call kind, turn index, client source, and optional perf-metrics header on the config. */
export function stampClient(config: TracedChatConfig, headers: RequestHeaders): void {
  if (perfMetricsHeaderOn(headers)) {
    config.perfMetrics = true;
  }
  const source = clientSourceOf(headers);
  if (source !== undefined) {
    config.clientSource = source;
  }
  const session = clientSessionOf(headers);
  if (session === undefined) return;
  config.clientSession = session;
  const turn = clientTurnOf(headers?.[CLIENT_TURN_HEADER]);
  if (turn !== undefined) {
    config.clientCall = 'turn';
    config.clientTurn = turn;
    return;
  }
  const request = headers?.[CLIENT_REQUEST_HEADER];
  config.clientCall = typeof request === 'string' && request.startsWith(COMPACT_REQUEST_PREFIX) ? 'compact' : 'side';
}

/** Injectable seams for {@link TurnTraceModel} (unit tests). */
export interface TurnTraceDeps {
  /**
   * Fallback model name for turns the request did not stamp: a static
   * registration name, or a resolver consulted per turn so an unregistered
   * first alias does not leave traces attributed to a dead name. Either
   * side may resolve to `'unknown'`.
   */
  modelName?: string | (() => string | undefined);
  /** Durable telemetry sink; defaults to a fresh {@link MetricsTrace}. */
  trace?: Pick<MetricsTrace, 'record'>;
  /** Process-wide cold-tier reader; defaults to the native addon. */
  coldStats?: () => ColdCacheStats | undefined;
  /** Process-wide sidecar-counter reader; defaults to the native addon. */
  sidecarStats?: () => ColdSidecarStats | undefined;
  /**
   * The SSD state tier's mode over the loaded models. Default: the wrapped
   * model's own `stateTierMode()` where it has one (`qwen4_exp`, `hy_v4_flash`,
   * `inkling2`, whose tiers the governor does not see), else the native addon's governor status.
   */
  stateTierMode?: () => string | undefined;
  /** Process-wide memory-governor state publication counter reader; defaults to the native addon. */
  governorStats?: () => GovernorTurnStats | null;
  /** Clock for `ts`, `durationMs`, and the trace filename. Default: `Date.now`. */
  now?: () => number;
  /**
   * High-water marks for the process-wide counters. Default: a module-level
   * store SHARED by every wrapper in the process — see {@link TurnWatermarks}.
   * Tests inject a fresh one so records stay deterministic.
   */
  watermarks?: TurnWatermarks;
  /** Identity of the model this binding was created for. */
  identity?: ModelIdentity;
  /** The served window, read once by the model registry; the identity's trained window when absent. */
  ctxWindow?: number;
  /** Memory reader for the turn-end snapshot; defaults to the native addon. */
  memory?: () => { activeBytes: number; peakBytes: number; cacheBytes?: number } | undefined;
  /** Process-wide pipeline counter; defaults to the native addon. Null while the counter is off. */
  pipelineStats?: () => PipelineStats | null;
  /** Lane time ledger the turns credit; defaults to the process-wide {@link WORK}. */
  work?: WorkLedger;
  /** Folder of the per-session prompt size files; defaults to {@link contextSizesDir}. */
  contextDir?: string;
  /** Per-session registry toggling opt-in `/perf-metrics on` profiling. */
  perfMetrics?: Pick<PerfMetricsRegistry, 'isEnabled'>;
  /** Process identity key (`<startedAt>-<pid>`) joining turn traces to runtime `proc` records. */
  procKey?: string;
  /** Served KV cache format from load-time context limits (`'int8'` | `'bf16'`). */
  kvFormat?: 'fp8' | 'int8' | 'bf16';
  /** Configured concurrent dispatch capacity for this model binding. */
  maxConcurrent?: number;
  /** OS process memory reader (read at every turn begin and end). */
  processMemory?: () => ProcessMemoryStats | null;
  /** Narrow, zero-syscall memory-governor counters reader (preferred at turn boundaries); defaults to `core.memoryGovernorCounters`. */
  memoryGovernorCounters?: () => TurnGovernorCounters | null;
  /** Full memory-governor status reader (fallback when `memoryGovernorCounters` is not provided). */
  memoryGovernorStatus?: () => MemoryGovernorStatus | null;
  /** Process-wide governor counter reader (read at every turn begin and end). */
  governorFullStats?: () => TurnGovDeltaRecord | null;
}

/**
 * Per-counter high-water marks, one per cold/sidecar field. The native
 * counters are process-global and cumulative, so diffing each turn against
 * its OWN begin-snapshot double-counts whatever another turn increments
 * during the overlap — two turns around one hit would record 1 + 2 for 2
 * total, and the dashboard `SUM`s these columns. Recording each turn's delta
 * since the PREVIOUS record's mark instead makes intervals sequential:
 * attribution between overlapping turns stays approximate, but the sum of
 * deltas equals the counter's real advance at every point. Per-field marks
 * (not per-struct) so a snapshot missing one struct cannot lose the other's
 * attribution. A field that DECREASES below its mark means the counter
 * reset; the new cumulative value is the delta, not a negative.
 */
export interface TurnWatermarks {
  /** Field-name → last recorded counter value for the cold tier. */
  cold: Record<string, number>;
  /** Field-name → last recorded counter value for the sidecar counters. */
  sidecar: Record<string, number>;
  /**
   * Field-name → last observed counter value for memory-governor state publications,
   * plus the monotonic high-water accumulator `publicationsRefusedTotal`. Governor
   * counters sum over currently registered models, so a decrease reflects a model
   * unload rather than a counter reset. Lazily created when absent.
   */
  governor?: Record<string, number>;
  /**
   * Begin snapshots of turns still in flight for process-wide sidecar and
   * governor counters. {@link TurnTraceModel.discardTurn} floors its mark
   * advance at the oldest live baseline so a failed turn cannot consume counter
   * increments a surviving turn will still diff — a failure finishing
   * mid-overlap would otherwise eat a concurrent success's increments and the
   * dashboard would undercount real activity.
   * Lazily created when absent, so injected literals keep working.
   */
  live?: Set<{
    sidecar: ColdSidecarStats | undefined;
    governor?: GovernorTurnStats | null;
  }>;
  /**
   * Begin snapshots of turns still in flight that read THIS store's cold-tier
   * counters (process-wide `coldCacheStats()` for `SHARED_WATERMARKS`, or a
   * single model's `inner.coldCacheStats()` for per-model watermarks). Kept
   * separate from {@link live} so a live model-local turn (whose local counters
   * start at 0) never floors a concurrent process-wide turn's discard advance.
   * Lazily created when absent, so injected literals keep working.
   */
  liveCold?: Set<{
    cold: ColdCacheStats | undefined;
  }>;
}

/** Process-wide default: every `TurnTraceModel` in the serve process shares it. */
const SHARED_WATERMARKS: TurnWatermarks = { cold: {}, sidecar: {}, governor: {} };

/** Maximum distinct `(clientSession, clientCall, cacheSalt)` prompt-reuse baselines retained in memory. */
export const MAX_PROMPT_REUSE_SESSIONS = 1024;
/** Maximum age of a retained prompt-reuse baseline (24 hours). */
export const PROMPT_REUSE_TTL_MS = 24 * 60 * 60 * 1000;
/** Maximum messages hashed per turn for in-memory prompt-divergence detection (bounds RAM per session). */
export const MAX_PROMPT_DIVERGE_MESSAGES = 512;
/** Total byte budget hashed per turn across tools and messages so huge prompts never stall the event loop. */
export const MAX_PROMPT_FINGERPRINT_BYTES = 256 * 1024;
/** Fixed head/middle/tail sample window per binary media buffer (`images` / `audio`). */
export const MEDIA_SAMPLE_BYTES = 4096;
/** Maximum own enumerable keys inspected per JSON object during prompt fingerprinting. */
export const MAX_JSON_OBJECT_KEYS = 256;
const MAX_JSON_FINGERPRINT_DEPTH = 64;

function nonNeg(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined;
}

interface PromptFingerprint {
  toolsHash: string | undefined;
  messageHashes: string[] | undefined;
  truncated: boolean;
  sampledMedia: boolean;
}

interface FingerprintBudget {
  remaining: number;
  sampledMedia: boolean;
}

interface PromptReuseEntry {
  promptTokens: number;
  cachedTokens: number;
  endMs: number;
  toolsHash?: string;
  messageHashes?: string[];
  truncated?: boolean;
  sampledMedia?: boolean;
}

interface GovernorBundle {
  stateTierMode: string | undefined;
  stateStats: GovernorTurnStats | null;
  fullCounters: TurnGovDeltaRecord | null;
}

function consumeFingerprintBytes(budget: FingerprintBudget, bytes: number): boolean {
  if (bytes > budget.remaining) {
    budget.remaining = 0;
    return false;
  }
  budget.remaining -= bytes;
  return true;
}

function feedFingerprintString(h: Hash, value: string, budget: FingerprintBudget): boolean {
  // UTF-8 byte length is always >= UTF-16 code unit length, so this is an O(1) reject for huge strings.
  if (value.length > budget.remaining) {
    budget.remaining = 0;
    return false;
  }
  const bytes = Buffer.byteLength(value, 'utf8');
  if (!consumeFingerprintBytes(budget, bytes)) return false;
  h.update(value);
  return true;
}

function feedTaggedString(h: Hash, tag: string, value: string | undefined, budget: FingerprintBudget): boolean {
  if (value === undefined) return true;
  if (value.length > budget.remaining) {
    budget.remaining = 0;
    return false;
  }
  if (!feedFingerprintString(h, `${tag}${value.length}:`, budget)) return false;
  if (!feedFingerprintString(h, value, budget)) return false;
  return feedFingerprintString(h, '\u0000', budget);
}

function feedMediaBuffer(h: Hash, buf: Uint8Array, budget: FingerprintBudget): boolean {
  const len = buf.byteLength;
  if (!feedFingerprintString(h, `${len}:`, budget)) return false;
  if (len <= MEDIA_SAMPLE_BYTES * 3) {
    if (!consumeFingerprintBytes(budget, len)) return false;
    h.update(buf);
  } else {
    budget.sampledMedia = true;
    const sampled = MEDIA_SAMPLE_BYTES * 3;
    if (!consumeFingerprintBytes(budget, sampled)) return false;
    const mid = Math.floor((len - MEDIA_SAMPLE_BYTES) / 2);
    h.update(buf.subarray(0, MEDIA_SAMPLE_BYTES));
    h.update(buf.subarray(mid, mid + MEDIA_SAMPLE_BYTES));
    h.update(buf.subarray(len - MEDIA_SAMPLE_BYTES, len));
  }
  return feedFingerprintString(h, '\u0000', budget);
}

function feedJsonValue(h: Hash, value: unknown, budget: FingerprintBudget, depth: number): boolean {
  if (depth > MAX_JSON_FINGERPRINT_DEPTH) return false;
  if (value === null) return feedFingerprintString(h, 'n;', budget);
  if (typeof value === 'string') return feedTaggedString(h, 's:', value, budget);
  if (typeof value === 'boolean') return feedFingerprintString(h, value ? 'b:1;' : 'b:0;', budget);
  if (typeof value === 'number') {
    const repr = Number.isFinite(value) ? String(value) : 'null';
    return feedFingerprintString(h, `d:${repr};`, budget);
  }
  if (typeof value === 'undefined' || typeof value === 'function' || typeof value === 'symbol') {
    return feedFingerprintString(h, 'n;', budget);
  }
  if (typeof value !== 'object') return false;
  const toJson = (value as { toJSON?: unknown }).toJSON;
  if (typeof toJson === 'function') {
    return feedJsonValue(h, (toJson as () => unknown).call(value), budget, depth + 1);
  }
  if (Array.isArray(value)) {
    if (value.length > budget.remaining) {
      budget.remaining = 0;
      return false;
    }
    if (!feedFingerprintString(h, `[${value.length}:`, budget)) return false;
    for (let i = 0; i < value.length; i++) {
      if (budget.remaining <= 0) return false;
      if (!feedJsonValue(h, value[i], budget, depth + 1)) return false;
    }
    return feedFingerprintString(h, ']', budget);
  }
  if (!feedFingerprintString(h, '{', budget)) return false;
  const record = value as Record<string, unknown>;
  let ownKeys = 0;
  for (const key in record) {
    if (!Object.hasOwn(record, key)) continue;
    ownKeys += 1;
    if (ownKeys > MAX_JSON_OBJECT_KEYS || key.length > budget.remaining) {
      budget.remaining = 0;
      return false;
    }
    const prop = record[key];
    const propKind = typeof prop;
    if (propKind === 'undefined' || propKind === 'function' || propKind === 'symbol') {
      if (!consumeFingerprintBytes(budget, 1)) return false;
      continue;
    }
    if (!feedTaggedString(h, 'k:', key, budget)) return false;
    if (!feedJsonValue(h, prop, budget, depth + 1)) return false;
  }
  return feedFingerprintString(h, '}', budget);
}

function feedToolDefinition(h: Hash, tool: unknown, budget: FingerprintBudget): boolean {
  if (typeof tool !== 'object' || tool === null || Array.isArray(tool)) return false;
  const rawTool = tool as Record<string, unknown>;
  const type = rawTool.type;
  if (typeof type !== 'string') return false;
  if (!feedTaggedString(h, 't:', type, budget)) return false;

  const fn = rawTool.function;
  if (typeof fn !== 'object' || fn === null || Array.isArray(fn)) return false;
  const rawFn = fn as Record<string, unknown>;
  const name = rawFn.name;
  if (typeof name !== 'string') return false;
  if (!feedTaggedString(h, 'n:', name, budget)) return false;

  const desc = rawFn.description;
  if (desc !== undefined) {
    if (typeof desc !== 'string') return false;
    if (!feedTaggedString(h, 'd:', desc, budget)) return false;
  }

  const params = rawFn.parameters;
  if (params !== undefined) {
    if (typeof params !== 'object' || params === null || Array.isArray(params)) return false;
    const rawParams = params as Record<string, unknown>;
    const pType = rawParams.type;
    if (pType !== undefined) {
      if (typeof pType !== 'string') return false;
      if (!feedTaggedString(h, 'pt:', pType, budget)) return false;
    }
    const req = rawParams.required;
    if (req !== undefined) {
      if (!Array.isArray(req)) return false;
      if (req.length > budget.remaining) {
        budget.remaining = 0;
        return false;
      }
      if (!feedFingerprintString(h, `pr:${req.length}:`, budget)) return false;
      for (let i = 0; i < req.length; i++) {
        if (budget.remaining <= 0) return false;
        const entry = req[i];
        if (typeof entry !== 'string') return false;
        if (!feedTaggedString(h, 'r:', entry, budget)) return false;
      }
    }
    const props = rawParams.properties;
    if (props !== undefined) {
      if (!feedFingerprintString(h, 'pp:', budget)) return false;
      if (!feedJsonValue(h, props, budget, 1)) return false;
      if (!feedFingerprintString(h, '\u0000', budget)) return false;
    }
  }
  return feedFingerprintString(h, ';', budget);
}

function hashTools(tools: ChatConfig['tools'], budget: FingerprintBudget): string | undefined {
  if (!Array.isArray(tools) || tools.length === 0) return '';
  if (tools.length > budget.remaining) {
    budget.remaining = 0;
    return undefined;
  }
  const h = createHash('sha256');
  if (!feedFingerprintString(h, `[${tools.length}:`, budget)) return undefined;
  for (let i = 0; i < tools.length; i++) {
    if (budget.remaining <= 0) return undefined;
    if (!feedToolDefinition(h, tools[i], budget)) return undefined;
  }
  if (!feedFingerprintString(h, ']', budget)) return undefined;
  return h.digest('hex').slice(0, 16);
}

function hashMessage(msg: ChatMessage, budget: FingerprintBudget): string | undefined {
  const h = createHash('sha256');
  if (!feedTaggedString(h, 'r:', typeof msg.role === 'string' ? msg.role : '', budget)) return undefined;
  if (!feedTaggedString(h, 'c:', typeof msg.content === 'string' ? msg.content : '', budget)) return undefined;
  if (!feedTaggedString(h, 'id:', typeof msg.toolCallId === 'string' ? msg.toolCallId : undefined, budget)) {
    return undefined;
  }
  if (typeof msg.isError === 'boolean') {
    if (!feedFingerprintString(h, msg.isError ? 'e:1\u0000' : 'e:0\u0000', budget)) return undefined;
  }
  if (
    !feedTaggedString(h, 'rc:', typeof msg.reasoningContent === 'string' ? msg.reasoningContent : undefined, budget)
  ) {
    return undefined;
  }
  if (typeof msg.thinkingEnabled === 'boolean') {
    if (!feedFingerprintString(h, msg.thinkingEnabled ? 'te:1\u0000' : 'te:0\u0000', budget)) return undefined;
  }
  if (Array.isArray(msg.toolCalls) && msg.toolCalls.length > 0) {
    if (!feedFingerprintString(h, 'tc:', budget)) return undefined;
    if (!feedJsonValue(h, msg.toolCalls, budget, 0)) return undefined;
    if (!feedFingerprintString(h, '\u0000', budget)) return undefined;
  }
  if (Array.isArray(msg.images) && msg.images.length > 0) {
    if (msg.images.length > budget.remaining) {
      budget.remaining = 0;
      return undefined;
    }
    if (!feedFingerprintString(h, `img:${msg.images.length}:`, budget)) return undefined;
    for (const img of msg.images) {
      if (img instanceof Uint8Array) {
        if (!feedMediaBuffer(h, img, budget)) return undefined;
      }
    }
  }
  if (Array.isArray(msg.audio) && msg.audio.length > 0) {
    if (msg.audio.length > budget.remaining) {
      budget.remaining = 0;
      return undefined;
    }
    if (!feedFingerprintString(h, `aud:${msg.audio.length}:`, budget)) return undefined;
    for (const clip of msg.audio) {
      if (clip instanceof Uint8Array) {
        if (!feedMediaBuffer(h, clip, budget)) return undefined;
      }
    }
  }
  return h.digest('hex').slice(0, 16);
}

function computePromptFingerprint(
  messages: readonly ChatMessage[] | null | undefined,
  config: ChatConfig | null | undefined,
): PromptFingerprint | undefined {
  if (!Array.isArray(messages)) return undefined;
  try {
    const budget: FingerprintBudget = { remaining: MAX_PROMPT_FINGERPRINT_BYTES, sampledMedia: false };
    const toolsHash = hashTools(config?.tools, budget);
    if (toolsHash === undefined) {
      return { toolsHash: undefined, messageHashes: undefined, truncated: true, sampledMedia: budget.sampledMedia };
    }
    const truncated = messages.length > MAX_PROMPT_DIVERGE_MESSAGES;
    const count = truncated ? MAX_PROMPT_DIVERGE_MESSAGES : messages.length;
    const messageHashes: string[] = [];
    for (let i = 0; i < count; i++) {
      const msg = messages[i];
      if (msg != null && typeof msg === 'object') {
        const digest = hashMessage(msg, budget);
        if (digest === undefined) {
          return {
            toolsHash: undefined,
            messageHashes: undefined,
            truncated: true,
            sampledMedia: budget.sampledMedia,
          };
        }
        messageHashes.push(digest);
      } else {
        messageHashes.push('');
      }
    }
    return { toolsHash, messageHashes, truncated, sampledMedia: budget.sampledMedia };
  } catch {
    return undefined;
  }
}

function promptReuseKey(clientSession: unknown, clientCall: unknown, cacheSalt?: unknown): string | undefined {
  const session = clientSessionId(clientSession);
  const call = enumOf(clientCall, CLIENT_CALLS);
  if (session === undefined || call === undefined) return undefined;
  const saltTag =
    typeof cacheSalt === 'string' && cacheSalt.length > 0
      ? createHash('sha256').update(cacheSalt).digest('hex').slice(0, 16)
      : '';
  return `${session}\u0000${call}\u0000${saltTag}`;
}

/**
 * Per-turn recording context. `null` when the trace sink is disabled — the
 * wrapper then costs one check per call, no snapshots at all.
 */
interface TurnContext {
  traceId: string;
  sessionId: string | undefined;
  /** Registry name this request resolved through; wins over the binding name. */
  modelAlias: string | undefined;
  clientSession: string | undefined;
  clientCall: ClientCall | undefined;
  clientTurn: number | undefined;
  clientSource: ClientSource | undefined;
  startMs: number;
  cold: ColdCacheStats | undefined;
  sidecar: ColdSidecarStats | undefined;
  governor: GovernorTurnStats | null;
  done: boolean;
  stream: boolean;
  dispatch: TurnDispatch;
  meta: TurnRequestMeta | undefined;
  toolCount: number;
  imageCount: number;
  concurrency: number;
  concurrencyPeak: number;
  signal: AbortSignal | undefined;
  progress: TraceControl | null;
  /** Generated tokens already added to the process counter. */
  creditedTokens: number;
  /** This turn's lane in the work ledger. */
  work: LaneMark;
  /** The pipeline counter at dispatch; null while it is off. */
  pipelines: PipelineStats | null;
  /** The thinking budget, the guard and `maxNewTokens` of the config sent to native. */
  thinkingBudget: number | undefined;
  thinkingGuard: boolean;
  outputCap: number | undefined;
  /** Whether opt-in `/perf-metrics on` profiling is active for this turn. */
  perfMetrics: boolean;
  /** Process memory baseline captured at turn begin. */
  beginProcMem: ProcessMemoryStats | null;
  /** Governor counters baseline captured at turn begin. */
  beginGovFull: TurnGovDeltaRecord | null;
  /** Allowlisted effective inference configuration captured at turn begin. */
  turnConfig: TurnConfigRecord | undefined;
  /** Precomputed `(clientSession, clientCall, cacheSalt)` namespace key for prompt-reuse tracking. */
  promptReuseKey: string | undefined;
  /** Pre-turn prompt-reuse baseline snapshotted in `beginTurn()` so overlapping turns cannot corrupt it. */
  previousPrompt: PromptReuseEntry | undefined;
  /** In-memory hashes of this turn's tools and messages (start turns only; never written to disk). */
  promptFingerprint: PromptFingerprint | undefined;
}

/**
 * Members of {@link SessionCapableModel} whose presence is optional and
 * whose calls are pure queries — forwarded verbatim so the wrapper is
 * invisible to `ChatSession` feature detection (`hasBlockPagedCache`,
 * `applyChatTemplate`, …). The wrapper MUST NOT define one the inner model
 * lacks: `hasBlockPagedCache` absent means "not paged". The single exception
 * is `mtpAutoEnabled`: when the inner lacks it, the constructor synthesizes a
 * forwarder to {@link mtpAutoDefaultAllowed} so `ChatSession`'s proto-walk
 * fallback (suppressed for `NemotronHModel`) still sees the INNER chain —
 * the wrapper's own `TurnTraceModel` proto would silently re-enable MTP.
 */
/** Cold-tier counters diffed per turn — the keys {@link TurnWatermarks.cold} tracks. */
const COLD_DELTA_KEYS = [
  'hits',
  'misses',
  'bytesWritten',
  'bytesRestored',
  'enqueued',
  'queueDrops',
  'evictions',
  'corruptions',
  'writeErrors',
  'restoreDeclines',
] as const;

/** Sidecar counters diffed per turn — the keys {@link TurnWatermarks.sidecar} tracks. */
const SIDECAR_DELTA_KEYS = [
  'captureReached',
  'chainEmpty',
  'boundarySkips',
  'alreadyPersisted',
  'enqueued',
  'queueDrops',
  'installed',
] as const;

/** Memory-governor state publication counters diffed per turn — the keys {@link TurnWatermarks.governor} tracks. */
const GOVERNOR_DELTA_KEYS = ['publicationsRefused', 'diskStatePublications'] as const;

const OPTIONAL_MEMBER_NAMES = [
  'applyChatTemplate',
  'expandedPromptTokenCount',
  'contextLimits',
  'supportsImages',
  'supportsAudio',
  'supportsReplayReasoningCapture',
  'replaysAssistantRawText',
  'hasBlockPagedCache',
  'normalizeReasoningEffort',
  'maxConcurrentSequences',
  'hasMtpWeights',
  'mtpAutoEnabled',
  'releaseCacheOwner',
] as const;

/**
 * The terminal outcome of one dispatch. `ChatResult` (non-streaming) and the
 * `done: true` `ChatStreamEvent` (streaming) both satisfy it — the union's
 * shared telemetry fields only; free-text members never reach the record.
 */
interface TurnFinal extends NativeReasoningOutcome {
  finishReason: string;
  promptTokens: number;
  numTokens: number;
  reasoningTokens: number;
  cachedTokens?: number;
  performance?: PerformanceMetrics;
  /** Only the length is read. */
  toolCalls?: readonly unknown[];
  /** Numbers and fixed role names only. */
  promptParts?: PromptParts;
}

type DispatchKind = 'chatSessionStart' | 'chatSessionContinue' | 'chatSessionContinueTool';
type StreamDispatchKind = 'chatStreamSessionStart' | 'chatStreamSessionContinue' | 'chatStreamSessionContinueTool';

function dispatchOf(kind: DispatchKind | StreamDispatchKind): TurnDispatch {
  switch (kind) {
    case 'chatSessionStart':
    case 'chatStreamSessionStart':
      return 'start';
    case 'chatSessionContinue':
    case 'chatStreamSessionContinue':
      return 'continue';
    default:
      return 'continue_tool';
  }
}

function imageCountOf(messages: readonly ChatMessage[] | null | undefined): number {
  if (!Array.isArray(messages)) return 0;
  let count = 0;
  for (const message of messages) count += message?.images?.length ?? 0;
  return count;
}

export class TurnTraceModel implements SessionCapableModel {
  private readonly inner: SessionCapableModel;
  private readonly deps: TurnTraceDeps;
  private readonly trace: Pick<MetricsTrace, 'record'>;
  private readonly procKey: string | undefined;
  private readonly liveCtx = new Set<TurnContext>();
  private begun = 0;
  private lastSettleAt = 0;
  private readonly ctxWindow: number | undefined;
  /**
   * Marks of the wrapped model's `residencyInfo()` counters, last recorded value per field. The counters live on
   * the model object, so the marks are this wrapper's, not process-wide like the cold ones; every recorded
   * outcome advances them, so recorded deltas sum to the counters' advance.
   */
  private readonly residencyMarks: Partial<Record<ResidencyDeltaField, number>> = {};
  /**
   * Per-instance cold-tier watermarks for models that own their own per-model
   * `DiskTier` and expose `coldCacheStats()` (e.g. `Qwen4ExpModel`), keeping
   * their cumulative counters isolated from `SHARED_WATERMARKS`.
   */
  private readonly modelColdWatermarks: TurnWatermarks = { cold: {}, sidecar: {}, governor: {} };
  /**
   * Last successful prompt per `(clientSession, clientCall, cacheSalt)`, for
   * always-on prefix-reuse and prompt-divergence diagnostics. This lives on
   * the wrapper (not the model) and never writes message content to disk.
   */
  private readonly lastPromptBySession = new Map<string, PromptReuseEntry>();

  // Optional members installed verbatim on this instance in the constructor
  // when — and only when — the inner model defines them. `declare` so the
  // `implements` check sees the optional surface while emitting nothing.
  declare applyChatTemplate: SessionCapableModel['applyChatTemplate'];
  declare expandedPromptTokenCount: SessionCapableModel['expandedPromptTokenCount'];
  declare contextLimits: SessionCapableModel['contextLimits'];
  declare supportsImages: SessionCapableModel['supportsImages'];
  declare supportsAudio: SessionCapableModel['supportsAudio'];
  declare supportsReplayReasoningCapture: SessionCapableModel['supportsReplayReasoningCapture'];
  declare replaysAssistantRawText: SessionCapableModel['replaysAssistantRawText'];
  declare hasBlockPagedCache: SessionCapableModel['hasBlockPagedCache'];
  declare normalizeReasoningEffort: SessionCapableModel['normalizeReasoningEffort'];
  declare maxConcurrentSequences: SessionCapableModel['maxConcurrentSequences'];
  declare hasMtpWeights: SessionCapableModel['hasMtpWeights'];
  declare mtpAutoEnabled: SessionCapableModel['mtpAutoEnabled'];
  declare releaseCacheOwner: SessionCapableModel['releaseCacheOwner'];

  constructor(inner: SessionCapableModel, deps: TurnTraceDeps = {}) {
    this.inner = inner;
    this.deps = deps;
    // Resolved per instance — not a module-scope shared sink — so a later
    // `MLX_AGENT_METRICS` change still reaches `new MetricsTrace()`'s
    // construction-time env read for the NEXT registry, matching how the
    // retired producer constructed its sink at extension creation.
    this.trace = deps.trace ?? new MetricsTrace();
    this.procKey = procKeyOf(deps.procKey);
    for (const name of OPTIONAL_MEMBER_NAMES) {
      const member = (inner as unknown as Record<string, unknown>)[name];
      if (typeof member === 'function') {
        Object.defineProperty(this, name, { value: member.bind(inner) });
      }
    }
    // Synthesized, not mirrored: resolves the same verdict a bare ChatSession
    // would reach by walking the inner's prototype chain.
    if (typeof inner.mtpAutoEnabled !== 'function') {
      Object.defineProperty(this, 'mtpAutoEnabled', { value: () => mtpAutoDefaultAllowed(inner) });
    }
    const served = deps.ctxWindow;
    const identityWindow = deps.identity?.contextWindow;
    this.ctxWindow =
      typeof served === 'number' && served > 0
        ? served
        : typeof identityWindow === 'number' && identityWindow > 0
          ? identityWindow
          : undefined;
  }

  /** Live turns of this model. Also credits streamed tokens to the process counter and lane time to the work ledger. */
  liveTurns(): LiveTurn[] {
    const out: LiveTurn[] = [];
    const now = this.now();
    for (const ctx of this.liveCtx) {
      let progress: TurnProgressSnapshot | null = null;
      try {
        progress = ctx.progress?.read?.() ?? null;
      } catch {
        progress = null;
      }
      const generated = progress?.generatedTokens;
      if (typeof generated === 'number' && generated > ctx.creditedTokens) {
        COUNTERS.outputTokens += generated - ctx.creditedTokens;
        ctx.creditedTokens = generated;
      }
      // After the stream bridge cleared its reader the captured last snapshot still holds the lane's clocks.
      this.ledger.observe(ctx.work, progress ?? ctx.progress?.last ?? null, now);
      out.push({
        traceId: ctx.traceId,
        model: this.modelNameOf(ctx),
        modelId: this.deps.identity?.modelId ?? null,
        ctxWindow: this.ctxWindow ?? null,
        startedAt: ctx.startMs,
        stream: ctx.stream,
        dispatch: ctx.dispatch,
        progress,
        clientSession: ctx.clientSession ?? null,
        ...(ctx.clientSource ? { clientSource: ctx.clientSource } : {}),
      });
    }
    return out;
  }

  /** `begun` rises by one per dispatch; the sampler uses it to detect a burst between ticks. */
  turnStats(): { live: number; begun: number; lastSettleAt: number } {
    return { live: this.liveCtx.size, begun: this.begun, lastSettleAt: this.lastSettleAt };
  }

  private modelNameOf(ctx: TurnContext): string {
    const dep = this.deps.modelName;
    const fallback = typeof dep === 'function' ? dep() : dep;
    return ctx.modelAlias ?? fallback ?? 'unknown';
  }

  private get now(): () => number {
    return this.deps.now ?? Date.now;
  }

  private get ledger(): WorkLedger {
    return this.deps.work ?? WORK;
  }

  /**
   * Open a turn context: mint the trace id, stamp the start clock, and
   * snapshot the process-wide cold counters BEFORE native work begins. The
   * snapshot ALSO seeds any unmarked counter field — the first turn a field
   * is measured still gets its own delta, after which marks chain
   * intervals so recorded deltas always sum to the counter's real advance.
   */
  private beginTurn(
    config: ChatConfig | null | undefined,
    messages: readonly ChatMessage[] | null | undefined,
    kind: DispatchKind | StreamDispatchKind,
    stream: boolean,
    signal: AbortSignal | undefined,
    outerControl: ChatStreamControl | undefined,
  ): TurnContext | null {
    const trace = this.trace;
    if (trace instanceof MetricsTrace && !trace.enabled) return null;
    const marks = this.deps.watermarks ?? SHARED_WATERMARKS;
    const coldMarks = this.coldWatermarks();
    const cold = (this.deps.coldStats ?? this.modelColdStats())();
    if (cold) {
      for (const key of COLD_DELTA_KEYS) {
        const value = cold[key];
        if (typeof value === 'number') coldMarks.cold[key] ??= value;
      }
    }
    const sidecar = (this.deps.sidecarStats ?? safeSidecarStats)();
    if (sidecar) {
      for (const key of SIDECAR_DELTA_KEYS) {
        const value = sidecar[key];
        if (typeof value === 'number') marks.sidecar[key] ??= value;
      }
    }
    const beginGov = this.readGovernorBundle({
      needStateStats: this.isStateFamily(),
      needFullCounters: true,
      needStateTierMode: false,
    });
    const governor = beginGov.stateStats;
    if (governor !== null) {
      const govMarks = (marks.governor ??= {});
      // Seed the monotonic total from the current watermark before re-baselining
      // downward on a model unload, so prior refusals are preserved without
      // advancing ahead of `govMarks.publicationsRefused`.
      if (
        typeof governor.publicationsRefused === 'number' &&
        Number.isFinite(governor.publicationsRefused) &&
        governor.publicationsRefused >= 0
      ) {
        govMarks.publicationsRefusedTotal ??= govMarks.publicationsRefused ?? governor.publicationsRefused;
      }
      for (const key of GOVERNOR_DELTA_KEYS) {
        const value = governor[key];
        if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
          // Governor sums drop when another model unloads; re-baseline downward
          // so new increments during this turn are not swallowed by a stale mark.
          if (govMarks[key] === undefined || value < govMarks[key]) {
            govMarks[key] = value;
          }
        }
      }
    }
    const residency = readResidency(this.inner);
    if (residency !== null) {
      for (const key of RESIDENCY_DELTA_FIELDS) {
        const current = residency.counters[key];
        if (current !== undefined) this.residencyMarks[key] ??= current;
      }
    }
    const traced = config as TracedChatConfig | null | undefined;
    const perfMetrics =
      traced?.perfMetrics === true ||
      (traced?.clientSession !== undefined && this.deps.perfMetrics?.isEnabled(traced.clientSession) === true);
    const startMs = this.now();
    const dispatch = dispatchOf(kind);
    let previousPrompt: PromptReuseEntry | undefined;
    const reuseKey = promptReuseKey(traced?.clientSession, traced?.clientCall, config?.cacheSalt);
    if (reuseKey !== undefined) {
      const existing = this.lastPromptBySession.get(reuseKey);
      if (existing !== undefined) {
        if (startMs - existing.endMs > PROMPT_REUSE_TTL_MS) {
          this.lastPromptBySession.delete(reuseKey);
        } else {
          previousPrompt = existing;
        }
      }
    }
    const promptFingerprint =
      reuseKey !== undefined && dispatch === 'start' ? computePromptFingerprint(messages, config) : undefined;
    const ctx: TurnContext = {
      traceId: randomUUID(),
      sessionId: typeof config?.cacheOwnerId === 'string' ? config.cacheOwnerId : undefined,
      // The requesting alias outranks the binding name: one SessionRegistry
      // (and one wrapper) serves every alias of a model.
      modelAlias: traced?.modelAlias,
      clientSession: traced?.clientSession,
      clientCall: traced?.clientCall,
      clientTurn: traced?.clientTurn,
      clientSource: traced?.clientSource === 'delegate' ? 'delegate' : undefined,
      startMs,
      cold,
      sidecar,
      governor,
      done: false,
      stream,
      dispatch,
      meta: traced?.turnMeta,
      toolCount: config?.tools?.length ?? 0,
      imageCount: imageCountOf(messages),
      concurrency: 0,
      concurrencyPeak: 0,
      signal,
      progress: stream ? new TraceControl(outerControl) : null,
      creditedTokens: 0,
      work: this.ledger.open(startMs),
      pipelines: this.pipelineStats(),
      thinkingBudget: config?.thinkingTokenBudget ?? undefined,
      thinkingGuard: config?.thinkingCycleGuard === true,
      outputCap: config?.maxNewTokens ?? undefined,
      perfMetrics,
      beginProcMem: this.readProcessMemory(),
      beginGovFull: beginGov.fullCounters,
      turnConfig: this.buildTurnConfig(config, residency),
      promptReuseKey: reuseKey,
      previousPrompt,
      promptFingerprint,
    };
    (marks.live ??= new Set()).add(ctx);
    (coldMarks.liveCold ??= new Set()).add(ctx);
    this.liveCtx.add(ctx);
    const live = this.liveCtx.size;
    ctx.concurrency = live;
    ctx.concurrencyPeak = live;
    for (const other of this.liveCtx) {
      if (other.concurrencyPeak < live) other.concurrencyPeak = live;
    }
    this.begun += 1;
    notifyEdge();
    return ctx;
  }

  /**
   * True when cold-tier stats come from the wrapped model's own per-model
   * `coldCacheStats()` method rather than an injected dep or global singleton.
   */
  private hasModelColdStats(): boolean {
    const model = this.inner as { coldCacheStats?: () => ColdCacheStats };
    return this.deps.coldStats === undefined && typeof model.coldCacheStats === 'function';
  }

  /**
   * The wrapped model's own cold-tier reader (`qwen4_exp`'s `coldCacheStats()`),
   * else the process-wide `core.coldCacheStats()`.
   */
  private modelColdStats(): () => ColdCacheStats | undefined {
    const model = this.inner as { coldCacheStats?: () => ColdCacheStats };
    if (typeof model.coldCacheStats !== 'function') return safeColdStats;
    return () => {
      try {
        return model.coldCacheStats?.();
      } catch {
        return undefined;
      }
    };
  }

  /**
   * Watermark store for cold-tier deltas: per-instance when reading a
   * per-model `coldCacheStats()`, else the shared process-wide store (or an
   * explicitly injected test store).
   */
  private coldWatermarks(): TurnWatermarks {
    return this.hasModelColdStats() ? this.modelColdWatermarks : (this.deps.watermarks ?? SHARED_WATERMARKS);
  }

  private isStateFamily(): boolean {
    const modelType = this.deps.identity?.modelType;
    return modelType !== undefined && COLD_TIER_STATE_FAMILIES.has(modelType);
  }

  /**
   * Read the memory-governor state-tier mode, state-publication counters, and
   * full per-turn delta counters using AT MOST ONE native call per turn boundary.
   * Prefers narrow, zero-syscall `memoryGovernorCounters()` by default, falling
   * back to `memoryGovernorStatus()` only when explicitly injected without
   * `memoryGovernorCounters` or when an older addon omits `memoryGovernorCounters`.
   */
  private readGovernorBundle(opts: {
    needStateStats: boolean;
    needFullCounters: boolean;
    needStateTierMode: boolean;
  }): GovernorBundle {
    const useCounters =
      this.deps.memoryGovernorCounters !== undefined ||
      (this.deps.memoryGovernorStatus === undefined && hasCoreMemoryGovernorCounters());

    let countersRead = false;
    let rawCounters: TurnGovernorCounters | null = null;
    const readCounters = (): TurnGovernorCounters | null => {
      if (!countersRead) {
        countersRead = true;
        if (this.deps.memoryGovernorCounters !== undefined) {
          try {
            rawCounters = this.deps.memoryGovernorCounters() ?? null;
          } catch {
            rawCounters = null;
          }
        } else {
          rawCounters = safeMemoryGovernorCounters();
        }
      }
      return rawCounters;
    };

    let statusRead = false;
    let rawStatus: MemoryGovernorStatus | null = null;
    const readStatus = (): MemoryGovernorStatus | null => {
      if (!statusRead) {
        statusRead = true;
        if (this.deps.memoryGovernorStatus !== undefined) {
          try {
            rawStatus = this.deps.memoryGovernorStatus() ?? null;
          } catch {
            rawStatus = null;
          }
        } else {
          rawStatus = safeMemoryGovernorStatus();
        }
      }
      return rawStatus;
    };

    let stateStats: GovernorTurnStats | null = null;
    if (opts.needStateStats) {
      if (this.deps.governorStats !== undefined) {
        try {
          stateStats = this.deps.governorStats();
        } catch {
          stateStats = null;
        }
      } else if (useCounters) {
        const c = readCounters();
        if (c !== null) {
          stateStats = {
            publicationsRefused: c.publicationsRefused,
            diskStatePublications: c.dflash2DiskPublications,
          };
        }
      } else {
        const s = readStatus();
        if (s !== null) {
          try {
            stateStats = {
              publicationsRefused: s.counters.publicationsRefused,
              diskStatePublications: s.dflash2States.diskStatePublications,
            };
          } catch {
            stateStats = null;
          }
        }
      }
    }

    let fullCounters: TurnGovDeltaRecord | null = null;
    if (opts.needFullCounters) {
      if (this.deps.governorFullStats !== undefined) {
        try {
          fullCounters = this.deps.governorFullStats();
        } catch {
          fullCounters = null;
        }
      } else if (useCounters) {
        const c = readCounters();
        if (c !== null) {
          fullCounters = {
            replans: c.replans,
            resourceSuspensions: c.resourceSuspensions,
            resourceTimeouts: c.resourceTimeouts,
            deniedReservations: c.deniedReservations,
            metalOutOfMemory: c.metalOutOfMemory,
            publicationsRefused: c.publicationsRefused,
          };
        }
      } else {
        const s = readStatus();
        if (s !== null) {
          try {
            fullCounters = {
              replans: s.counters.replans,
              resourceSuspensions: s.counters.resourceSuspensions,
              resourceTimeouts: s.counters.resourceTimeouts,
              deniedReservations: s.deniedReservations,
              metalOutOfMemory: s.counters.metalOutOfMemory,
              publicationsRefused: s.counters.publicationsRefused,
            };
          } catch {
            fullCounters = null;
          }
        }
      }
    }

    let stateTierMode: string | undefined;
    if (opts.needStateTierMode) {
      if (this.deps.stateTierMode !== undefined) {
        try {
          stateTierMode = this.deps.stateTierMode();
        } catch {
          stateTierMode = undefined;
        }
      } else {
        const model = this.inner as { stateTierMode?: () => string };
        if (typeof model.stateTierMode === 'function') {
          try {
            stateTierMode = model.stateTierMode();
          } catch {
            stateTierMode = undefined;
          }
        } else if (useCounters) {
          stateTierMode = readCounters()?.dflash2Disk;
        } else {
          try {
            stateTierMode = readStatus()?.dflash2States.disk.mode;
          } catch {
            stateTierMode = undefined;
          }
        }
      }
    }

    return { stateTierMode, stateStats, fullCounters };
  }

  /** The residency counters' advance since this wrapper's previous record, with the same reset rule as cold. */
  private residencyDeltas(rec: MetricsTraceInput): void {
    const residency = readResidency(this.inner);
    if (residency === null) return;
    const marks = this.residencyMarks;
    for (const key of RESIDENCY_DELTA_FIELDS) {
      const current = residency.counters[key];
      if (current === undefined) continue;
      const since = marks[key];
      rec[key] = since === undefined || current < since ? current : current - since;
      marks[key] = current;
    }
    rec.expertResidency = residency.residency;
    rec.expertSlots = residency.expertSlots;
  }

  private pipelineStats(): PipelineStats | null {
    try {
      return (this.deps.pipelineStats ?? readPipelineStats)();
    } catch {
      return null;
    }
  }

  private readProcessMemory(): ProcessMemoryStats | null {
    try {
      return (this.deps.processMemory ?? safeProcessMemory)();
    } catch {
      return null;
    }
  }

  private buildTurnConfig(
    config: ChatConfig | null | undefined,
    residency: ResidencySnapshot | null,
  ): TurnConfigRecord | undefined {
    const out: TurnConfigRecord = {};
    let hasAny = false;
    const kvFormat = this.deps.kvFormat;
    if (kvFormat === 'fp8' || kvFormat === 'int8' || kvFormat === 'bf16') {
      out.kvFormat = kvFormat;
      out.kvQuant = kvFormat === 'fp8' ? 'fp8_e4m3_ue8m0' : kvFormat === 'int8' ? 'symmetric_int8' : 'none';
      hasAny = true;
    }
    let paged: boolean | undefined;
    if (typeof this.inner.hasBlockPagedCache === 'function') {
      try {
        paged = this.inner.hasBlockPagedCache() === true;
      } catch {
        paged = undefined;
      }
    }
    if (paged !== undefined) {
      out.paged = paged;
      hasAny = true;
      if (paged) {
        const tuning = resolveServerTuningForUsage();
        if (tuning.server_paged_prefill_chunk_size !== undefined) {
          out.pagedPrefillChunk = tuning.server_paged_prefill_chunk_size;
        }
        if (tuning.server_paged_prefill_eval_interval !== undefined) {
          out.pagedPrefillEvalInterval = tuning.server_paged_prefill_eval_interval;
        }
        if (tuning.server_paged_decode_cache_clear_interval !== undefined) {
          out.pagedDecodeCacheClearInterval = tuning.server_paged_decode_cache_clear_interval;
        }
      }
    }
    let maxConcurrent = this.deps.maxConcurrent;
    if (maxConcurrent === undefined && typeof this.inner.maxConcurrentSequences === 'function') {
      try {
        const reported = this.inner.maxConcurrentSequences();
        if (typeof reported === 'number' && Number.isInteger(reported) && reported > 0) {
          maxConcurrent = reported;
        }
      } catch {
        // Ignore model query failures.
      }
    }
    if (typeof maxConcurrent === 'number' && Number.isInteger(maxConcurrent) && maxConcurrent > 0) {
      out.maxConcurrent = maxConcurrent;
      hasAny = true;
    }
    if (this.deps.identity?.variant !== undefined) {
      out.modelVariant = this.deps.identity.variant;
      hasAny = true;
    }
    if (this.deps.identity?.format !== undefined) {
      out.modelFormat = this.deps.identity.format;
      hasAny = true;
    }
    if (residency?.prefillChunkTokens !== undefined) {
      out.nativePrefillChunk = residency.prefillChunkTokens;
      hasAny = true;
    }
    if (config != null) {
      if (typeof config.enableMtp === 'boolean') {
        out.enableMtp = config.enableMtp;
        hasAny = true;
      }
      if (typeof config.mtpDepth === 'number' && Number.isInteger(config.mtpDepth) && config.mtpDepth >= 0) {
        out.mtpDepth = config.mtpDepth;
        hasAny = true;
      }
      if (typeof config.mtpAdaptiveDepth === 'boolean') {
        out.mtpAdaptiveDepth = config.mtpAdaptiveDepth;
        hasAny = true;
      }
      if (typeof config.reuseCache === 'boolean') {
        out.reuseCache = config.reuseCache;
        hasAny = true;
      }
      if (typeof config.reasoningEffort === 'string' && config.reasoningEffort.length > 0) {
        out.reasoningEffort = config.reasoningEffort;
        hasAny = true;
      }
      if (typeof config.temperature === 'number' && Number.isFinite(config.temperature) && config.temperature >= 0) {
        out.temperature = config.temperature;
        hasAny = true;
      }
      if (typeof config.topP === 'number' && Number.isFinite(config.topP) && config.topP >= 0) {
        out.topP = config.topP;
        hasAny = true;
      }
      if (typeof config.topK === 'number' && Number.isInteger(config.topK) && config.topK >= 0) {
        out.topK = config.topK;
        hasAny = true;
      }
    }
    return hasAny ? out : undefined;
  }

  private attachTurnDiagnostics(
    ctx: TurnContext,
    rec: MetricsTraceInput,
    perf: PerformanceMetrics | undefined,
    endGovFull: TurnGovDeltaRecord | null,
  ): void {
    if (perf !== undefined) {
      if (perf.itlMs !== undefined) rec.itlMs = perf.itlMs;
      if (perf.ttftPartsMs !== undefined) rec.ttftPartsMs = perf.ttftPartsMs;
      if (perf.decodeGapCauses !== undefined) rec.decodeGapCauses = perf.decodeGapCauses;
      if (perf.poolGrow !== undefined) rec.poolGrow = perf.poolGrow;
      const prefixMatchSource = enumOf(perf.prefixMatchSource, PREFIX_MATCH_SOURCES);
      if (prefixMatchSource !== undefined) rec.prefixMatchSource = prefixMatchSource;
    }
    const endProcMem = this.readProcessMemory();
    if (endProcMem !== null) {
      const turnMem: TurnMemRecord = {};
      const endMeasured = hasMeasuredRusage(endProcMem);
      if (endMeasured) {
        turnMem.physFootprint = endProcMem.physFootprint;
        if (
          typeof endProcMem.peakPhysFootprint === 'number' &&
          Number.isFinite(endProcMem.peakPhysFootprint) &&
          endProcMem.peakPhysFootprint > 0
        ) {
          turnMem.peakPhysFootprint = endProcMem.peakPhysFootprint;
        }
      }
      if (typeof endProcMem.swapUsed === 'number' && Number.isFinite(endProcMem.swapUsed) && endProcMem.swapUsed >= 0) {
        turnMem.swapUsed = endProcMem.swapUsed;
      }
      if (
        endMeasured &&
        hasMeasuredRusage(ctx.beginProcMem) &&
        typeof ctx.beginProcMem!.diskReadBytes === 'number' &&
        Number.isFinite(ctx.beginProcMem!.diskReadBytes) &&
        ctx.beginProcMem!.diskReadBytes >= 0 &&
        typeof endProcMem.diskReadBytes === 'number' &&
        Number.isFinite(endProcMem.diskReadBytes) &&
        endProcMem.diskReadBytes >= ctx.beginProcMem!.diskReadBytes
      ) {
        turnMem.diskReadBytesDelta = endProcMem.diskReadBytes - ctx.beginProcMem!.diskReadBytes;
      }
      if (
        typeof endProcMem.memorystatusLevel === 'number' &&
        Number.isFinite(endProcMem.memorystatusLevel) &&
        endProcMem.memorystatusLevel >= 0
      ) {
        turnMem.memorystatusLevel = endProcMem.memorystatusLevel;
      }
      if (Object.keys(turnMem).length > 0) rec.turnMem = turnMem;
    }
    if (ctx.beginGovFull !== null && endGovFull !== null) {
      const clamped = (end: number, begin: number): number =>
        Number.isFinite(end) && Number.isFinite(begin) && end >= begin ? Math.floor(end - begin) : 0;
      rec.turnGovDelta = {
        replans: clamped(endGovFull.replans, ctx.beginGovFull.replans),
        resourceSuspensions: clamped(endGovFull.resourceSuspensions, ctx.beginGovFull.resourceSuspensions),
        resourceTimeouts: clamped(endGovFull.resourceTimeouts, ctx.beginGovFull.resourceTimeouts),
        deniedReservations: clamped(endGovFull.deniedReservations, ctx.beginGovFull.deniedReservations),
        metalOutOfMemory: clamped(endGovFull.metalOutOfMemory, ctx.beginGovFull.metalOutOfMemory),
        publicationsRefused: clamped(endGovFull.publicationsRefused, ctx.beginGovFull.publicationsRefused),
      };
    }
    if (ctx.perfMetrics) {
      rec.perfMetrics = true;
      if (perf?.profilePhases !== undefined) rec.profilePhases = perf.profilePhases;
    }
  }

  /**
   * Compare this turn's prompt with the previous successful turn of the same
   * client session, call kind, and cache salt domain. Always updated and
   * emitted on successful turns; message/tool hashes remain strictly in memory.
   */
  private attachPromptReuse(ctx: TurnContext, rec: MetricsTraceInput): void {
    const key = ctx.promptReuseKey;
    if (key === undefined) return;
    const prompt = nonNegInt(rec.promptTokens);
    if (prompt === undefined) return;
    const cached = nonNegInt(rec.cachedTokens) ?? 0;
    const previous = ctx.previousPrompt;
    if (previous !== undefined) {
      rec.prevPromptTokens = previous.promptTokens;
      rec.prevCachedTokens = previous.cachedTokens;
      rec.prevTurnGapMs = Math.max(0, ctx.startMs - previous.endMs);
      rec.prefixReuseLostTokens = Math.max(0, Math.min(previous.promptTokens, prompt) - cached);
      const curr = ctx.promptFingerprint;
      if (
        previous.toolsHash !== undefined &&
        previous.messageHashes !== undefined &&
        curr !== undefined &&
        curr.toolsHash !== undefined &&
        curr.messageHashes !== undefined
      ) {
        if (previous.toolsHash !== curr.toolsHash) {
          rec.prefixPromptDiverged = 'tools';
        } else {
          const prevMsgs = previous.messageHashes;
          const currMsgs = curr.messageHashes;
          const common = Math.min(prevMsgs.length, currMsgs.length);
          let divergeIdx = -1;
          for (let i = 0; i < common; i++) {
            if (prevMsgs[i] !== currMsgs[i]) {
              divergeIdx = i;
              break;
            }
          }
          if (divergeIdx !== -1) {
            rec.prefixPromptDiverged = 'message';
            rec.prefixDivergeMsgIndex = divergeIdx;
          } else if (currMsgs.length < prevMsgs.length) {
            rec.prefixPromptDiverged = 'message';
            rec.prefixDivergeMsgIndex = currMsgs.length;
          } else if (
            previous.truncated !== true &&
            !curr.truncated &&
            previous.sampledMedia !== true &&
            !curr.sampledMedia
          ) {
            rec.prefixPromptDiverged = 'none';
          }
        }
      }
    }
    for (const [entryKey, entry] of this.lastPromptBySession) {
      if (rec.ts - entry.endMs > PROMPT_REUSE_TTL_MS) {
        this.lastPromptBySession.delete(entryKey);
      }
    }
    // Refresh insertion order so recently active sessions are evicted last.
    this.lastPromptBySession.delete(key);
    this.lastPromptBySession.set(key, {
      promptTokens: prompt,
      cachedTokens: cached,
      endMs: rec.ts,
      ...(ctx.promptFingerprint !== undefined &&
      ctx.promptFingerprint.toolsHash !== undefined &&
      ctx.promptFingerprint.messageHashes !== undefined
        ? {
            toolsHash: ctx.promptFingerprint.toolsHash,
            messageHashes: ctx.promptFingerprint.messageHashes,
            truncated: ctx.promptFingerprint.truncated,
            sampledMedia: ctx.promptFingerprint.sampledMedia,
          }
        : {}),
    });
    while (this.lastPromptBySession.size > MAX_PROMPT_REUSE_SESSIONS) {
      const oldest = this.lastPromptBySession.keys().next().value;
      if (oldest === undefined) break;
      this.lastPromptBySession.delete(oldest);
    }
  }

  /** The fields every outcome shares: identity, timing, counts, overlap, memory, phase timers, pipelines. */
  private baseRecord(ctx: TurnContext, snap: TurnProgressSnapshot | null, now = this.now()): MetricsTraceInput {
    const identity = this.deps.identity;
    const meta = ctx.meta;
    const validHandlerStartedAt =
      meta?.handlerStartedAt !== undefined && Number.isFinite(meta.handlerStartedAt) && meta.handlerStartedAt >= 0
        ? meta.handlerStartedAt
        : undefined;
    const startTs = Math.round(validHandlerStartedAt ?? ctx.startMs);
    const rec: MetricsTraceInput = {
      traceId: ctx.traceId,
      ts: now,
      ...(this.procKey !== undefined ? { procKey: this.procKey } : {}),
      ...(Number.isFinite(startTs) && startTs >= 0 ? { startTs } : {}),
      sessionId: ctx.sessionId,
      clientSession: ctx.clientSession,
      clientCall: ctx.clientCall,
      clientTurn: ctx.clientTurn,
      model: this.modelNameOf(ctx),
      modelId: identity?.modelId,
      modelType: identity?.modelType,
      outcome: 'ok',
      endpoint: meta?.endpoint ?? 'other',
      stream: ctx.stream,
      dispatch: ctx.dispatch,
      finishReason: 'other',
      durationMs: Math.max(0, now - ctx.startMs),
      queueMs: meta?.queueMs,
      loadWaitMs: meta?.loadWaitMs,
      resolveMs: meta?.resolveMs,
      preDispatchMs: meta?.preDispatchMs,
      preflightMs: meta?.preflightMs,
      thinkingBudget: ctx.thinkingBudget,
      thinkingBudgetFrom: meta?.thinkingBudgetFrom,
      ...(ctx.thinkingGuard ? { thinkingGuard: true as const } : {}),
      outputCap: ctx.outputCap,
      ctxWindow: this.ctxWindow,
      toolCount: ctx.toolCount,
      imageCount: ctx.imageCount,
      concurrency: ctx.concurrency,
      concurrencyPeak: ctx.concurrencyPeak,
    };
    const sinceHandler =
      validHandlerStartedAt !== undefined ? Math.max(0, ctx.startMs - validHandlerStartedAt) : undefined;
    if (sinceHandler !== undefined) {
      rec.serverPrepMs = Math.max(0, sinceHandler - (meta?.preDispatchMs ?? 0));
    }
    let memory: { activeBytes: number; peakBytes: number; cacheBytes?: number } | undefined;
    try {
      memory = (this.deps.memory ?? safeMemory)();
    } catch {
      memory = undefined;
    }
    if (memory) {
      rec.memActiveBytes = memory.activeBytes;
      rec.memPeakBytes = memory.peakBytes;
      if (memory.cacheBytes !== undefined) rec.memCacheBytes = memory.cacheBytes;
    }
    if (ctx.turnConfig !== undefined) rec.turnConfig = ctx.turnConfig;
    if (snap !== null) {
      rec.waitMs = snap.waitMs;
      rec.slotMs = snap.slotMs;
      rec.slotReason = snap.slotReason ?? snap.lastSlotReason;
      rec.prepareMs = snap.prepareMs;
      rec.setupMs = snap.setupMs;
      rec.decodeElapsedMs = snap.decodeElapsedMs;
      if (typeof snap.prefillOwnMs === 'number' && Number.isFinite(snap.prefillOwnMs) && snap.prefillOwnMs > 0) {
        rec.prefillOwnMs = snap.prefillOwnMs;
      }
      const firstTokenMs = nonNeg(snap.firstTokenMs);
      if (firstTokenMs !== undefined) {
        rec.nativeFirstTokenMs = firstTokenMs;
        if (sinceHandler !== undefined) {
          rec.startToFirstTokenMs = sinceHandler + firstTokenMs;
        }
      }
      if (rec.startTs !== undefined) {
        const decodeElapsed = nonNeg(snap.decodeElapsedMs);
        if (decodeElapsed !== undefined) {
          const sinceDone = nonNeg(snap.sinceDoneMs) ?? 0;
          const rawFirstTokenTs = Math.round(rec.ts - decodeElapsed - sinceDone);
          rec.firstTokenTs = Math.max(rec.startTs, Math.min(rec.ts, rawFirstTokenTs));
          if (rec.startToFirstTokenMs !== undefined) {
            rec.startToFirstTokenMs = Math.max(rec.startToFirstTokenMs, rec.firstTokenTs - rec.startTs);
          }
        } else if (rec.startToFirstTokenMs !== undefined) {
          rec.firstTokenTs = Math.round(rec.startTs + rec.startToFirstTokenMs);
        } else if (rec.nativeFirstTokenMs !== undefined) {
          rec.firstTokenTs = Math.round(rec.startTs + rec.nativeFirstTokenMs);
        }
      }
    }
    const begin = ctx.pipelines;
    const end = begin === null ? null : this.pipelineStats();
    if (begin !== null && end !== null && end.createdServing >= begin.createdServing) {
      rec.pipelinesCreated = end.createdServing - begin.createdServing;
      rec.pipelineCreateMs = Math.max(0, end.servingMs - begin.servingMs);
    }
    return rec;
  }

  /** Remove a turn from the live set, credit its last tokens, and close its lane with the final snapshot. */
  private settle(
    ctx: TurnContext,
    totalTokens: number | undefined,
    snap: TurnProgressSnapshot | null,
    now = this.now(),
  ): void {
    this.liveCtx.delete(ctx);
    if (typeof totalTokens === 'number' && totalTokens > ctx.creditedTokens) {
      COUNTERS.outputTokens += totalTokens - ctx.creditedTokens;
      ctx.creditedTokens = totalTokens;
    }
    this.ledger.close(ctx.work, snap, now, totalTokens, ctx.stream);
    this.lastSettleAt = now;
  }

  /**
   * Diff the end-of-turn counters against the per-field high-water marks and
   * append the record. Rebuilt field by field from the terminal result —
   * never the free-text members — then handed to the allowlisted sink.
   *
   * The SIDECAR diff is its own guard, deliberately not folded into the cold
   * block: the sidecar reader never consults the tier, so it keeps reporting
   * when the tier failed to open — a run with `coldHits: 0` and no tier is
   * exactly when "did the capture even run?" is the question.
   */
  private finishTurn(ctx: TurnContext, final: TurnFinal): void {
    if (ctx.done) return;
    ctx.done = true;
    const sharedMarks = this.deps.watermarks ?? SHARED_WATERMARKS;
    const coldMarks = this.coldWatermarks();
    sharedMarks.live?.delete(ctx);
    coldMarks.liveCold?.delete(ctx);
    const snap = this.readProgress(ctx);
    const endNow = this.now();
    this.settle(ctx, final.numTokens, snap, endNow);
    COUNTERS.ok += 1;
    try {
      const coldStats = this.deps.coldStats ?? this.modelColdStats();
      const sidecarStats = this.deps.sidecarStats ?? safeSidecarStats;
      const rec = this.baseRecord(ctx, snap, endNow);
      rec.outcome = 'ok';
      rec.finishReason = final.finishReason;
      rec.promptTokens = final.promptTokens;
      rec.promptParts = final.promptParts;
      rec.cachedTokens = final.cachedTokens ?? 0;
      this.attachPromptReuse(ctx, rec);
      rec.outputTokens = final.numTokens;
      rec.reasoningTokens = final.reasoningTokens;
      Object.assign(rec, reasoningOutcomeOf(final));
      if (ctx.progress?.stopped === true) rec.toolCallCount = 0;
      else if (Array.isArray(final.toolCalls)) rec.toolCallCount = final.toolCalls.length;
      const perf = final.performance;
      if (perf) {
        rec.ttftMs = perf.ttftMs;
        rec.decodeTps = perf.decodeTokensPerSecond;
        rec.mtpCycles = perf.mtpCycles;
        // mlx-vlm-comparable headline accept rate (committed tokens per cycle).
        rec.mtpMeanAccepted = perf.mtpMeanAcceptedTokensTotal;
        rec.mtpMeanDrafts = perf.mtpMeanAcceptedTokens;
        rec.mtpMeanDepth = perf.mtpMeanDepth;
        rec.mtpAcceptByPos = perf.mtpAcceptanceByPosition;
        const cycles = perf.mtpCycles;
        if (typeof cycles === 'number' && cycles > 0) {
          if (typeof perf.mtpMeanDepth === 'number') {
            rec.mtpProposed = Math.round(perf.mtpMeanDepth * cycles);
            rec.mtpVerifyRows = perf.mtpMeanDepth + 1;
          }
          if (typeof perf.mtpMeanAcceptedTokens === 'number') {
            rec.mtpAcceptedDrafts = Math.round(perf.mtpMeanAcceptedTokens * cycles);
          }
        }
      }
      const measured = measuredPrefillOf(snap);
      if (measured !== undefined) {
        rec.prefillMs = measured.prefillMs;
        rec.prefillTokens = measured.prefillTokens;
      } else if (!ctx.stream && ctx.progress === null && perf) {
        const tps = perf.prefillTokensPerSecond;
        const prompt = final.promptTokens;
        const cached =
          typeof final.cachedTokens === 'number' && Number.isFinite(final.cachedTokens) && final.cachedTokens >= 0
            ? final.cachedTokens
            : 0;
        const prefillToks = Number.isInteger(prompt) && prompt > 0 ? Math.max(0, prompt - Math.min(cached, prompt)) : 0;
        if (typeof tps === 'number' && Number.isFinite(tps) && tps > 0 && prefillToks > 0) {
          rec.prefillMs = (prefillToks / tps) * 1000;
          rec.prefillTokens = prefillToks;
        }
      }
      const isState = this.isStateFamily();
      const endGov = this.readGovernorBundle({
        needStateStats: isState && ctx.governor !== null,
        needFullCounters: ctx.beginGovFull !== null,
        needStateTierMode: isState,
      });
      this.attachTurnDiagnostics(ctx, rec, perf, endGov.fullCounters);
      // One delta per counter field: current minus the LAST record's mark
      // (beginTurn seeds an unmarked field from that turn's own baseline, so
      // the first record reports a real per-turn delta too), then advance
      // the mark. Marks keep overlapping turns from reporting the same
      // increment twice — deltas always chain, never nest — and a counter
      // that RESETS yields its new cumulative value, not a negative.
      const marks = sharedMarks;
      const delta = (mark: Record<string, number>, key: string, current: number | undefined): number | undefined => {
        if (current === undefined) return undefined;
        const since = mark[key];
        // current < mark means the counter reset: the whole new cumulative
        // value is the advance since the reset, not zero and not negative.
        const value = since === undefined || current < since ? current : current - since;
        mark[key] = current;
        return value;
      };
      const cold = coldStats();
      if (cold && ctx.cold) {
        rec.coldHits = delta(coldMarks.cold, 'hits', cold.hits);
        rec.coldMisses = delta(coldMarks.cold, 'misses', cold.misses);
        rec.coldBytesWritten = delta(coldMarks.cold, 'bytesWritten', cold.bytesWritten);
        rec.coldBytesRestored = delta(coldMarks.cold, 'bytesRestored', cold.bytesRestored);
        rec.coldEnqueued = delta(coldMarks.cold, 'enqueued', cold.enqueued);
        rec.coldQueueDrops = delta(coldMarks.cold, 'queueDrops', cold.queueDrops);
        rec.coldEvictions = delta(coldMarks.cold, 'evictions', cold.evictions);
        rec.coldCorruptions = delta(coldMarks.cold, 'corruptions', cold.corruptions);
        rec.coldWriteErrors = delta(coldMarks.cold, 'writeErrors', cold.writeErrors);
        rec.coldRestoreDeclines = delta(coldMarks.cold, 'restoreDeclines', cold.restoreDeclines);
        // Absolutes, not deltas: a dropped write inside an aborted turn (or
        // in the last turn before a crash) can land in a delta attributed to
        // the NEXT record, and one at process end lands in none at all. The
        // cumulative counter observed by each successful turn is what makes
        // "corruptions must be 0" checkable at all (`MAX(total) > 0` over any
        // window) — and "is my cache root broken?" is a question about ever,
        // not about this turn.
        rec.coldCorruptionsTotal = cold.corruptions;
        rec.coldQueueDropsTotal = cold.queueDrops;
        rec.coldWriteErrorsTotal = cold.writeErrors;
        // Cache IDENTITY comes from the END-of-turn snapshot, never the
        // baseline: the tier opens LAZILY on first use, so on a process's
        // first turn the baseline is the all-zero default with
        // `enabled: false` and an empty root. Canonicalized here — in the
        // writer — so the dashboard never has to match whatever spelling Rust
        // happened to construct.
        rec.coldEnabled = cold.enabled;
        // ONE emptiness test, applied to the CANONICAL value. Gating on the
        // raw native string used a DIFFERENT test from the one
        // `canonicalCacheRoot` applies (it trims), so a whitespace-only root
        // passed `length > 0` here and canonicalized to `''` — which
        // `MetricsTrace.record` then dropped, leaving a row that says the
        // tier was ON while carrying no root at all.
        if (cold.enabled) {
          const canonicalRoot = canonicalCacheRoot(cold.root);
          if (canonicalRoot.length > 0) rec.coldRoot = canonicalRoot;
        }
      }
      if (isState) {
        const mode = enumOf(endGov.stateTierMode, STATE_TIER_MODES);
        if (mode !== undefined) rec.stateTier = mode;
        const gov = endGov.stateStats;
        if (gov !== null && ctx.governor !== null) {
          const govMarks = (marks.governor ??= {});
          const governorDelta = (
            key: (typeof GOVERNOR_DELTA_KEYS)[number],
            current: number | undefined,
          ): number | undefined => {
            if (typeof current !== 'number' || !Number.isFinite(current) || current < 0) return undefined;
            const since = govMarks[key];
            // Governor counters sum over currently registered models, so a drop
            // reflects a model unload rather than a zero-reset. Never invent
            // `current` as a phantom delta; emit 0 and re-baseline to `current`
            // so the next increment registers accurately.
            const value = since === undefined || current < since ? 0 : current - since;
            govMarks[key] = current;
            return value;
          };
          const refusedDelta = governorDelta('publicationsRefused', gov.publicationsRefused);
          rec.statePublicationsRefused = refusedDelta;
          rec.stateDiskPublications = governorDelta('diskStatePublications', gov.diskStatePublications);
          if (
            typeof gov.publicationsRefused === 'number' &&
            Number.isFinite(gov.publicationsRefused) &&
            gov.publicationsRefused >= 0
          ) {
            const prevTotal = govMarks.publicationsRefusedTotal ?? 0;
            const monotonicTotal = Math.max(prevTotal + (refusedDelta ?? 0), gov.publicationsRefused);
            govMarks.publicationsRefusedTotal = monotonicTotal;
            rec.statePublicationsRefusedTotal = monotonicTotal;
          }
        }
      }
      const sidecar = sidecarStats();
      if (sidecar && ctx.sidecar) {
        rec.coldSidecarCaptureReached = delta(marks.sidecar, 'captureReached', sidecar.captureReached);
        rec.coldSidecarChainEmpty = delta(marks.sidecar, 'chainEmpty', sidecar.chainEmpty);
        rec.coldSidecarBoundarySkips = delta(marks.sidecar, 'boundarySkips', sidecar.boundarySkips);
        rec.coldSidecarAlreadyPersisted = delta(marks.sidecar, 'alreadyPersisted', sidecar.alreadyPersisted);
        rec.coldSidecarEnqueued = delta(marks.sidecar, 'enqueued', sidecar.enqueued);
        rec.coldSidecarQueueDrops = delta(marks.sidecar, 'queueDrops', sidecar.queueDrops);
        rec.coldSidecarInstalled = delta(marks.sidecar, 'installed', sidecar.installed);
      }
      this.residencyDeltas(rec);
      this.trace.record(rec);
      if (
        ctx.clientCall === 'turn' &&
        ctx.clientSession !== undefined &&
        final.promptParts !== undefined &&
        !metricsEnvDisabled()
      ) {
        writeContextSizes(this.deps.contextDir ?? contextSizesDir(), ctx.clientSession, {
          traceId: rec.traceId,
          ts: rec.ts,
          promptTokens: final.promptTokens,
          outputTokens: final.numTokens,
          parts: final.promptParts,
        });
      }
    } catch {
      // Telemetry is best-effort; a broken recorder must never break inference.
    }
    notifyEdge();
  }

  /**
   * Record an `error` or `cancelled` turn. Cold marks advance exactly as
   * {@link discardTurn} does; the record carries no cold fields, but it
   * carries the residency deltas, so the next turn does not inherit them.
   *
   * The live progress read comes first: a `finish_error` turn is recorded
   * inside the stream loop, before the bridge clears the reader, so the
   * captured snapshot is still null there.
   */
  private recordFailure(
    ctx: TurnContext,
    outcome: 'error' | 'cancelled',
    errorKind?: TurnErrorKind,
    final?: TurnFinal,
    errorCode?: string,
  ): void {
    if (ctx.done) return;
    const snap = this.readProgress(ctx);
    const endNow = this.now();
    const endGov = this.readGovernorBundle({
      needStateStats: ctx.governor !== null,
      needFullCounters: ctx.beginGovFull !== null,
      needStateTierMode: false,
    });
    this.discardTurn(ctx, endGov.stateStats);
    const total = final !== undefined ? final.numTokens : snap?.generatedTokens;
    this.settle(ctx, total, snap, endNow);
    COUNTERS[outcome] += 1;
    try {
      const rec = this.baseRecord(ctx, snap, endNow);
      rec.outcome = outcome;
      rec.finishReason = outcome === 'cancelled' ? 'cancelled' : 'error';
      if (outcome === 'error') {
        rec.errorKind = errorKind;
        if (errorCode !== undefined) rec.errorCode = errorCode;
      }
      rec.failPhase = failPhaseOf(snap);
      if (final !== undefined) {
        rec.promptTokens = final.promptTokens;
        rec.cachedTokens = final.cachedTokens;
        rec.outputTokens = final.numTokens;
        rec.reasoningTokens = final.reasoningTokens;
        Object.assign(rec, reasoningOutcomeOf(final));
        if (Array.isArray(final.toolCalls)) rec.toolCallCount = final.toolCalls.length;
      } else if (snap !== null) {
        rec.outputTokens = snap.generatedTokens;
        rec.cachedTokens = snap.cachedTokens;
        if (snap.cachedTokens !== undefined && snap.prefillTotal !== undefined) {
          rec.promptTokens = snap.cachedTokens + snap.prefillTotal;
        }
      }
      if (snap !== null) rec.prefillDoneTokens = snap.prefillDone;
      this.attachTurnDiagnostics(ctx, rec, final?.performance, endGov.fullCounters);
      this.residencyDeltas(rec);
      this.trace.record(rec);
    } catch {
      // Telemetry is best-effort; a broken recorder must never break inference.
    }
    notifyEdge();
  }

  private readProgress(ctx: TurnContext): TurnProgressSnapshot | null {
    try {
      return ctx.progress?.read?.() ?? ctx.progress?.last ?? null;
    } catch {
      return ctx.progress?.last ?? null;
    }
  }

  /** Close a turn that is retried elsewhere and must not be recorded. */
  private rerouteTurn(ctx: TurnContext): void {
    if (ctx.done) return;
    const snap = this.readProgress(ctx);
    this.discardTurn(ctx);
    this.settle(ctx, undefined, snap);
    notifyEdge();
  }

  /**
   * Close the cold accounting of a turn that carries no cold fields: thrown,
   * aborted, errored, rerouted, or ended on a stream that yielded no
   * successful terminal event. Its cold/sidecar
   * increments are real process advances — leaving the marks stale would
   * fold them into the NEXT recorded turn's delta, attributing a failed
   * turn's cache activity to whoever records next. Advancing the marks
   * without attributing consumes the increment: uncommitted turns stay
   * unattributed on purpose.
   *
   * The advance is floored per field at the oldest OTHER live turn's begin
   * snapshot: increments that could still belong to a survivor's window are
   * left for it. A dead-owner rule keyed on the counter's current value alone
   * would eat a concurrent success's own increments and undercount.
   */
  private discardTurn(ctx: TurnContext, preReadGovernor?: GovernorTurnStats | null): void {
    if (ctx.done) return;
    ctx.done = true;
    try {
      const marks = this.deps.watermarks ?? SHARED_WATERMARKS;
      const coldMarks = this.coldWatermarks();
      marks.live?.delete(ctx);
      coldMarks.liveCold?.delete(ctx);
      // Field-wise floor: the oldest surviving turn's begin baseline for the
      // SAME counter struct (cold and sidecar share field names like
      // `enqueued`), so that turn's whole window stays reportable. Cold uses
      // `coldMarks.liveCold` so live turns on models with per-model
      // `coldCacheStats()` never floor process-wide cold watermarks.
      const advance = (
        liveSet: Iterable<{ cold?: ColdCacheStats; sidecar?: ColdSidecarStats }> | undefined,
        mark: Record<string, number>,
        key: string,
        which: 'cold' | 'sidecar',
        current: number | undefined,
      ): void => {
        if (current === undefined) return;
        let floor = current;
        if (liveSet) {
          for (const live of liveSet) {
            const begin = (live[which] as Record<string, unknown> | null | undefined)?.[key];
            if (typeof begin === 'number' && begin < floor) floor = begin;
          }
        }
        mark[key] = Math.max(mark[key] ?? floor, floor);
      };
      const cold = (this.deps.coldStats ?? this.modelColdStats())();
      if (cold) {
        for (const key of COLD_DELTA_KEYS) advance(coldMarks.liveCold, coldMarks.cold, key, 'cold', cold[key]);
      }
      const sidecar = (this.deps.sidecarStats ?? safeSidecarStats)();
      if (sidecar) {
        for (const key of SIDECAR_DELTA_KEYS) advance(marks.live, marks.sidecar, key, 'sidecar', sidecar[key]);
      }
      if (ctx.governor !== null) {
        const gov =
          preReadGovernor !== undefined
            ? preReadGovernor
            : this.readGovernorBundle({
                needStateStats: true,
                needFullCounters: false,
                needStateTierMode: false,
              }).stateStats;
        if (gov !== null) {
          const govMarks = (marks.governor ??= {});
          for (const key of GOVERNOR_DELTA_KEYS) {
            const current = gov[key];
            if (typeof current !== 'number' || !Number.isFinite(current) || current < 0) continue;
            let floor = current;
            if (marks.live) {
              for (const live of marks.live) {
                const begin = live.governor?.[key];
                if (typeof begin === 'number' && Number.isFinite(begin) && begin >= 0 && begin < floor) {
                  floor = begin;
                }
              }
            }
            const prev = govMarks[key];
            // Governor sums drop when another model unloads: re-baseline downward
            // to `floor` instead of sticking at the pre-unload mark, while still
            // flooring at surviving live turns and keeping `publicationsRefusedTotal`
            // monotonic.
            const next = prev === undefined || current < prev ? floor : Math.max(prev, floor);
            govMarks[key] = next;
            if (key === 'publicationsRefused') {
              const consumed = prev !== undefined && next > prev ? next - prev : 0;
              const prevTotal = govMarks.publicationsRefusedTotal ?? 0;
              govMarks.publicationsRefusedTotal = Math.max(prevTotal + consumed, next);
            }
          }
        }
      }
    } catch {
      // Best-effort; a broken stat reader must never break inference.
    }
  }

  /** The shared body of the three non-streaming dispatch entry points. */
  private async dispatch(
    kind: DispatchKind,
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
  ): Promise<ChatResult> {
    const ctx = this.beginTurn(config, messages, kind, false, signal, undefined);
    const effectiveConfig =
      ctx?.perfMetrics === true && config?.perfMetrics !== true ? { ...config, perfMetrics: true } : config;
    try {
      const result = await this.inner[kind](messages, effectiveConfig, signal);
      if (ctx !== null) {
        if (result.finishReason !== 'error') this.finishTurn(ctx, result);
        else this.recordFailure(ctx, 'error', 'finish_error', result);
      }
      return result;
    } catch (err) {
      if (ctx !== null) this.settleThrown(ctx, err, signal);
      throw err;
    }
  }

  /**
   * A media-held restart is retried by `ChatSession` through
   * `chatSessionStart`; recording it would invent a failure.
   */
  private settleThrown(ctx: TurnContext, err: unknown, signal: AbortSignal | undefined): void {
    if (isMediaHeldRestartError(err)) this.rerouteTurn(ctx);
    else if (signal?.aborted === true) this.recordFailure(ctx, 'cancelled');
    else this.recordFailure(ctx, 'error', 'exception', undefined, errorCodeOf(err));
  }

  /** The shared body of the three streaming dispatch entry points. */
  private async *streamDispatch(
    kind: StreamDispatchKind,
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
    control?: ChatStreamControl,
  ): AsyncGenerator<ChatStreamEvent> {
    const ctx = this.beginTurn(config, messages, kind, true, signal, control);
    const effectiveConfig =
      ctx?.perfMetrics === true && config?.perfMetrics !== true ? { ...config, perfMetrics: true } : config;
    let thrown: { err: unknown } | null = null;
    try {
      for await (const event of this.inner[kind](messages, effectiveConfig, signal, ctx?.progress ?? control)) {
        if (ctx !== null && event.done) {
          if (event.finishReason !== 'error') this.finishTurn(ctx, event);
          else this.recordFailure(ctx, 'error', 'finish_error', event);
        }
        yield event;
      }
    } catch (err) {
      thrown = { err };
      throw err;
    } finally {
      if (ctx !== null && !ctx.done) {
        // A stream that ends with no terminal event and no throw was
        // abandoned by its consumer or aborted.
        if (thrown !== null) this.settleThrown(ctx, thrown.err, signal);
        else this.recordFailure(ctx, 'cancelled');
      }
    }
  }

  chatSessionStart(messages: ChatMessage[], config?: ChatConfig | null, signal?: AbortSignal): Promise<ChatResult> {
    return this.dispatch('chatSessionStart', messages, config, signal);
  }

  chatSessionContinue(messages: ChatMessage[], config?: ChatConfig | null, signal?: AbortSignal): Promise<ChatResult> {
    return this.dispatch('chatSessionContinue', messages, config, signal);
  }

  chatSessionContinueTool(
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
  ): Promise<ChatResult> {
    return this.dispatch('chatSessionContinueTool', messages, config, signal);
  }

  chatStreamSessionStart(
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
    control?: ChatStreamControl,
  ): AsyncGenerator<ChatStreamEvent> {
    return this.streamDispatch('chatStreamSessionStart', messages, config, signal, control);
  }

  chatStreamSessionContinue(
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
    control?: ChatStreamControl,
  ): AsyncGenerator<ChatStreamEvent> {
    return this.streamDispatch('chatStreamSessionContinue', messages, config, signal, control);
  }

  chatStreamSessionContinueTool(
    messages: ChatMessage[],
    config?: ChatConfig | null,
    signal?: AbortSignal,
    control?: ChatStreamControl,
  ): AsyncGenerator<ChatStreamEvent> {
    return this.streamDispatch('chatStreamSessionContinueTool', messages, config, signal, control);
  }

  resetCaches(): void | Promise<void> {
    this.lastPromptBySession.clear();
    return this.inner.resetCaches();
  }
}
