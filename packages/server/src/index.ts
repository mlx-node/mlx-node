/**
 * @mlx-node/server -- OpenAI Responses + Anthropic Messages server for MLX models.
 *
 * Exposes loaded models via `POST /v1/responses`, `POST /v1/messages`, and
 * `GET /v1/models`, in both streaming (SSE) and non-streaming modes.
 */

export { createServer, DEFAULT_MAX_QUEUE_DEPTH_PER_MODEL } from './server.js';
export type { CloseOptions, CloseResult, ServerConfig, ServerInstance } from './server.js';

/**
 * Readiness reporting. `deriveHealthStatus` is pure — a supervisor can reuse
 * it to classify a `ServerHealth` body fetched over HTTP.
 */
export { createHealthReporter, deriveHealthStatus, toMinimalHealth } from './health.js';
export type {
  HealthReporterDeps,
  HealthStatusInputs,
  ModelLoadRecord,
  ResidentKvStatus,
  ServerHealth,
  ServerHealthMinimal,
  ServerHealthStatus,
} from './health.js';

/** The weights' idle release (Splash `--idle-release`) and `POST /v1/memory/release`. */
export { createWeightResidency, WEIGHT_RELEASE_RETRY_MS } from './weight-residency.js';
export type { WeightResidency, WeightResidencyOptions, WeightsSnapshot } from './weight-residency.js';
export type { MemoryReleaseAnswer } from './endpoints/memory-release.js';

export { ModelWorkCoordinator } from './model-work-coordinator.js';
export type { ModelLoadOutcome } from './model-work-coordinator.js';
export type { GuardedLoadDeps, LoadModelOptions } from './load-model.js';

/**
 * Internal helpers re-exported for unit testing only. Not part of the
 * supported public API — names may change without notice.
 */
export { parseEnvSeconds as __parseEnvSeconds, parseEnvPositiveInt as __parseEnvPositiveInt } from './server.js';
export {
  createIdleSweeper as __createIdleSweeper,
  parseIdleClearCacheEnv as __parseIdleClearCacheEnv,
  DEFAULT_IDLE_CLEAR_CACHE_MS as __DEFAULT_IDLE_CLEAR_CACHE_MS,
} from './idle-sweeper.js';
export type { IdleSweeper } from './idle-sweeper.js';

export { createHandler } from './handler.js';
export type { HandlerOptions } from './handler.js';

export { ModelRegistry } from './registry.js';
export type { ServableModel, ModelEntry, ModelRegistryOptions, RegisterOptions } from './registry.js';

export {
  PerfMetricsRegistry,
  PERF_METRICS_MAX_BODY_BYTES,
  PERF_METRICS_MAX_ENTRIES,
  PERF_METRICS_MAX_SESSION_IDS,
  PERF_METRICS_TTL_MS,
} from './perf-metrics-registry.js';
export type { PerfMetricsRegistryOptions, PerfMetricsSetResult } from './perf-metrics-registry.js';

export { QueueFullError, SessionRegistry } from './session-registry.js';
export type { PreDispatchAdmission, SessionLookupResult, SessionRegistryOptions } from './session-registry.js';
export { resolveServerTuningForUsage } from './timing.js';
// NOTE: `__resetPromptCacheKeyNonceForTests` is intentionally NOT
// re-exported here. It is a test-only helper that nukes the module-
// scoped HMAC nonce (and the once-per-process single-tenant warning
// flag); exposing it on the public surface would let downstream
// consumers invalidate every live tier-2 entry with one call. Tests
// import it from the deep path
// `packages/server/src/session-registry.js` instead.

export type { PublicModelEntry } from './handler.js';

export type {
  ResponsesAPIRequest,
  ResponseObject,
  ResponseUsage,
  ResponseError,
  InputItem,
  InputMessage,
  InputFunctionCall,
  InputFunctionCallOutput,
  OutputItem,
  MessageOutputItem,
  ReasoningOutputItem,
  FunctionCallOutputItem,
  OutputTextPart,
  SummaryTextPart,
  ResponsesToolDefinition,
  ContentPart,
  InputTextPart,
  StreamEvent,
} from './types.js';

export type {
  AnthropicCountTokensRequest,
  AnthropicCountTokensResponse,
  AnthropicMessagesRequest,
  AnthropicMessagesResponse,
  AnthropicMessage,
  AnthropicContentBlock,
  AnthropicTextContentBlock,
  AnthropicImageContentBlock,
  AnthropicToolResultContentBlock,
  AnthropicToolUseContentBlock,
  AnthropicThinkingContentBlock,
  AnthropicToolDefinition,
  AnthropicToolChoice,
  AnthropicResponseContent,
  AnthropicResponseTextBlock,
  AnthropicResponseThinkingBlock,
  AnthropicResponseToolUseBlock,
  AnthropicUsage,
  AnthropicStreamEvent,
  AnthropicMessageStartEvent,
  AnthropicContentBlockStartEvent,
  AnthropicContentBlockDeltaEvent,
  AnthropicContentBlockStopEvent,
  AnthropicMessageDeltaEvent,
  AnthropicMessageStopEvent,
  AnthropicDelta,
  AnthropicTextDelta,
  AnthropicThinkingDelta,
  AnthropicInputJsonDelta,
  SystemBlock,
} from './types-anthropic.js';

export { writeSSEEvent, beginSSE, endSSE, activeSSEStreamCount } from './streaming.js';

export { AudioRegistry } from './audio-registry.js';
export type { AudioModel, AsrModel, AsrStream } from './audio-registry.js';
export type { AudioServiceOptions } from './audio-service.js';

export type { RerankServiceOptions } from './rerank-service.js';
export { RerankRegistry } from './rerank-registry.js';
