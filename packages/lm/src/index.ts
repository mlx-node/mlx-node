/**
 * @mlx-node/lm - High-level inference API for MLX models
 *
 * This package provides everything needed for model loading and inference,
 * aligned with Python's mlx-lm library.
 *
 * @example
 * ```typescript
 * import { loadModel, Qwen3Model } from '@mlx-node/lm';
 *
 * const model = await loadModel('./models/qwen3-0.6b');
 * const result = await model.generate([{ role: 'user', content: 'Hello!' }]);
 * ```
 */

// Model classes (for inference)
export { Qwen3Model, Qwen3MoeModel } from './stream.js';
export type { Qwen3MoeConfig, Qwen3MoeContextLimits } from '@mlx-node/core';

// Gemma4 models
export { Gemma4Model } from './stream.js';

// Muse-Glimmer models
export { MuseGlimmerModel } from './stream.js';

// Embedding models
export { HarrierModel } from '@mlx-node/core';
export { Qwen35Model } from './stream.js';
export type { Qwen35Config, Qwen35ContextLimits } from '@mlx-node/core';

// LFM2 models
export { Lfm2Model } from './stream.js';
export { LFM2_CONFIGS, getLfm2Config } from './models/lfm2-configs.js';

// MoE variant
export { Qwen35MoeModel } from './stream.js';
export { Qwen4ExpModel } from './stream.js';
export type { Qwen4ExpContextLimits, Qwen4ExpLoadOptions, Qwen4ExpResidencyInfo } from '@mlx-node/core';
export type { Qwen35MoeConfig } from '@mlx-node/core';

// DeepSeek-V4.1 Flash (GGUF, SSD-streamed experts)
export { DeepseekV41Model } from './stream.js';
export type { DeepseekV41ContextLimits, DeepseekV41ResidencyInfo, DeepseekV41TurnTokenIds } from '@mlx-node/core';

// Hy4-flash (GGUF, SSD-streamed experts)
export { HyV4FlashModel } from './stream.js';
export type {
  HyV4FlashContextLimits,
  HyV4FlashLoadOptions,
  HyV4FlashResidencyInfo,
  HyV4FlashTurnTokenIds,
} from '@mlx-node/core';

// Inkling-2-Mini (hybrid SWA/Global + ShortConv + Looped MoE, GGUF + PE-Lang vision)
export { Inkling2Model } from './stream.js';
export type { Inkling2ContextLimits, Inkling2LoadOptions } from '@mlx-node/core';

// Mistral 5 / NemoChonk (hybrid GDP + DSA + Latent Shortcut MXFP4 MoE + Pixtral vision)
export { NemoChonkModel } from './stream.js';
export type { NemoChonkConfigJs, NemoChonkContextLimits, NemoChonkLoadOptions } from '@mlx-node/core';
// Nemotron H models
//
// The config/limits types ship alongside the class for the same reason
// Qwen3.5's do: `NemotronHModel` exposes both `getConfig()` and
// `contextLimits()`, and without these exports a consumer cannot name
// either return type. (`MuseGlimmerModel` above deliberately exports no
// config type — that wrapper has no `getConfig()` at all.)
export { NemotronHModel } from './stream.js';
export type { NemotronHConfig, NemotronHContextLimits } from '@mlx-node/core';

// K2-Horizon models (IFM; compressed-tensors FP8 → mxfp8 via `mlx convert`)
export { K2HorizonModel } from './stream.js';
export type { K2HorizonConfig, K2RopeParameters } from '@mlx-node/core';

// Fish Audio Realtime1-Mini-Thinker (`fish_omni`: causal audio encoder + Qwen3.5-35B-A3B MoE)
export { FishOmniModel } from './stream.js';
export { FishOmniAudioSession } from '@mlx-node/core';
export type { FishOmniConfigNapi, FishOmniContextLimits, FishOmniStreamStepResult } from '@mlx-node/core';

// Memory hygiene: most management is automatic — the decode loop
// inside `@mlx-node/core` calls `mlx_clear_cache()` every 256 generated
// tokens to prevent unbounded free-pool growth during long
// generations, and `MLX_CACHE_LIMIT_GB` auto-tunes the Metal pool cap
// at model load. Across-request drains are handled by the
// `@mlx-node/server` idle sweeper (see `packages/server/src/idle-sweeper.ts`):
// a single `clearCache()` fires after `idleClearCacheMs` of HTTP
// inactivity once the in-flight request counter has returned to zero.
// `memoryStats()` is re-exported as a read-only observability hook for
// dashboards / debugging.
//
// `clearCache()` is DELIBERATELY not re-exported here: the native impl
// routes through MLX's no-arg `synchronize()` which waits only on the
// default stream, so calling it while a decode runs on a model's
// custom stream risks racing live Metal command buffers. The only
// safe caller today is `@mlx-node/server`'s idle sweeper (fires after
// the in-flight request counter hits zero AND — for hot-load flows —
// outside any `withSuspendedDrains()` bracket). Admin / cron code that
// reaches for a manual drain should deep-import from `@mlx-node/core`
// directly and read the `@internal` caveat there.
export { memoryStats } from '@mlx-node/core';
export { ClefModel } from './clef.js';
export type { ClefRequest, ClefQuestion, ClefResult, ClefAnswer, DecisionModel } from './clef-types.js';
export { ClairicModel } from './clairic.js';
export * from './clairic-types.js';

// Unified Chat API types (shared by Qwen3, Qwen3.5, Qwen3.5 MoE)
export type {
  ChatConfig,
  ChatResult,
  ChatMessage,
  PrefixBreakpointHint,
  ToolCallResult,
  PerformanceMetrics,
  ItlStall,
  ItlStats,
  TurnTtftPartsMs,
  TurnDecodeGapCauses,
} from '@mlx-node/core';

// Streaming chat API
export type { ChatStreamDelta, ChatStreamFinal, ChatStreamEvent, ChatStreamControl } from './stream.js';
// Internal: exported for testing the callback-to-AsyncGenerator bridge
// Not part of the public API — may change without notice.
// `_runChatStream` is the generic adapter used by every model wrapper
// (and the VLM package's QianfanOCR wrapper) to turn a callback-based
// native stream into an `AsyncGenerator<ChatStreamEvent>`.
// `makeStreamingModel` is the factory that builds each family's wrapper
// subclass from its native class; the VLM package reuses it to build
// `QianfanOCRModel`.
export { _runChatStream, getLoadedModelPath, makeStreamingModel } from './stream.js';
export type { NativeStreamingInstance, NativeStreamingMethod, StreamingInstance, StreamingModel } from './stream.js';
// Cross-model chat session wrapper (see chat-session.ts for design notes).
// `SessionCapableModel` is the structural interface matched by every
// generative model wrapper and used as the upper-bound for
// `ChatSession<M>`; exported so the VLM wrapper can pin a compile-time
// conformance assertion.
export {
  ChatSession,
  ContextCapacityError,
  ImageProcessingError,
  contextLane,
  countPromptTokens,
  isCapacityExhaustedError,
  isContextCapacityError,
  isImageProcessingError,
  isMediaHeldRestartError,
  isMetalOutOfMemoryError,
  isResourceTimeoutError,
  mtpAutoDefaultAllowed,
  mtpOnByDefault,
  retryableErrorCode,
  selectCommittedStreamText,
  validateRequestImages,
  validateRequestImagesAsync,
} from './chat-session.js';
export { ToolCallTagBuffer, longestSuffixPrefixOverlap } from './tool-call-buffer.js';
export type {
  ChatSessionOptions,
  ContextLane,
  SendOptions,
  SessionCapableModel,
  SessionContextLimits,
  ValidateRequestImagesOptions,
} from './chat-session.js';

// Model utilities (TypeScript-only)
export {
  type Qwen3Config,
  QWEN3_CONFIGS,
  type GenerationResult,
  type GenerationConfig,
  getQwen3Config,
} from './models/qwen3-configs.js';

// Model loading & runtime capabilities
export { getRuntimeCapabilities, queryFreeDeviceMemoryBytes, type RuntimeCapabilities } from '@mlx-node/core';
export {
  loadModel,
  loadSession,
  detectModelType,
  supportsAutomaticDFlash2,
  type LoadableModel,
  type TrainableModel,
  type LoadModelOptions,
} from './models/model-loader.js';

// Native-free per-family registration data (also published as the
// `@mlx-node/lm/family-data` subpath for consumers that must not dlopen the
// addon; see family-data.ts).
export {
  CHAT_FAMILY_IDS,
  chatFamilyIdFor,
  defaultThinkingBudgetForEffort,
  FAMILY_LOAD_OPTION_SPECS,
  familyDataFor,
  familyTraitsFor,
  FAMILY_ROWS,
  filterFamilyLoadOptions,
  GEMMA4_SAMPLING_DEFAULTS,
  HY_V4_FLASH_SAMPLING_DEFAULTS,
  INKLING2_SAMPLING_DEFAULTS,
  K2_SAMPLING_DEFAULTS,
  launchPresetFor,
  LFM2_SAMPLING_DEFAULTS,
  matchFamily,
  MODEL_FAMILY_DATA,
  MUSE_GLIMMER_SAMPLING_DEFAULTS,
  NEMOCHONK_SAMPLING_DEFAULTS,
  NEMOTRON_SAMPLING_DEFAULTS,
  NON_GENERATIVE_FAMILY_IDS,
  QWEN3_NON_THINKING_SAMPLING_DEFAULTS,
  QWEN35_SAMPLING_DEFAULTS,
  QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
  QWEN4_EXP_SAMPLING_DEFAULTS,
  QWEN_SAMPLING_DEFAULTS,
  hasQwen38ReasoningEffortTemplate,
  hasQwen4ReasoningEffortTemplate,
  rawModelTypeToCanonical,
  reasoningEffortsFor,
  validateFamilyLoadOptions,
  type ChatFamilyId,
  type FamilyLoadOptionFlag,
  type FamilyLoadOptions,
  type FamilyStreamOpts,
  type FamilyThinkingLevelMap,
  type FamilyTraits,
  type GatedLoadOptionKey,
  type LaunchPreset,
  type ModelFamilyData,
  type ModelFamilyKind,
  type ModelType,
  type ReasoningEffortLevel,
  type ReasoningEffortOption,
  type ReasoningEffortsOptions,
  type TrainableFamilyId,
} from './family-data.js';

export { PagedConfigOverrideManager, type PagedConfigOverrideManagerOptions } from './models/paged-config-override.js';

export { QWEN35_CONFIGS, getQwen35Config } from './models/qwen3_5-configs.js';

// Tool calling utilities
export * from './tools/index.js';

// Profiling API
export { enableProfiling, disableProfiling } from './profiling.js';
export {
  ggufSplitPrefixPartNames,
  isGgufCompanionName,
  isGgufDraftName,
  isGgufEngramName,
  parseGgufFileName,
  pickGgufDraft,
  pickGgufEngramName,
  type GgufDraftChoice,
  type GgufFileName,
} from './model-discovery.js';

// Speculative draft companion metadata
export {
  HY4_FLASH_DFLY2_B6,
  INKLING2_DFLASH2,
  MUSE_GLIMMER_15_ASSISTANT,
  MUSE_GLIMMER_15_INT4_ASSISTANT,
  MUSE_GLIMMER_15_NVFP4_ASSISTANT,
  QWEN36_MOE_DFLASH2,
  QWEN38_DFLASH2,
  QWEN38_FLASH_NEXT_DFLASH2,
  QWEN4_35B_DFLASH2,
  type DraftCompanion,
} from './draft-companion.js';

export {
  isValidMuseDFlashGgufSync,
  parseMuseTargetGeometryFromConfig,
  type MuseDFlashTargetGeometry,
} from './gguf-metadata.js';
