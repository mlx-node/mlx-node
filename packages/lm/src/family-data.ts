/**
 * Native-free per-family registration rows plus the pure `matchFamily`
 * detection they drive.
 *
 * This module must stay free of native runtime imports: it is
 * re-exported through the native-free `@mlx-node/agent/catalog` subpath to the
 * dashboard viewer process, which must never dlopen the Metal addon.
 * `packages/agent/__test__/catalog-native-free.test.ts` gates that contract.
 */

import type { ChatConfig } from '@mlx-node/core';
import { rerankerFamilies } from '@mlx-node/rerank/families';

export type ModelFamilyKind = 'trainable' | 'loadable' | 'embedding' | 'vlm' | 'decision' | 'rerank';

export interface NormalizedModelConfig {
  readonly usesDefaultModelType: boolean;
  readonly rawModelType: string | undefined;
  readonly textModelType: string | undefined;
  readonly rawModelTypeLabel: string;
  readonly architectures: ReadonlySet<string>;
  readonly hasAudioDecoder?: boolean;
  readonly isMistral5Params?: boolean;
}

export interface ModelConfigMatchContext extends NormalizedModelConfig {
  readonly modelType: string | undefined;
}

export interface ModelConfigMatcher {
  /** Exact raw `config.json` model_type values owned by this family. */
  readonly rawModelTypes: readonly string[];
  /** Optional higher-priority architecture probe for shared or absent model_type values. */
  readonly architectureProbe?: (config: ModelConfigMatchContext) => boolean;
  /** Optional exclusion predicate to reject incompatible checkpoints sharing a model_type or architecture. */
  readonly exclude?: (config: ModelConfigMatchContext) => boolean;
}

/**
 * The agent's thinking-level map shape. Declared here so the registry row
 * owns it; consumed by `AgentModelConfig.thinkingLevelMap` in
 * `packages/agent/src/models.ts`.
 */
export interface FamilyThinkingLevelMap {
  readonly off?: string | null;
  readonly minimal?: string | null;
  readonly low?: string | null;
  readonly medium?: string | null;
  readonly high?: string | null;
  readonly xhigh?: string | null;
  readonly max?: string | null;
}

/**
 * Canonical reasoning-effort wire levels accepted by both `mlx-node` and
 * `mlx-agent` (`grok-build`) over `/v1/messages` `extra_body.reasoning_effort`.
 *
 * `'minimal'` is intentionally excluded: `mlx-agent`'s `to_messages_extra_body`
 * drops `minimal` instead of forwarding it in `extra_body.reasoning_effort`.
 */
export type ReasoningEffortLevel = 'none' | 'low' | 'medium' | 'high' | 'xhigh' | 'max';

/**
 * One selectable reasoning-effort option advertised on `GET /v1/models`
 * (`reasoning_efforts`) and parsed by `mlx-agent` (`parse_reasoning_effort_options`).
 *
 * Exactly one option per family carries `default: true` so `mlx-agent`'s
 * `derive_reasoning_effort_fields` selects the model's native default instead
 * of falling back to the first row (`none`).
 */
export interface ReasoningEffortOption {
  readonly value: ReasoningEffortLevel;
  readonly label: string;
  readonly default?: true;
}

/** The thinking levels an engine host offers, least thinking first; never `minimal`, which the agent cannot send. */
export const THINKING_LEVELS = ['none', 'low', 'medium', 'high', 'max'] as const;
export type ThinkingLevel = (typeof THINKING_LEVELS)[number];

/** What a level sets on a Messages request; `'default'` sets nothing, so the model runs as with no level. */
export type FamilyThinkingLevel =
  | 'default'
  | { readonly reasoningEffort?: ThinkingLevel; readonly thinkingTokenBudget?: number };

/** A chat family's thinking levels, exactly one of them `'default'`; empty when it offers none. */
export type FamilyThinkingLevels = Readonly<Partial<Record<ThinkingLevel, FamilyThinkingLevel>>>;

/** Template on/off with the budget from the request (`ThinkingPolicy::TemplateHonoring`). */
const BUDGET_THINKING_LEVELS: FamilyThinkingLevels = {
  none: { reasoningEffort: 'none' },
  low: { thinkingTokenBudget: 1024 },
  medium: { thinkingTokenBudget: 4096 },
  high: 'default',
};

/**
 * As {@link BUDGET_THINKING_LEVELS}, for a family with a checkpoint template that reads `reasoning_effort` (Qwen3.8:
 * `low`, `medium`, default `xhigh`; DeepSeek-V4.1: its effort score). Without the word, a small budget would run
 * under the template's default effort; a template that reads no effort renders the same prompt with it.
 */
const BUDGET_EFFORT_THINKING_LEVELS: FamilyThinkingLevels = {
  none: { reasoningEffort: 'none' },
  low: { reasoningEffort: 'low', thinkingTokenBudget: 1024 },
  medium: { reasoningEffort: 'medium', thinkingTokenBudget: 4096 },
  high: 'default',
};

/** Native derives this budget from `low` only when the request sets none, and a host budget would be one. */
const ALWAYS_ON_LOW: FamilyThinkingLevel = { reasoningEffort: 'low', thinkingTokenBudget: 256 };

export interface FamilyTraits {
  /**
   * Whether the family emits `<think>` reasoning (drives the agent's thinking
   * levels). Gemma4 routes its `<|channel>thought` protocol through its
   * family stream parser rather than the generic `<think>` tracker, but the
   * user-facing level still controls the prompt's `<|think|>` capability.
   */
  readonly reasoning: boolean;
  /**
   * Optional family-specific projection of the agent's thinking controls. Gemma4's
   * prompt protocol has two modes rather than four distinct effort levels:
   * minimal disables `<|think|>` and high enables it.
   */
  readonly thinkingLevelMap?: FamilyThinkingLevelMap;
  /**
   * Ordered reasoning-effort levels advertised on `GET /v1/models`
   * (`reasoning_efforts`) for models of this family. Omitted when the family
   * does not expose user-selectable reasoning effort controls.
   */
  readonly reasoningEfforts?: readonly ReasoningEffortOption[];
  /**
   * The levels a server with `thinkingLevels` lists on `/v1/models` and maps
   * `extra_body.reasoning_effort` through (`@mlx-node/server` `host/thinking-levels.ts`).
   */
  readonly thinkingLevels: FamilyThinkingLevels;
  /**
   * Context-window fallback when `config.json` carries no
   * `max_position_embeddings` at either nesting level.
   *
   * A family's VOCAB size is never the right value here — the two are
   * unrelated numbers that happen to collide on some checkpoints
   * (nemotron_h is 131072 vocab / 1048576 context).
   */
  readonly fallbackContextWindow: number;
}

const EFFORT_OFF: ReasoningEffortOption = Object.freeze({ value: 'none', label: 'Off' });
const EFFORT_LOW: ReasoningEffortOption = Object.freeze({ value: 'low', label: 'Low' });
const EFFORT_MEDIUM: ReasoningEffortOption = Object.freeze({ value: 'medium', label: 'Medium' });
const EFFORT_HIGH: ReasoningEffortOption = Object.freeze({ value: 'high', label: 'High' });
const EFFORT_HIGH_DEFAULT: ReasoningEffortOption = Object.freeze({ value: 'high', label: 'High', default: true });
const EFFORT_XHIGH: ReasoningEffortOption = Object.freeze({ value: 'xhigh', label: 'X-High' });
const EFFORT_XHIGH_DEFAULT: ReasoningEffortOption = Object.freeze({ value: 'xhigh', label: 'X-High', default: true });
const EFFORT_MAX: ReasoningEffortOption = Object.freeze({ value: 'max', label: 'Max' });

/** Binary `enable_thinking` families: thinking off (`none`) or on (`high`, default). */
const BINARY_THINKING_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([EFFORT_OFF, EFFORT_HIGH_DEFAULT]);

/** Always-on thinking families with budget-from-effort (`none`→0, `low`→256, `high`→unlimited). */
const BUDGET_THINKING_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([
  EFFORT_OFF,
  EFFORT_LOW,
  EFFORT_HIGH_DEFAULT,
]);

/** K2-Horizon always thinks (no `none`) and supports exact `low` / `medium` / `high` (default). */
const K2_THINKING_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([
  EFFORT_LOW,
  EFFORT_MEDIUM,
  EFFORT_HIGH_DEFAULT,
]);

/** Mistral 5 / NemoChonk native three-level reasoning effort (`low` / `high` default / `max`). */
const NEMOCHONK_THINKING_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([
  EFFORT_LOW,
  EFFORT_HIGH_DEFAULT,
  EFFORT_MAX,
]);

/** Four-level families with native `none` / `low` / `high` (default) / `max` (Hy4-Flash, DeepSeek-V4.1). */
const FOUR_LEVEL_MAX_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([
  EFFORT_OFF,
  EFFORT_LOW,
  EFFORT_HIGH_DEFAULT,
  EFFORT_MAX,
]);

/**
 * Five-level families defaulting to `high`:
 * - Inkling2 (`0.0`/`0.2`/`0.7`/`0.9` default/`0.99`),
 * - Qwen3.8 checkpoints under `qwen3_5` / `qwen3_5_moe` (whose template checks
 *   `resolved_reasoning_effort` with `xhigh` default and `high`→`xhigh` alias).
 */
const FIVE_LEVEL_HIGH_DEFAULT_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([
  EFFORT_OFF,
  EFFORT_LOW,
  EFFORT_MEDIUM,
  EFFORT_HIGH_DEFAULT,
  EFFORT_XHIGH,
]);

/** Five-level Qwen3.8-Flash-Next family (`qwen4_exp`), whose template defaults to `xhigh` and aliases `high`→`xhigh`. */
const FIVE_LEVEL_XHIGH_DEFAULT_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([
  EFFORT_OFF,
  EFFORT_LOW,
  EFFORT_MEDIUM,
  EFFORT_HIGH,
  EFFORT_XHIGH_DEFAULT,
]);

/** Four-level Qwen4 checkpoints under `qwen4_exp` (`off`/`none`, `low`, `high` default, `xhigh`). */
const FOUR_LEVEL_QWEN4_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([
  EFFORT_OFF,
  EFFORT_LOW,
  EFFORT_HIGH_DEFAULT,
  EFFORT_XHIGH,
]);

/** Muse-Glimmer 1.5 native four-level reasoning effort (`low` / `medium` / `high` / `xhigh` default; no `none`). */
const MUSE_GLIMMER_15_THINKING_EFFORTS: readonly ReasoningEffortOption[] = Object.freeze([
  EFFORT_LOW,
  EFFORT_MEDIUM,
  EFFORT_HIGH,
  EFFORT_XHIGH_DEFAULT,
]);

/**
 * Whether a Jinja chat template implements the Qwen3.8 multi-level
 * `reasoning_effort` protocol (`low` / `medium` / `xhigh`). Matches the native
 * renderer gate in `crates/mlx-core/src/tokenizer.rs`.
 */
export function hasQwen38ReasoningEffortTemplate(chatTemplate: string | undefined): boolean {
  return (
    typeof chatTemplate === 'string' &&
    chatTemplate.includes('resolved_reasoning_effort') &&
    chatTemplate.includes('xhigh')
  );
}

/**
 * Whether a Jinja chat template implements the Qwen4 4-level
 * `reasoning_effort` protocol (`xhigh` / `high` default / `low` / `off`),
 * distinguishing Qwen4 checkpoints (such as `Qwen4-35B-A3B`) from
 * `Qwen3.8-Flash-Next` within the shared `qwen4_exp` family.
 */
export function hasQwen4ReasoningEffortTemplate(chatTemplate: string | undefined): boolean {
  return typeof chatTemplate === 'string' && chatTemplate.includes("('xhigh', 'high', 'low', 'off')");
}

/**
 * Whether a Jinja chat template implements the Muse-Glimmer 1.5 4-level
 * `reasoning_effort` protocol (`low` / `medium` / `high` / `xhigh` default;
 * no `none`), distinguishing Muse-Glimmer 1.5 checkpoints from Muse-Glimmer 1.0
 * within the shared `muse_glimmer` family.
 */
export function hasMuseGlimmer15ReasoningEffortTemplate(chatTemplate: string | undefined): boolean {
  return (
    typeof chatTemplate === 'string' &&
    chatTemplate.includes('reasoning_effort_map') &&
    (chatTemplate.includes("'xhigh'") || chatTemplate.includes('"xhigh"'))
  );
}

/** Optional checkpoint context for resolving per-checkpoint reasoning efforts. */
export interface ReasoningEffortsOptions {
  /**
   * Raw Jinja chat template from the checkpoint (`tokenizer_config.json`,
   * `chat_template.jinja`, or GGUF `tokenizer.chat_template`). Used for
   * families that host both binary-thinking and multi-level checkpoints
   * (`qwen3_5` and `qwen3_5_moe`: Qwen3.5/3.6 vs Qwen3.8).
   */
  readonly chatTemplate?: string;
}

/**
 * Sampling defaults from Unsloth's Qwen3.6 guide:
 * https://unsloth.ai/docs/models/qwen3.6#recommended-settings
 *
 * All modes pin `top_k = 20` and `min_p = 0.0`; they differ in
 * `temperature`, `top_p`, and `presence_penalty`.
 *
 * Deliberately no `maxConsecutiveTokens` / `maxNgramRepeats` / `ngramSize`: the
 * native anti-repetition cutoff is off by default (vLLM-aligned), and a client
 * can still opt in per request.
 */
export const QWEN_SAMPLING_DEFAULTS = {
  /** Thinking mode for precise coding tasks. */
  thinkingCoding: {
    temperature: 0.6,
    topP: 0.95,
    topK: 20,
    minP: 0.0,
    presencePenalty: 0.0,
    repetitionPenalty: 1.0,
  } satisfies ChatConfig,

  /** Thinking mode for general tasks. */
  thinkingGeneral: {
    temperature: 1.0,
    topP: 0.95,
    topK: 20,
    minP: 0.0,
    presencePenalty: 1.5,
    repetitionPenalty: 1.0,
  } satisfies ChatConfig,

  /** Instruct (non-thinking) for general tasks. */
  instructGeneral: {
    temperature: 0.7,
    topP: 0.8,
    topK: 20,
    minP: 0.0,
    presencePenalty: 1.5,
    repetitionPenalty: 1.0,
  } satisfies ChatConfig,

  /** Instruct (non-thinking) for reasoning tasks. */
  instructReasoning: {
    temperature: 1.0,
    topP: 0.95,
    topK: 20,
    minP: 0.0,
    presencePenalty: 1.5,
    repetitionPenalty: 1.0,
  } satisfies ChatConfig,
} as const;

/** Sampling defaults for Gemma4 Instruct (official google/gemma-4-* README & generation_config.json). */
export const GEMMA4_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 0.95,
  topK: 64,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/** Sampling defaults for Qwen3 / Qwen3 MoE non-thinking mode (official Qwen3 model card). */
export const QWEN3_NON_THINKING_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 0.7,
  topP: 0.8,
  topK: 20,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/**
 * Thinking-mode sampling defaults for Qwen3.5 / Qwen3.6 / Qwen3.8 (`qwen3_5`,
 * `qwen3_5_moe`), matching official Qwen3.6 / Qwen3.8 model cards and
 * `generation_config.json`. Checkpoints that ship a `generation_config.json`
 * with `do_sample: true` (such as Qwen3.5-27B at `temperature: 0.6`) overlay
 * their own sampling values at discovery time.
 */
export const QWEN35_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 0.95,
  topK: 20,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/** Sampling defaults from Meta's Muse-Glimmer 1.0 release recipe. */
export const MUSE_GLIMMER_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 0.6,
  topP: 0.95,
  topK: 20,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/** Sampling defaults for Muse-Glimmer 1.5 (`generation_config.json`: temp 1.0, top_p 0.95, top_k 64). */
export const MUSE_GLIMMER_15_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 0.95,
  topK: 64,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/**
 * Qwen4 (`Qwen4-35B-A3B`) & Qwen3.8-Flash-Next thinking-mode sampling defaults
 * (official model cards, GGUF `general.sampling.*`: temp 1.0, top_p 0.95,
 * top_k 20, and Splash's `QWEN_SAMPLING`).
 */
export const QWEN4_EXP_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 0.95,
  topK: 20,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/**
 * Qwen4 (`Qwen4-35B-A3B`) & Qwen3.8-Flash-Next non-thinking mode sampling
 * defaults (`reasoningEffort` `'none'` or `'off'`).
 */
export const QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 0.7,
  topP: 0.8,
  topK: 20,
  minP: 0.0,
  presencePenalty: 1.5,
  repetitionPenalty: 1.0,
};

/** Sampling defaults from NVIDIA's Nemotron 3.5 Lightning release recipe. */
export const NEMOTRON_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 0.95,
  topK: 20,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/** Sampling defaults for LFM2.5 Thinking. */
export const LFM2_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 0.05,
  topP: 1.0,
  topK: 50,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.05,
};

/**
 * Sampling defaults from IFM's K2-Horizon model card
 * (temperature 1.0 / top_p 0.95; the card publishes no top_k).
 */
export const K2_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 0.95,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/** DeepSeek-V4.1 model card: temperature 1.0, top_p 1.0. */
export const DEEPSEEK_V41_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 1.0,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/** Hy4-flash `generation_config.json` and GGUF: temperature 0.9, top_p 1.0, no top_k. */
export const HY_V4_FLASH_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 0.9,
  topP: 1.0,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/**
 * Sampling defaults from Inkling-2-Mini GGUF metadata
 * (`general.sampling.temp` 1.0, `top_k` 0, `top_p` 1.0, `min_p` 0.0).
 */
export const INKLING2_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 1.0,
  topK: 0,
  minP: 0.0,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/**
 * Sampling defaults from Mistral 5 / NemoChonk model card
 * (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`).
 */
export const NEMOCHONK_SAMPLING_DEFAULTS: ChatConfig = {
  temperature: 1.0,
  topP: 1.0,
  minP: 0.005,
  presencePenalty: 0.0,
  repetitionPenalty: 1.0,
};

/**
 * Sampling defaults + per-model output cap. A per-request client value still
 * wins: `ChatSession.mergeConfig` treats per-call config as an overlay on top
 * of `defaultConfig`.
 */
export interface LaunchPreset {
  sampling: ChatConfig;
  /**
   * Optional sampling defaults applied when a turn runs in non-thinking mode
   * (`reasoningEffort` `'none'` or `'off'`). Merged on top of `sampling` before
   * any per-request client overrides so explicit client values always win.
   */
  readonly nonThinkingSampling?: ChatConfig;
  maxOutputTokens: number;
}

/**
 * Structural mirror of `StreamingModelOptions` in `stream.ts` — the options
 * literal a family's `makeStreamingModel` wrapper passes. Declared here so
 * the registry row owns the value; `stream.ts` pins field-for-field
 * assignability against the factory's own interface in its compile-time
 * conformance block (the same pattern {@link FamilyThinkingLevelMap} uses
 * for the agent's thinking-level map).
 */
export interface FamilyStreamOpts {
  /**
   * `static load` records the on-disk model path so the wrapper can serve
   * `applyChatTemplate` from a lazily constructed tokenizer.
   */
  readonly recordModelPath: boolean;
  /**
   * Attach the factory's path-backed `applyChatTemplate`; defaults to
   * `recordModelPath`. Qwen3 records its path but keeps the native
   * tokenizer-backed implementation, hence `applyTemplate: false`.
   */
  readonly applyTemplate?: boolean;
  /**
   * Model-specific ordering for structured multimodal content parts. The
   * tokenizer applies this policy after sanitization while the checkpoint
   * Jinja template continues to own all role and wire-format tokens.
   */
  readonly templateContentPolicy?: {
    readonly order: 'textThenMedia' | 'imagesThenText';
    /**
     * When sanitized text already contains this model-owned placeholder, keep
     * the message structured but do not synthesize additional image parts.
     */
    readonly existingImagePlaceholder?: string;
  };
  /**
   * Preserve the native raw assistant bytes in session history. LFM2's
   * checkpoint template consumes reasoning inside `message.content` and does
   * not read the structured `reasoning_content` field used by Qwen/Gemma.
   */
  readonly replayAssistantRawText?: boolean;
}

interface ModelFamilyDataBase {
  /** Canonical `ModelType` id. */
  readonly id: string;
  readonly match: ModelConfigMatcher;
  /** Backward-compatible fallback when config.json omits model_type or sets it to null. */
  readonly defaultForNullishModelType?: true;
  readonly acceptsDraftModel?: true;
  /** Native `load` accepts `LoadModelOptions.kvFormat` (the K/V cache format). */
  readonly acceptsKvFormat?: true;
  /**
   * Native `load` accepts `LoadModelOptions.maxMemoryBytes` (`--max-memory`):
   * its memory plan sizes the KV pool and the windows from that budget.
   */
  readonly acceptsMaxMemory?: true;
  /**
   * Native `load` plans its expert store from the memory live in the process
   * and on the host, so a switch to this family frees an idle old model and
   * waits for it before the load reads that memory.
   */
  readonly loadsAlone?: true;
  /**
   * Native `load` accepts `LoadModelOptions.maxContextTokens` (`--max-context`):
   * every turn holds at most that many tokens, and past the native window the
   * target's RoPE takes YaRN (Splash `yarnContextTokens`).
   */
  readonly acceptsMaxContext?: true;
  /**
   * Native `load` accepts `LoadModelOptions.decodeShare` (`--decode-share`):
   * its scheduler cuts prefill beside a decoding lane and owes decoders that
   * share of each cut's time (Splash `Scheduler::planPrefill`).
   */
  readonly acceptsDecodeShare?: true;
  /**
   * Native `load` accepts `LoadModelOptions.activations` (`--activations`):
   * with `'auto'` its paged attention over an int8 pool scores int8 queries
   * where that is faster (Splash `Int8Activations`); unset is `'auto'` for
   * `qwen3_5`, `'bf16'` for `qwen3_5_moe`.
   */
  readonly acceptsActivations?: true;
  /**
   * Native `load` accepts `LoadModelOptions.cacheDisk` and `cacheDir`
   * (`--max-cache-disk`, `--cache-dir`): its stored states (DFlash2 states,
   * Flash Next and Hy4-flash prefix states) get the model's own SSD tier (Splash
   * `openDiskTier`), persistent under the paged KV disk cache switch
   * (`MLX_PERSIST_PAGED_CACHE`), else temporary.
   */
  readonly acceptsCacheDisk?: true;
  /**
   * Native model publishes its SSD state tier (`disk_tier.rs`) to the process
   * memory governor's `dflash2_states.disk` status (via
   * `HybridSchedulerBackend::dflash2_state_status`). Families with
   * `acceptsCacheDisk` that omit this flag (`qwen4_exp`, `hy_v4_flash`) manage
   * their own state tier outside `dflash2_states`.
   */
  readonly publishesGovernorStateDisk?: true;
  /**
   * Native `load` accepts a matching auxiliary HF checkpoint directory — the
   * original checkpoint supplying qwen4_exp's MTP and vision weights that a
   * GGUF omits. Gates `LoadModelOptions.auxiliaryModelPath` in
   * `models/model-loader.ts` the same way `acceptsDraftModel` gates
   * `draftModelPath`.
   */
  readonly acceptsAuxiliaryModel?: true;
  /**
   * GGUF `general.architecture` values whose native `load(path)` accepts a
   * direct GGUF file.
   */
  readonly ggufArchitectures?: readonly string[];
  /** Config markers for optimistic discovery; the loaded model is authoritative. */
  readonly visionConfigKeys?: readonly string[];
  /** Native GGUF discovery policy, shared by file and directory scans. */
  readonly ggufDiscovery?: {
    readonly variants: 'all' | 'qwen35-xl';
    readonly requiresAssets?: true;
    readonly split?: true;
  };
  /**
   * The options literal this family's `makeStreamingModel` wrapper passes —
   * `stream.ts` builds each chat family's class from `FAMILY_ROWS[id].streamOpts`
   * and `@mlx-node/vlm` reads the `qianfan-ocr` row the same way. Optional:
   * families without a streaming wrapper carry none (`harrier` is
   * embedding-only; `internvl_chat` loads the unwrapped native class), and
   * `lfm2_moe` shares `lfm2`'s wrapper, so the literal lives once, on `lfm2`.
   */
  readonly streamOpts?: FamilyStreamOpts;
  /**
   * This family's paged prefix blocks restore soundly from the SSD cold
   * tier. `COLD_TIER_RESTORE_FAMILIES` (`packages/agent/src/cold-tier.ts`)
   * derives its set from these flags; the native `COLD_RESTORE_FAMILIES`
   * (`crates/mlx-core/src/cold_tier.rs`) remains the authority —
   * `cold-tier-families.test.ts` pins parity. Widening is authorized by the
   * family's native restart-parity gate alone; see cold-tier.ts.
   */
  readonly coldRestoreEligible?: true;
}

/**
 * A chat-capable family MUST declare `traits` and a `launchPreset` — the
 * compile-time completeness gate. One preset serves every surface:
 * `@mlx-node/server` discovery, `mlx launch claude` and `mlx agent`. A chat
 * family is therefore reachable from all of them or from none, never from one
 * and not another.
 */
interface ChatFamilyData extends ModelFamilyDataBase {
  readonly kind: 'trainable' | 'loadable';
  readonly traits: FamilyTraits;
  readonly launchPreset: LaunchPreset;
}

interface NonGenerativeFamilyData extends ModelFamilyDataBase {
  readonly kind: 'embedding' | 'vlm' | 'decision' | 'rerank';
  readonly traits?: undefined;
  readonly launchPreset?: undefined;
}

export type ModelFamilyData = ChatFamilyData | NonGenerativeFamilyData;

/**
 * Ordered source of truth for every supported model family's registration
 * data. Each entry owns its canonical `ModelType`, raw config aliases /
 * architecture probes, and `ChatSession` eligibility via `kind`:
 *
 *   - `'trainable'` — GRPO/SFT-capable LM (Qwen3 family); chat-capable.
 *   - `'loadable'`  — chat-capable LM with no trainer engine (Gemma4, LFM2).
 *   - `'embedding'` — no chat surface (Harrier); rejected by `loadSession`.
 *   - `'vlm'`       — VLM whose AsyncGenerator wrapper lives in
 *                     `@mlx-node/vlm` (importing it here would create a
 *                     circular package dependency), so `loadSession`
 *                     rejects it and routes callers to `@mlx-node/vlm`.
 *
 * ORDER IS LOAD-BEARING: a base family is selected from an explicit alias or
 * the single declarative nullish-model_type default, then architecture probes
 * refine it in declaration order. Gemma's unified architecture is
 * authoritative (matching the native loader); Harrier refines a Qwen3 base.
 * Adding a family means adding one data row here plus one loader binding in
 * `models/model-loader.ts`; the row type and the family-completeness test
 * enumerate everything else.
 */
export const MODEL_FAMILY_DATA = [
  {
    id: 'clef',
    kind: 'decision',
    ggufArchitectures: ['clef'],
    // The staging conversion reconstructs config.json + tokenizer.json from
    // header metadata, so a bare decision GGUF is admissible without siblings.
    ggufDiscovery: { variants: 'all' },
    match: { rawModelTypes: ['clef'] },
  },
  {
    id: 'clairic',
    kind: 'decision',
    visionConfigKeys: ['vision_config'],
    match: { rawModelTypes: ['clairic'] },
  },
  {
    id: 'gemma4',
    visionConfigKeys: ['vision_config', 'unified_vision_config'],
    kind: 'loadable',
    ggufArchitectures: ['gemma4'],
    ggufDiscovery: { variants: 'all', requiresAssets: true },
    match: {
      rawModelTypes: ['gemma4', 'gemma4_text', 'gemma4_unified'],
      architectureProbe: ({ architectures }) => architectures.has('Gemma4UnifiedForConditionalGeneration'),
    },
    acceptsDraftModel: true,
    coldRestoreEligible: true,
    streamOpts: { recordModelPath: true },
    traits: {
      reasoning: true,
      thinkingLevelMap: {
        minimal: 'minimal',
        low: null,
        medium: null,
        high: 'high',
      },
      reasoningEfforts: BINARY_THINKING_EFFORTS,
      thinkingLevels: {},
      fallbackContextWindow: 131072,
    },
    launchPreset: {
      sampling: GEMMA4_SAMPLING_DEFAULTS,
      maxOutputTokens: 16384,
    },
  },
  {
    id: 'muse_glimmer',
    kind: 'loadable',
    ggufArchitectures: ['muse-glimmer'],
    ggufDiscovery: { variants: 'all', requiresAssets: true },
    match: {
      rawModelTypes: ['muse_glimmer', 'muse_glimmer_text'],
      architectureProbe: ({ architectures }) => architectures.has('MuseGlimmerForConditionalGeneration'),
    },
    acceptsDraftModel: true,
    acceptsKvFormat: true,
    acceptsMaxMemory: true,
    acceptsMaxContext: true,
    acceptsDecodeShare: true,
    acceptsActivations: true,
    acceptsCacheDisk: true,
    publishesGovernorStateDisk: true,
    streamOpts: { recordModelPath: true },
    traits: {
      reasoning: true,
      reasoningEfforts: BUDGET_THINKING_EFFORTS,
      thinkingLevels: { low: ALWAYS_ON_LOW, high: 'default' },
      fallbackContextWindow: 262144,
    },
    launchPreset: {
      sampling: MUSE_GLIMMER_SAMPLING_DEFAULTS,
      maxOutputTokens: 32768,
    },
  },
  ...rerankerFamilies.map(({ family, architecture }) => ({
    id: family,
    kind: 'rerank' as const,
    match: {
      rawModelTypes: family === 'jina_reranker' ? [family] : [],
      architectureProbe: ({ architectures }: ModelConfigMatchContext) => architectures.has(architecture),
    },
  })),
  {
    id: 'harrier',
    kind: 'embedding',
    match: {
      rawModelTypes: ['harrier'],
      architectureProbe: ({ modelType, architectures }) =>
        modelType === 'qwen3' && architectures.has('Qwen3Model') && !architectures.has('Qwen3ForCausalLM'),
    },
  },
  {
    id: 'qwen3',
    kind: 'trainable',
    match: { rawModelTypes: ['qwen3'] },
    defaultForNullishModelType: true,
    coldRestoreEligible: true,
    ggufArchitectures: ['qwen3'],
    ggufDiscovery: { variants: 'all', split: true },
    /**
     * Records its model path (so prototype-set + path-recording match the
     * other families) but does not install the factory's path-backed
     * `applyChatTemplate`; it retains the native tokenizer-backed method.
     */
    streamOpts: { recordModelPath: true, applyTemplate: false },
    traits: {
      reasoning: true,
      reasoningEfforts: BINARY_THINKING_EFFORTS,
      thinkingLevels: BUDGET_THINKING_LEVELS,
      fallbackContextWindow: 40960,
    },
    launchPreset: {
      sampling: QWEN_SAMPLING_DEFAULTS.thinkingCoding,
      nonThinkingSampling: QWEN3_NON_THINKING_SAMPLING_DEFAULTS,
      maxOutputTokens: 38912,
    },
  },
  {
    id: 'qwen3_moe',
    kind: 'loadable',
    match: {
      rawModelTypes: ['qwen3_moe'],
      architectureProbe: ({ architectures }) => architectures.has('Qwen3MoeForCausalLM'),
    },
    ggufArchitectures: ['qwen3moe'],
    ggufDiscovery: { variants: 'all', split: true },
    /**
     * Records its model path (matching `qwen3`) while retaining the native
     * `Qwen3MoeModel.applyChatTemplate` implementation backed by the loaded
     * `Qwen3Tokenizer`, which works for both SafeTensors dirs and bare `.gguf`
     * files.
     */
    streamOpts: { recordModelPath: true, applyTemplate: false },
    traits: {
      reasoning: true,
      reasoningEfforts: BINARY_THINKING_EFFORTS,
      thinkingLevels: BUDGET_THINKING_LEVELS,
      fallbackContextWindow: 262144,
    },
    launchPreset: {
      sampling: QWEN_SAMPLING_DEFAULTS.thinkingCoding,
      nonThinkingSampling: QWEN3_NON_THINKING_SAMPLING_DEFAULTS,
      maxOutputTokens: 32768,
    },
  },
  {
    id: 'qwen3_5',
    visionConfigKeys: ['vision_config'],
    kind: 'trainable',
    match: { rawModelTypes: ['qwen3_5'] },
    acceptsDraftModel: true,
    acceptsKvFormat: true,
    acceptsMaxMemory: true,
    acceptsMaxContext: true,
    acceptsDecodeShare: true,
    acceptsActivations: true,
    acceptsCacheDisk: true,
    publishesGovernorStateDisk: true,
    streamOpts: { recordModelPath: true },
    ggufArchitectures: ['qwen35'],
    ggufDiscovery: { variants: 'qwen35-xl', split: true },
    traits: {
      reasoning: true,
      reasoningEfforts: BINARY_THINKING_EFFORTS,
      thinkingLevels: BUDGET_EFFORT_THINKING_LEVELS,
      fallbackContextWindow: 262144,
    },
    launchPreset: {
      sampling: QWEN35_SAMPLING_DEFAULTS,
      nonThinkingSampling: QWEN_SAMPLING_DEFAULTS.instructGeneral,
      maxOutputTokens: 81920,
    },
  },
  {
    id: 'qwen3_5_moe',
    visionConfigKeys: ['vision_config'],
    kind: 'trainable',
    ggufArchitectures: ['qwen35moe'],
    ggufDiscovery: { variants: 'qwen35-xl', split: true },
    match: { rawModelTypes: ['qwen3_5_moe'] },
    acceptsDraftModel: true,
    acceptsKvFormat: true,
    acceptsMaxMemory: true,
    acceptsMaxContext: true,
    acceptsDecodeShare: true,
    acceptsActivations: true,
    acceptsCacheDisk: true,
    publishesGovernorStateDisk: true,
    streamOpts: { recordModelPath: true },
    traits: {
      reasoning: true,
      reasoningEfforts: BINARY_THINKING_EFFORTS,
      thinkingLevels: BUDGET_THINKING_LEVELS,
      fallbackContextWindow: 262144,
    },
    launchPreset: {
      sampling: QWEN35_SAMPLING_DEFAULTS,
      nonThinkingSampling: QWEN_SAMPLING_DEFAULTS.instructGeneral,
      maxOutputTokens: 81920,
    },
  },
  {
    id: 'qwen4_exp',
    visionConfigKeys: ['vision_config'],
    kind: 'loadable',
    match: {
      rawModelTypes: ['qwen4_exp', 'qwen4_exp_text', 'qwen4_moe', 'qwen4_moe_text'],
      architectureProbe: ({ architectures }) =>
        architectures.has('Qwen4MoeForConditionalGeneration') || architectures.has('Qwen4MoeForCausalLM'),
    },
    acceptsAuxiliaryModel: true,
    acceptsDraftModel: true,
    acceptsKvFormat: true,
    acceptsMaxMemory: true,
    loadsAlone: true,
    acceptsMaxContext: true,
    acceptsCacheDisk: true,
    streamOpts: { recordModelPath: true },
    ggufArchitectures: ['qwen4exp'],
    ggufDiscovery: { variants: 'all', split: true },
    traits: {
      reasoning: true,
      reasoningEfforts: FIVE_LEVEL_XHIGH_DEFAULT_EFFORTS,
      thinkingLevels: {
        ...BUDGET_EFFORT_THINKING_LEVELS,
        max: { reasoningEffort: 'max' },
      },
      fallbackContextWindow: 262144,
    },
    launchPreset: {
      sampling: QWEN4_EXP_SAMPLING_DEFAULTS,
      nonThinkingSampling: QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
      maxOutputTokens: 32768,
    },
  },
  {
    id: 'deepseek_v41',
    kind: 'loadable',
    match: { rawModelTypes: ['deepseek_v41'] },
    /**
     * The template and tokenizer live inside the GGUF (no `tokenizer.json`
     * beside it), so no path-backed `applyChatTemplate`; the native side
     * enforces the context limit.
     */
    streamOpts: { recordModelPath: false },
    ggufArchitectures: ['deepseek41'],
    ggufDiscovery: { variants: 'all', split: true },
    /** v1 context limit (min(GGUF context, 16384)). */
    traits: {
      reasoning: true,
      reasoningEfforts: FOUR_LEVEL_MAX_EFFORTS,
      thinkingLevels: BUDGET_EFFORT_THINKING_LEVELS,
      fallbackContextWindow: 16384,
    },
    launchPreset: { sampling: DEEPSEEK_V41_SAMPLING_DEFAULTS, maxOutputTokens: 8192 },
  },
  {
    id: 'hy_v4_flash',
    kind: 'loadable',
    match: { rawModelTypes: ['hy_v4_flash'] },
    acceptsDraftModel: true,
    acceptsMaxMemory: true,
    loadsAlone: true,
    acceptsMaxContext: true,
    acceptsCacheDisk: true,
    /** The template and tokenizer live inside the GGUF; the native side enforces the context limit. */
    streamOpts: { recordModelPath: false },
    ggufArchitectures: ['hy_v4_flash'],
    ggufDiscovery: { variants: 'all', split: true },
    traits: {
      reasoning: true,
      /**
       * The template takes `no_think`, `low`, `high` and `max`; the native
       * side projects the rest (none→no_think, minimal→low, medium/xhigh→high).
       */
      thinkingLevelMap: {
        minimal: 'low',
        low: 'low',
        medium: null,
        high: 'high',
        xhigh: null,
        max: 'max',
      },
      reasoningEfforts: FOUR_LEVEL_MAX_EFFORTS,
      thinkingLevels: {
        none: { reasoningEffort: 'none' },
        low: { reasoningEffort: 'low' },
        high: 'default',
        max: { reasoningEffort: 'max' },
      },
      fallbackContextWindow: 262144,
    },
    launchPreset: { sampling: HY_V4_FLASH_SAMPLING_DEFAULTS, maxOutputTokens: 8192 },
  },
  {
    id: 'inkling2',
    visionConfigKeys: ['vision_config'],
    kind: 'loadable',
    ggufArchitectures: ['inkling2', 'inkling2_loop'],
    ggufDiscovery: { variants: 'all', split: true },
    match: {
      rawModelTypes: ['inkling2', 'inkling2_loop', 'inkling2_text', 'inkling2_loop_text'],
      architectureProbe: ({ architectures, modelType, rawModelType, textModelType, usesDefaultModelType }) => {
        if (
          architectures.has('Inkling2LoopForConditionalGeneration') ||
          architectures.has('Inkling2ForConditionalGeneration') ||
          architectures.has('Inkling2LoopForCausalLM') ||
          architectures.has('Inkling2ForCausalLM')
        ) {
          return true;
        }
        const isInkling2TextType =
          textModelType === 'inkling2' ||
          textModelType === 'inkling2_loop' ||
          textModelType === 'inkling2_text' ||
          textModelType === 'inkling2_loop_text';
        if (
          isInkling2TextType &&
          (usesDefaultModelType ||
            (modelType === undefined &&
              rawModelType !== undefined &&
              rawModelType.toLowerCase().startsWith('inkling2')))
        ) {
          return true;
        }
        return false;
      },
    },
    acceptsDraftModel: true,
    acceptsKvFormat: true,
    acceptsMaxMemory: true,
    loadsAlone: true,
    acceptsMaxContext: true,
    acceptsDecodeShare: true,
    acceptsActivations: true,
    acceptsCacheDisk: true,
    publishesGovernorStateDisk: true,
    /**
     * Retains the native wire-renderer `Inkling2Model#applyChatTemplate`
     * instead of installing the factory's path-backed Jinja tokenizer.
     */
    streamOpts: { recordModelPath: false, applyTemplate: false },
    traits: {
      reasoning: true,
      reasoningEfforts: FIVE_LEVEL_HIGH_DEFAULT_EFFORTS,
      thinkingLevels: {
        none: { reasoningEffort: 'none' },
        low: { reasoningEffort: 'low' },
        medium: { reasoningEffort: 'medium' },
        high: 'default',
      },
      fallbackContextWindow: 1048576,
    },
    launchPreset: {
      sampling: INKLING2_SAMPLING_DEFAULTS,
      maxOutputTokens: 32768,
    },
  },
  {
    id: 'nemochonk',
    visionConfigKeys: ['vision_encoder', 'vision_config'],
    kind: 'loadable',
    match: {
      rawModelTypes: ['nemochonk', 'mistral5', 'mistral_large5'],
      architectureProbe: ({ architectures, isMistral5Params }) =>
        architectures.has('MistralLarge5ForCausalLM') ||
        architectures.has('MistralLarge5ForConditionalGeneration') ||
        isMistral5Params === true,
    },
    acceptsKvFormat: true,
    acceptsMaxMemory: true,
    acceptsMaxContext: true,
    acceptsCacheDisk: true,
    publishesGovernorStateDisk: true,
    /**
     * Retains the native Tekken v15 `NemoChonkModel#applyChatTemplate`
     * instead of installing the factory's path-backed Jinja tokenizer.
     */
    streamOpts: { recordModelPath: false, applyTemplate: false },
    traits: {
      reasoning: true,
      thinkingLevelMap: {
        minimal: 'low',
        low: 'low',
        medium: null,
        high: 'high',
        xhigh: null,
        max: 'max',
      },
      reasoningEfforts: NEMOCHONK_THINKING_EFFORTS,
      thinkingLevels: {
        low: { reasoningEffort: 'low' },
        high: 'default',
        max: { reasoningEffort: 'max' },
      },
      fallbackContextWindow: 1048576,
    },
    launchPreset: {
      sampling: NEMOCHONK_SAMPLING_DEFAULTS,
      maxOutputTokens: 32768,
    },
  },
  {
    id: 'lfm2',
    kind: 'loadable',
    match: { rawModelTypes: ['lfm2'] },
    coldRestoreEligible: true,
    /**
     * `replayAssistantRawText` also serves `lfm2_moe`: both families load
     * through the shared `Lfm2Model` wrapper, so the flag lives once, here.
     */
    streamOpts: { recordModelPath: true, replayAssistantRawText: true },
    traits: {
      reasoning: true,
      reasoningEfforts: BUDGET_THINKING_EFFORTS,
      thinkingLevels: { low: ALWAYS_ON_LOW, high: 'default' },
      fallbackContextWindow: 128000,
    },
    launchPreset: {
      sampling: LFM2_SAMPLING_DEFAULTS,
      maxOutputTokens: 8192,
    },
  },
  {
    id: 'lfm2_moe',
    kind: 'loadable',
    match: { rawModelTypes: ['lfm2_moe'] },
    coldRestoreEligible: true,
    traits: {
      reasoning: true,
      reasoningEfforts: BUDGET_THINKING_EFFORTS,
      thinkingLevels: { low: ALWAYS_ON_LOW, high: 'default' },
      fallbackContextWindow: 128000,
    },
    /**
     * LFM2.5-8B-A1B: LiquidAI's MoE card recommends temperature 0.2 / top_k 80
     * — deliberately NOT the dense `lfm2` values (0.05 / 50).
     */
    launchPreset: {
      sampling: {
        temperature: 0.2,
        topP: 1.0,
        topK: 80,
        minP: 0.0,
        presencePenalty: 0.0,
        repetitionPenalty: 1.05,
      },
      maxOutputTokens: 8192,
    },
  },
  {
    id: 'nemotron_h',
    kind: 'loadable',
    match: {
      rawModelTypes: ['nemotron_h'],
      architectureProbe: ({ architectures }) => architectures.has('NemotronHForCausalLM'),
    },
    streamOpts: { recordModelPath: true },
    traits: {
      reasoning: true,
      reasoningEfforts: BINARY_THINKING_EFFORTS,
      thinkingLevels: BUDGET_THINKING_LEVELS,
      fallbackContextWindow: 1048576,
    },
    launchPreset: {
      sampling: NEMOTRON_SAMPLING_DEFAULTS,
      maxOutputTokens: 32768,
    },
  },
  {
    id: 'k2_horizon',
    kind: 'loadable',
    match: {
      rawModelTypes: ['k2_horizon'],
      architectureProbe: ({ architectures }) => architectures.has('K2HorizonForCausalLM'),
    },
    streamOpts: { recordModelPath: true },
    traits: {
      reasoning: true,
      /**
       * K2 always thinks — its template raises on `reasoning_effort="none"`
       * and offers exactly three levels (high/medium/low, rendered as
       * `<ifm|think>` / `<ifm|think_fast>` / `<ifm|think_faster>`). The map
       * below hides xhigh/max from the agent (null) and projects minimal→low; the
       * native side applies the same projection for direct API callers
       * (none/minimal→low, xhigh/max→high — `normalize_k2_effort`).
       */
      thinkingLevelMap: {
        minimal: 'low',
        low: 'low',
        medium: 'medium',
        high: 'high',
        xhigh: null,
        max: null,
      },
      reasoningEfforts: K2_THINKING_EFFORTS,
      thinkingLevels: { low: ALWAYS_ON_LOW, medium: { reasoningEffort: 'medium' }, high: 'default' },
      fallbackContextWindow: 524288,
    },
    launchPreset: {
      sampling: K2_SAMPLING_DEFAULTS,
      maxOutputTokens: 32768,
    },
  },
  {
    id: 'fish_omni',
    kind: 'loadable',
    match: {
      rawModelTypes: ['fish_omni'],
      architectureProbe: ({ architectures }) => architectures.has('FishOmniModel'),
      exclude: ({ hasAudioDecoder }) => hasAudioDecoder === true,
    },
    streamOpts: { recordModelPath: true },
    traits: {
      reasoning: true,
      reasoningEfforts: BINARY_THINKING_EFFORTS,
      thinkingLevels: BUDGET_THINKING_LEVELS,
      fallbackContextWindow: 262144,
    },
    launchPreset: {
      sampling: QWEN35_SAMPLING_DEFAULTS,
      nonThinkingSampling: QWEN_SAMPLING_DEFAULTS.instructGeneral,
      maxOutputTokens: 32768,
    },
  },
  {
    id: 'internvl_chat',
    kind: 'vlm',
    match: { rawModelTypes: ['internvl_chat'] },
  },
  {
    id: 'qianfan-ocr',
    kind: 'vlm',
    match: { rawModelTypes: ['qianfan-ocr'] },
    /** Consumed by the `QianfanOCRModel` wrapper in `@mlx-node/vlm`. */
    streamOpts: {
      recordModelPath: true,
      templateContentPolicy: {
        order: 'imagesThenText',
        existingImagePlaceholder: '<image>',
      },
    },
  },
] as const satisfies readonly ModelFamilyData[];

type FamilyDataRow = (typeof MODEL_FAMILY_DATA)[number];

export type ModelType = FamilyDataRow['id'];

type ChatFamilyRow = Extract<FamilyDataRow, { readonly kind: 'trainable' | 'loadable' }>;

export type ChatFamilyId = ChatFamilyRow['id'];

export type TrainableFamilyId = Extract<FamilyDataRow, { readonly kind: 'trainable' }>['id'];

/**
 * The registry rows keyed by canonical id, with each row's literal type
 * preserved — `FAMILY_ROWS.qwen3_5.streamOpts` still knows `recordModelPath`
 * is `true`, which `makeStreamingModel`'s `ResolvedApplyTemplate` needs (a
 * `ModelFamilyData`-typed lookup such as {@link familyDataFor} would widen
 * the literals to `boolean` and break the per-family instance surface).
 */
type FamilyRowById = { [R in FamilyDataRow as R['id']]: R };

export const FAMILY_ROWS = Object.fromEntries(MODEL_FAMILY_DATA.map((row) => [row.id, row] as const)) as FamilyRowById;

/**
 * Every chat-capable family (kind trainable | loadable), in registry order —
 * the default set the paged-config override manager forces onto the block-paged
 * path. Derived, so a new chat family can never be forgotten.
 */
export const CHAT_FAMILY_IDS: readonly ChatFamilyId[] = MODEL_FAMILY_DATA.filter(
  (row): row is ChatFamilyRow => row.kind === 'trainable' || row.kind === 'loadable',
).map((row) => row.id);

/** Detection results that cannot back a chat endpoint (embedding, VLM or decision families). */
export const NON_GENERATIVE_FAMILY_IDS: ReadonlySet<ModelType> = new Set<ModelType>(
  MODEL_FAMILY_DATA.filter(
    (row) => row.kind === 'embedding' || row.kind === 'vlm' || row.kind === 'decision' || row.kind === 'rerank',
  ).map((row) => row.id),
);

interface FamilyDataIndex {
  readonly byId: ReadonlyMap<string, ModelFamilyData>;
  readonly byRawModelType: ReadonlyMap<string, ModelFamilyData>;
  readonly defaultForNullishModelType: ModelFamilyData;
}

function buildFamilyDataIndex(rows: readonly ModelFamilyData[]): FamilyDataIndex {
  const byId = new Map<string, ModelFamilyData>();
  const byRawModelType = new Map<string, ModelFamilyData>();
  let defaultForNullishModelType: ModelFamilyData | undefined;

  for (const family of rows) {
    const previousFamily = byId.get(family.id);
    if (previousFamily !== undefined) {
      throw new Error(`Duplicate canonical model type "${family.id}" in model family registry`);
    }
    byId.set(family.id, family);

    for (const rawModelType of family.match.rawModelTypes) {
      const previous = byRawModelType.get(rawModelType);
      if (previous !== undefined) {
        throw new Error(`Duplicate model_type alias "${rawModelType}" for "${previous.id}" and "${family.id}"`);
      }
      byRawModelType.set(rawModelType, family);
    }

    if (family.defaultForNullishModelType === true) {
      if (defaultForNullishModelType !== undefined) {
        throw new Error(
          `Duplicate nullish-model_type defaults for "${defaultForNullishModelType.id}" and "${family.id}"`,
        );
      }
      defaultForNullishModelType = family;
    }
  }

  if (defaultForNullishModelType === undefined) {
    throw new Error('Model family registry must declare exactly one nullish-model_type default');
  }
  return { byId, byRawModelType, defaultForNullishModelType };
}

const FAMILY_DATA_INDEX = buildFamilyDataIndex(MODEL_FAMILY_DATA);

/** Registration data for a canonical family id, or `undefined` for a foreign string. */
export function familyDataFor(modelType: string): ModelFamilyData | undefined {
  return FAMILY_DATA_INDEX.byId.get(modelType);
}

function chatFamilyDataFor(modelType: string): ChatFamilyData | undefined {
  const row = FAMILY_DATA_INDEX.byId.get(modelType);
  return row !== undefined && (row.kind === 'trainable' || row.kind === 'loadable') ? row : undefined;
}

/** Canonical family id owning a raw `config.json` model_type alias. */
export function rawModelTypeToCanonical(rawModelType: string): ModelType | undefined {
  return FAMILY_DATA_INDEX.byRawModelType.get(rawModelType)?.id as ModelType | undefined;
}

/** Canonical `ChatFamilyId` for `modelType`, or `undefined` for non-chat or unknown model types. */
export function chatFamilyIdFor(modelType: string): ChatFamilyId | undefined {
  return chatFamilyDataFor(modelType)?.id as ChatFamilyId | undefined;
}

/**
 * Default thinking-token budget implied by `reasoningEffort` for families
 * whose native `ThinkingPolicy` is `AlwaysOnBudgetFromEffort`
 * (`crates/mlx-core/src/engine/params.rs` and `models/k2_horizon/model.rs`).
 *
 * Returns `undefined` when the family honors effort via its chat template or
 * leaves thinking uncapped at this effort level.
 */
export function defaultThinkingBudgetForEffort(
  family: ChatFamilyId | undefined,
  reasoningEffort: string | undefined,
  opts?: { readonly nativeReasoningEffort?: boolean },
): number | undefined {
  if (family === undefined || reasoningEffort === undefined) return undefined;
  if (family === 'muse_glimmer' && opts?.nativeReasoningEffort === true) {
    return undefined;
  }
  if (family === 'lfm2' || family === 'lfm2_moe' || family === 'muse_glimmer') {
    if (reasoningEffort === 'none' || reasoningEffort === 'off') return 0;
    if (reasoningEffort === 'minimal' || reasoningEffort === 'low') return 256;
    return undefined;
  }
  if (family === 'k2_horizon') {
    if (
      reasoningEffort === 'none' ||
      reasoningEffort === 'off' ||
      reasoningEffort === 'minimal' ||
      reasoningEffort === 'low'
    ) {
      return 256;
    }
    return undefined;
  }
  return undefined;
}

/** Agent discovery traits for a chat-capable family. */
export function familyTraitsFor(modelType: string): FamilyTraits | undefined {
  return chatFamilyDataFor(modelType)?.traits;
}

/**
 * Ordered reasoning-effort options advertised by `GET /v1/models` for
 * `modelType`, or `undefined` when the family does not support reasoning
 * effort (decision, embedding, VLM, rerank, or unknown foreign families).
 *
 * Families shared by binary-thinking (Qwen3.5/3.6) and multi-level (Qwen3.8)
 * checkpoints default to binary `[Off, High]` and upgrade to 5-level efforts
 * only when `opts.chatTemplate` matches the Qwen3.8 template protocol.
 */
export function reasoningEffortsFor(
  modelType: string,
  opts?: ReasoningEffortsOptions,
): readonly ReasoningEffortOption[] | undefined {
  const traits = familyTraitsFor(modelType);
  if (!traits?.reasoning || !traits.reasoningEfforts || traits.reasoningEfforts.length === 0) {
    return undefined;
  }
  if (
    (modelType === 'qwen3_5' || modelType === 'qwen3_5_moe') &&
    hasQwen38ReasoningEffortTemplate(opts?.chatTemplate)
  ) {
    return FIVE_LEVEL_HIGH_DEFAULT_EFFORTS;
  }
  if (modelType === 'qwen4_exp' && hasQwen4ReasoningEffortTemplate(opts?.chatTemplate)) {
    return FOUR_LEVEL_QWEN4_EFFORTS;
  }
  if (modelType === 'muse_glimmer' && hasMuseGlimmer15ReasoningEffortTemplate(opts?.chatTemplate)) {
    return MUSE_GLIMMER_15_THINKING_EFFORTS;
  }
  return traits.reasoningEfforts;
}

/**
 * Launch preset for every surface that serves a chat family:
 * `@mlx-node/server` discovery, `mlx launch claude` and `mlx agent`.
 * `undefined` only for a non-generative family or an unknown type.
 */
export function launchPresetFor(modelType: string): LaunchPreset | undefined {
  return chatFamilyDataFor(modelType)?.launchPreset;
}

export class MalformedModelConfigError extends Error {
  constructor(modelPath: string, reason: string) {
    super(`Malformed config.json in ${modelPath}: ${reason}`);
    this.name = 'MalformedModelConfigError';
  }
}

export class UnsupportedModelTypeError extends Error {
  constructor(modelPath: string, rawModelTypeLabel: string) {
    super(`Unsupported model_type "${rawModelTypeLabel}" in ${modelPath}/config.json`);
    this.name = 'UnsupportedModelTypeError';
  }
}

/**
 * Fail-closed validation: a config.json whose root is not a plain object,
 * or whose `architectures` is neither an array nor a string, is rejected
 * instead of coerced (coercion would fall through to the qwen3
 * nullish-model_type default and silently misroute the checkpoint).
 */
function normalizeConfig(modelPath: string, config: unknown): NormalizedModelConfig {
  if (typeof config !== 'object' || config === null || Array.isArray(config)) {
    throw new MalformedModelConfigError(modelPath, 'root must be a JSON object');
  }
  const object = config as Record<string, unknown>;
  const hasModelType = Object.hasOwn(object, 'model_type');
  const rawModelTypeValue = hasModelType ? object.model_type : undefined;
  const usesDefaultModelType = !hasModelType || rawModelTypeValue === null;
  const rawModelType = typeof rawModelTypeValue === 'string' ? rawModelTypeValue : undefined;
  const rawModelTypeLabel = hasModelType ? String(rawModelTypeValue) : '<missing>';
  const rawArchitectures = 'architectures' in object ? object.architectures : undefined;
  if (
    rawArchitectures !== undefined &&
    rawArchitectures !== null &&
    !Array.isArray(rawArchitectures) &&
    typeof rawArchitectures !== 'string'
  ) {
    throw new MalformedModelConfigError(modelPath, '"architectures" must be an array or a string');
  }
  const architectures = Array.isArray(rawArchitectures)
    ? rawArchitectures.filter((architecture): architecture is string => typeof architecture === 'string')
    : typeof rawArchitectures === 'string'
      ? [rawArchitectures]
      : [];
  const rawTextConfig = object.text_config;
  const textModelType =
    typeof rawTextConfig === 'object' &&
    rawTextConfig !== null &&
    !Array.isArray(rawTextConfig) &&
    typeof (rawTextConfig as Record<string, unknown>).model_type === 'string'
      ? ((rawTextConfig as Record<string, unknown>).model_type as string)
      : undefined;

  const hasAudioDecoder =
    Object.hasOwn(object, 'audio_decoder_config') &&
    object.audio_decoder_config !== null &&
    object.audio_decoder_config !== undefined;

  const hasMistral5ParamsShape = (candidate: Record<string, unknown>): boolean =>
    typeof candidate.hybrid_layer_pattern === 'string' &&
    candidate.hybrid_layer_pattern.length > 0 &&
    typeof candidate.gdp === 'object' &&
    candidate.gdp !== null &&
    !Array.isArray(candidate.gdp);

  const isMistral5Params =
    hasMistral5ParamsShape(object) ||
    (typeof rawTextConfig === 'object' &&
      rawTextConfig !== null &&
      !Array.isArray(rawTextConfig) &&
      hasMistral5ParamsShape(rawTextConfig as Record<string, unknown>));

  return {
    usesDefaultModelType,
    rawModelType,
    textModelType,
    rawModelTypeLabel,
    architectures: new Set(architectures),
    hasAudioDecoder,
    isMistral5Params,
  };
}

/**
 * Pure family detection over a parsed `config.json` (or Mistral-native
 * `params.json`): alias (or the qwen3 nullish default when allowed) picks a
 * base family, then architecture probes refine it in registry declaration
 * order. Throws {@link MalformedModelConfigError} /
 * {@link UnsupportedModelTypeError} with `modelPath` naming the checkpoint.
 * The filesystem/GGUF half lives in `detectModelType`
 * (`models/model-loader.ts`); native-free consumers (dashboard labels via
 * `@mlx-node/agent/catalog`) call this directly.
 */
export function matchFamily(
  modelPath: string,
  parsedConfig: unknown,
  options?: { readonly allowNullishDefault?: boolean },
): ModelType {
  const config = normalizeConfig(modelPath, parsedConfig);
  const rows: readonly ModelFamilyData[] = MODEL_FAMILY_DATA;
  const allowNullishDefault = options?.allowNullishDefault ?? true;
  const baseFamily = config.usesDefaultModelType
    ? allowNullishDefault
      ? FAMILY_DATA_INDEX.defaultForNullishModelType
      : undefined
    : config.rawModelType === undefined
      ? undefined
      : FAMILY_DATA_INDEX.byRawModelType.get(config.rawModelType);
  const matchContext: ModelConfigMatchContext = { ...config, modelType: baseFamily?.id };
  const family =
    rows.find(
      (candidate) =>
        candidate.match.architectureProbe?.(matchContext) === true && candidate.match.exclude?.(matchContext) !== true,
    ) ?? baseFamily;
  if (family === undefined || family.match.exclude?.(matchContext) === true) {
    throw new UnsupportedModelTypeError(modelPath, config.rawModelTypeLabel);
  }
  return family.id as ModelType;
}

/** Optional settings for `loadModel` / `loadSession`. */
export interface LoadModelOptions {
  /** Matching original HF checkpoint supplying Qwen4 MTP and vision omitted by GGUF. */
  auxiliaryModelPath?: string;
  /** Discover a speculative draft companion on disk (Qwen/Inkling2 DFlash2, Hy4-flash DFly2-B6; default true). Explicit draftModelPath wins. */
  autoLoadDraft?: boolean;
  /**
   * Optional auto-discovered external draft checkpoint path for `inkling2` and
   * `hy_v4_flash` (soft fallback on load failure when `autoLoadDraft` is enabled).
   */
  autoDraftModelPath?: string;
  /**
   * Directory of an external draft checkpoint (config.json +
   * model.safetensors) loaded alongside the target for speculative decoding.
   * Gemma4 accepts either a DSpark draft or a Google gemma-4 assistant draft
   * (`google/gemma-4-*-it-assistant`); the variant is auto-detected from
   * the draft's config.json (`model_type` `gemma4_assistant` /
   * `gemma4_unified_assistant` → assistant, `architectures` containing
   * `Gemma4DSparkModel` → DSpark). When omitted, Gemma4 automatically loads
   * an embedded draft from `<modelPath>/draft/` when present. Draft decoding
   * runs on the flat KV-cache path, so the target checkpoint must not
   * explicitly enable `use_block_paged_cache`.
   *
   * `qwen3_5`, `qwen3_5_moe`, and `inkling2` accept a matching `DFlash2DraftModel`
   * companion, such as `z-lab/Qwen3.8-27B-DFlash2` for dense targets,
   * `incoai/Qwen3.6-35B-A3B-DFlash2` for 35B-A3B MoE, or `incoai/Inkling-2-Mini-DFlash2`
   * for Inkling-2-Mini. It shares the target embedding and LM head, validates all
   * companion tensors at load time, and takes precedence over an inline target MTP
   * head or bundled DSpark draft. `qwen4_exp` accepts
   * `incoai/Qwen3.8-Flash-Next-DFlash2`, only from this option (it is never
   * discovered): a turn that sets `enableMtp` runs its cycle when it starts
   * alone on a whole store whose banks are filled.
   *
   * `hy_v4_flash` accepts a matching `HY4DFlyDraftModel` (`hy4_angelspec_draft`)
   * companion such as `AngelSlim/Hy4-flash-DFly2-B6` (strict when passed via
   * `draftModelPath`; when omitted and `autoLoadDraft` is enabled on Metal,
   * `<modelDir>/draft/` or a sibling `hy4-flash-dfly2-b6/` is discovered
   * automatically with soft fallback to native MTP or pure AR).
   * Other model families reject this option.
   */
  draftModelPath?: string;
  /**
   * Full-attention K/V format of the block-paged pool for `qwen3_5`,
   * `qwen3_5_moe` and `qwen4_exp` targets: `'int8'` — per-token symmetric
   * int8 rows with one fp32 scale each, halving K/V memory and read
   * bandwidth at a small, measured quality cost — or `'bf16'`. Unset: int8
   * where the int8 kernels serve the model (qwen3_5 / MoE: Metal, 256-wide
   * heads, BF16 compute; qwen4_exp: head 128 or 256), bf16 elsewhere. An
   * explicit `'int8'` the kernels cannot serve, or on a load with no pool
   * (qwen3_5 / MoE off Metal), fails the load; other model families reject
   * it.
   */
  kvFormat?: 'fp8' | 'int8' | 'bf16';
  /**
   * Metal memory budget in bytes for `qwen3_5`, `qwen3_5_moe` and `qwen4_exp`
   * targets (`--max-memory`). It can only lower the automatic budget the
   * load's memory plan derives from the working set; the plan sizes the KV
   * pool and the windows from it (and for `qwen4_exp` the expert store).
   * `hy_v4_flash` sizes its expert cache within it. Other model families
   * reject it.
   */
  maxMemoryBytes?: number;
  /**
   * Context token limit for `qwen3_5`, `qwen3_5_moe`, `qwen4_exp`, and
   * `inkling2` targets (`--max-context`), 1 to 1,048,576 (YaRN targets capped
   * at 1,010,000): every turn holds at most this many
   * tokens, and the load fails when its memory plan holds fewer. Past the
   * native window the target's RoPE takes YaRN, which is static and changes
   * answers at every length. `hy_v4_flash` takes it too, capped at 262,144
   * with no YaRN. Other model families reject it.
   */
  maxContextTokens?: number;
  /**
   * Decode time owed per unit of prefill time while other requests generate,
   * for `qwen3_5` and `qwen3_5_moe` targets (`--decode-share`): nonnegative
   * and finite, default 0.5. Other model families reject it.
   */
  decodeShare?: number;
  /**
   * Int8 activations of `qwen3_5` and `qwen3_5_moe` targets
   * (`--activations`): `'auto'` lets the paged attention over an int8 pool
   * score int8 query codes for every query row at KV position 7,168 or
   * later, in prefill, verify and decode alike, on Apple10 GPUs (M5) and
   * later; `'bf16'` keeps every query bf16. Unset: `'auto'` for a `qwen3_5`
   * load with a DFlash2 draft, `'bf16'` for a `qwen3_5` load with none and
   * for `qwen3_5_moe`. Other model families reject it.
   */
  activations?: 'auto' | 'bf16';
  /**
   * SSD state tier of `qwen3_5`, `qwen3_5_moe` and `qwen4_exp` targets
   * (`--max-cache-disk`): `'auto'` (the default), a decimal byte count, or
   * `'0'` (off). Whether it survives a restart is the paged KV disk cache
   * switch every family reads, `MLX_PERSIST_PAGED_CACHE`; off, the tier is
   * temporary. `hy_v4_flash` takes it for its stored states, with the same
   * switch. Other model families reject it, as they do `cacheDir`.
   */
  cacheDisk?: string;
  /** The persistent tier's root (`--cache-dir`); needs the switch on. */
  cacheDir?: string;
}

/** Capability flags on {@link ModelFamilyData} that gate {@link LoadModelOptions} keys. */
export type FamilyLoadOptionFlag = Extract<keyof ModelFamilyData, `accepts${string}`>;

/** Keys of {@link LoadModelOptions} gated by a per-family `accepts*` capability flag. */
export type GatedLoadOptionKey = Exclude<keyof LoadModelOptions, 'autoLoadDraft' | 'autoDraftModelPath'>;

/**
 * Single declarative table mapping every `accepts*` capability flag on
 * {@link MODEL_FAMILY_DATA} to the {@link LoadModelOptions} keys it gates and
 * the human-facing label used in validation errors.
 */
export const FAMILY_LOAD_OPTION_SPECS = {
  acceptsAuxiliaryModel: {
    keys: ['auxiliaryModelPath'],
    label: 'auxiliaryModelPath',
  },
  acceptsDraftModel: {
    keys: ['draftModelPath'],
    label: 'draftModelPath (speculative-decoding draft)',
  },
  acceptsMaxMemory: {
    keys: ['maxMemoryBytes'],
    label: 'maxMemoryBytes (Metal memory budget)',
  },
  acceptsMaxContext: {
    keys: ['maxContextTokens'],
    label: 'maxContextTokens (context token limit)',
  },
  acceptsActivations: {
    keys: ['activations'],
    label: 'activations (int8 activations)',
  },
  acceptsDecodeShare: {
    keys: ['decodeShare'],
    label: 'decodeShare (decode time owed per unit of prefill time)',
  },
  acceptsCacheDisk: {
    keys: ['cacheDisk', 'cacheDir'],
    label: 'cacheDisk and cacheDir (the SSD state tier)',
  },
  acceptsKvFormat: {
    keys: ['kvFormat'],
    label: 'kvFormat (K/V cache format)',
  },
} as const satisfies Record<
  FamilyLoadOptionFlag,
  { readonly keys: readonly GatedLoadOptionKey[]; readonly label: string }
>;

type CoveredLoadOptionKey = (typeof FAMILY_LOAD_OPTION_SPECS)[FamilyLoadOptionFlag]['keys'][number];
// Compile-time completeness gate: every gated LoadModelOptions key must appear in FAMILY_LOAD_OPTION_SPECS.
const _assertAllGatedLoadOptionsCovered: Exclude<GatedLoadOptionKey, CoveredLoadOptionKey> extends never
  ? true
  : never = true;
void _assertAllGatedLoadOptionsCovered;

const FAMILY_LOAD_OPTION_ENTRIES = Object.entries(FAMILY_LOAD_OPTION_SPECS) as ReadonlyArray<
  [FamilyLoadOptionFlag, (typeof FAMILY_LOAD_OPTION_SPECS)[FamilyLoadOptionFlag]]
>;

type AcceptedLoadOptionKeyForRow<Row> = {
  [F in FamilyLoadOptionFlag]: Row extends { readonly [K in F]: true }
    ? (typeof FAMILY_LOAD_OPTION_SPECS)[F]['keys'][number]
    : never;
}[FamilyLoadOptionFlag];

/** Subset of {@link LoadModelOptions} accepted by family `Id`. */
export type FamilyLoadOptions<Id extends ModelType = ModelType> = Pick<
  LoadModelOptions,
  AcceptedLoadOptionKeyForRow<(typeof FAMILY_ROWS)[Id]>
>;

function formatFamilyList(ids: readonly string[]): string {
  if (ids.length <= 1) return ids[0] ?? 'no';
  return `${ids.slice(0, -1).join(', ')} and ${ids[ids.length - 1]}`;
}

/**
 * Validate that every capability-gated option set on `options` is accepted by
 * `modelType`. Throws a descriptive error listing the supporting families from
 * {@link MODEL_FAMILY_DATA} when an unsupported option is passed.
 */
export function validateFamilyLoadOptions(
  modelType: ModelType,
  modelPath: string,
  options: LoadModelOptions | undefined,
): void {
  if (options === undefined) return;
  const family = familyDataFor(modelType);
  if (family === undefined) {
    throw new Error(`Internal error: missing model family descriptor for "${modelType}"`);
  }
  const rows: readonly ModelFamilyData[] = MODEL_FAMILY_DATA;
  for (const [flag, spec] of FAMILY_LOAD_OPTION_ENTRIES) {
    if (!spec.keys.some((key) => options[key] !== undefined)) continue;
    if (family[flag] === true) continue;
    const supported = rows.filter((row) => row[flag] === true).map((row) => row.id);
    const verb = spec.keys.length > 1 ? 'are' : 'is';
    throw new Error(
      `${spec.label} ${verb} only supported by ${formatFamilyList(supported)} models; ${modelPath} has model_type "${modelType}"`,
    );
  }
}

/**
 * Return a shallow object containing only the defined capability-gated
 * {@link LoadModelOptions} accepted by `modelType`.
 */
export function filterFamilyLoadOptions<Id extends ModelType>(
  modelType: Id,
  options: LoadModelOptions | undefined,
): FamilyLoadOptions<Id>;
export function filterFamilyLoadOptions(modelType: string, options: LoadModelOptions | undefined): LoadModelOptions;
export function filterFamilyLoadOptions(modelType: string, options: LoadModelOptions | undefined): LoadModelOptions {
  if (options === undefined) return {};
  const family = familyDataFor(modelType);
  if (family === undefined) return {};
  const filtered: Record<string, unknown> = {};
  for (const [flag, spec] of FAMILY_LOAD_OPTION_ENTRIES) {
    if (family[flag] !== true) continue;
    for (const key of spec.keys) {
      const value = options[key];
      if (value !== undefined && value !== null) filtered[key] = value;
    }
  }
  return filtered as LoadModelOptions;
}
