//! Chat parameter extraction and request-budget helpers.
//!
//! `ChatConfig` → `ChatParams` extraction with defaults, the
//! reasoning-effort → thinking resolution helpers, the KV-capacity /
//! generated-capacity budget helpers.

use napi::bindgen_prelude::*;
use sha2::{Digest, Sha256};

use crate::engine::types::ChatConfig;
use crate::sampling::SamplingConfig;

/// Sampling + stop-token defaults parsed from a model's
/// `generation_config.json` (via
/// [`crate::engine::persistence::parse_generation_defaults`]) and applied
/// when a request leaves the matching field unspecified.
///
/// # Override order (`generation_config.json` vs `config.json`)
///
/// The two files do NOT contend for the same fields: sampling comes from
/// `generation_config.json`, stop tokens are a *union*, and `config.json`
/// supplies no sampling values at all.
///
/// ## Sampling — `temperature` / `top_k` / `top_p` / `min_p` / `repetition_penalty`
///
/// ```text
/// highest wins                     resolution: request.or(gen_config).unwrap_or(builtin)
///   1. request value (per call)    ── overrides everything below
///   2. generation_config.json      ── this struct
///   3. sampler builtin fallback    ── temp 1.0 · top_k 0 · top_p 1.0 · min_p 0.0 · rep_pen 1.0
///
///   config.json  ── contributes NOTHING (the per-family Config struct has
///                   no temperature/top_k/top_p/min_p/repetition_penalty field)
/// ```
///
/// The per-field pre-fill ([`apply_generation_defaults`]) fills a request
/// field only when it is `None`, so an explicit request value always wins.
/// The builtin fallbacks are applied LAST, not here: the four
/// `SamplingConfig` fields via `unwrap_or` in the sampler, and
/// `repetition_penalty`'s `1.0` in [`extract_chat_params`].
///
/// ## Stop tokens — `eos_token_ids` is a UNION, never an override
///
/// The single decode stop site (`run_decode_loop`,
/// `token_id == eos_id || extra_eos_ids.contains(&token_id)`) ORs the
/// session's primary EOS against this set — it never replaces it:
///
/// ```text
/// ChatML families (qwen3, qwen3_5, qwen3_5_moe, lfm2):
///   primary eos_id  = TOKENIZER <|im_end|>            (NOT config.json eos_token_id)
///   union           = generation_config.json eos ids  (this Vec, via extra_eos_ids())
///   config.json eos_token_id  ── deserialized into Config but UNUSED on the chat path
/// ```
///
/// So if `config.json` says `eos = A` and `generation_config.json` says
/// `eos = [B, C]`, a ChatSession turn stops on `<|im_end|> ∪ B ∪ C`; `A`
/// never stops (unless `A == <|im_end|>`). A missing or unparseable
/// `generation_config.json` yields an empty `Default` (all `None`, empty
/// `eos_token_ids`), so every path falls back to its builtin defaults.
///
/// # Two surfaces that differ from the above
///
/// * **Raw `model.generate()`** (qwen3 / qwen3_5 / qwen3_5_moe only — a
///   separate, non-ChatSession entrypoint) keeps the same sampling order,
///   including `do_sample == Some(false)` forcing greedy decoding
///   (`temperature = 0.0`) when the request omits `temperature`, via
///   [`ModelGenerationDefaults::effective_temperature`] — same as the
///   ChatSession path. It takes its *primary* EOS from `config.json`
///   (`self.config.eos_token_id`), still unioned with these ids. It honors
///   a `generation_config.json` `repetition_penalty` for qwen3 only;
///   qwen3_5/moe expose just the four `SamplingConfig` fields there, so
///   their `repetition_penalty` default applies on ChatSession (the
///   full-parity surface) but not on that minimal raw API.
/// * **Gemma4** routes its sampling defaults through its own `Config`
///   struct (`default_temperature` / `default_top_k` / `default_top_p`,
///   populated *from `generation_config.json`* at load — not `config.json`)
///   instead of this struct, with unset → `0.0` greedy. Its stop set is
///   `config.json` eos ∪ `generation_config.json` eos ∪ its turn
///   terminator — same union shape, no override.
#[derive(Debug, Clone, Default)]
pub struct ModelGenerationDefaults {
    pub temperature: Option<f64>,
    pub top_k: Option<i32>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    /// `do_sample` from `generation_config.json`. `Some(false)` selects
    /// greedy/argmax decoding (HuggingFace transformers semantics: when
    /// `do_sample=False`, `temperature` is ignored), mapped here to
    /// `temperature = 0.0`. `Some(true)` / `None` leave sampling untouched.
    pub do_sample: Option<bool>,
    pub eos_token_ids: Vec<u32>,
}

impl ModelGenerationDefaults {
    /// The effective temperature this checkpoint contributes when a request
    /// omits `temperature`. `do_sample == Some(false)` forces greedy
    /// (`Some(0.0)`), overriding any `temperature` in generation_config.json
    /// (HuggingFace transformers: do_sample=False ignores temperature);
    /// otherwise the file's `temperature`.
    pub(crate) fn effective_temperature(&self) -> Option<f64> {
        if self.do_sample == Some(false) {
            Some(0.0)
        } else {
            self.temperature
        }
    }
}

/// Pre-fill any unspecified sampling field of `cfg` from `d`.
///
/// Each field is filled only when the request left it `None`, so an
/// explicit request value always wins. A `None` default field is a
/// no-op. Stop tokens (`eos_token_ids`) are NOT applied here — the engine
/// folds them in via [`crate::engine::backend::ChatBackend::extra_eos_ids`].
///
/// When the request omits `temperature`, `do_sample == Some(false)` forces
/// greedy decoding by setting `temperature = 0.0`, overriding any
/// `temperature` the model's `generation_config.json` also carries (matching
/// HuggingFace transformers, where `do_sample=False` ignores `temperature`).
/// An explicit request temperature still wins via the `is_none()` guard.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn apply_generation_defaults(cfg: &mut ChatConfig, d: &ModelGenerationDefaults) {
    apply_generation_defaults_inner(cfg, d);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn apply_generation_defaults(cfg: &mut ChatConfig, d: &ModelGenerationDefaults) {
    apply_generation_defaults_inner(cfg, d);
}

fn apply_generation_defaults_inner(cfg: &mut ChatConfig, d: &ModelGenerationDefaults) {
    if cfg.temperature.is_none() {
        cfg.temperature = d.effective_temperature();
    }
    if cfg.top_k.is_none() {
        cfg.top_k = d.top_k;
    }
    if cfg.top_p.is_none() {
        cfg.top_p = d.top_p;
    }
    if cfg.min_p.is_none() {
        cfg.min_p = d.min_p;
    }
    if cfg.repetition_penalty.is_none() {
        cfg.repetition_penalty = d.repetition_penalty;
    }
}

/// Extracted chat parameters with defaults applied.
#[derive(Clone)]
pub struct ChatParams {
    /// Hashed physical prefix-cache security domain. Zero is the shared
    /// default domain used when the request omits `ChatConfig.cacheSalt`.
    pub cache_salt: u64,
    /// Logical owner for model-global auxiliary caches (currently Qwen3.5
    /// dense/MoE GDN checkpoints). Empty means an unscoped legacy caller.
    /// Deliberately separate from the paged-attention cache salt so owners can
    /// still share content-addressed physical KV blocks.
    pub cache_owner_id: String,
    /// Explicit interactive root for the bounded multi-owner sidecar policy.
    /// `None` preserves the legacy single-owner/two-checkpoint behavior.
    pub cache_root_owner_id: Option<String>,
    pub max_new_tokens: i32,
    pub repetition_penalty: f64,
    pub repetition_context_size: i32,
    pub presence_penalty: f64,
    pub presence_context_size: i32,
    pub frequency_penalty: f64,
    pub frequency_context_size: i32,
    pub max_consecutive_tokens: i32,
    pub max_ngram_repeats: i32,
    pub ngram_size: i32,
    pub sampling_config: Option<SamplingConfig>,
    pub report_performance: bool,
    pub perf_metrics: bool,
    pub reuse_cache: bool,
    pub include_reasoning: bool,
    /// Extra EOS ids unioned into every stop-check on the whole-turn
    /// cores (qwen3.5 dense/MoE VLM, MTP, paged-MTP). Real Qwen
    /// checkpoints ship `eos_token_id` as a list; the generic
    /// `run_decode_loop` path already unions these via
    /// `ChatBackend::extra_eos_ids`, but those cores stop only on the
    /// single primary `eos_token_id` unless this is populated from
    /// `ModelGenerationDefaults::eos_token_ids` at their build sites.
    /// Empty (`Vec::new()`) on the generic path → every union check is a
    /// true no-op (`[].contains()` is always false).
    pub extra_eos_ids: Vec<u32>,
    /// MTP: opt-in flag enabling the Multi-Token Prediction speculative
    /// decode loop. Effective only on the dense compiled path AND when
    /// the model checkpoint carries an MTP head
    /// (`Qwen35Inner::has_mtp_weights`). The eager Rust forward, the
    /// paged path, MoE, and VLM decode loops all continue to use the
    /// single-token `decode_loop!` macro regardless. Default: `false`.
    pub enable_mtp: bool,
    /// MTP: number of draft tokens per speculative cycle, fed to the
    /// `forward_mtp_draft_compiled` / `forward_mtp_verify_compiled` FFI.
    /// Must be in `[1, 5]` to satisfy the verify-FFI contract. Default:
    /// 1 on the current bf16 MTP-head lane. When
    /// `mtp_adaptive_depth = true`, this value is only used as the
    /// initial depth — the `AdaptiveDepthPolicy` picks per-cycle.
    pub mtp_depth: usize,
    /// MTP: when true, the decode loop runs an `AdaptiveDepthPolicy`
    /// (`adaptive_depth.rs`) that picks the draft depth per cycle by
    /// maximising per-depth EMA of `accepted_tokens / cycle_wall_ns`.
    /// When false, the loop pins `mtp_depth` for every cycle.
    ///
    /// Default resolution (`extract_chat_params`):
    ///   * User set `mtpAdaptiveDepth` explicitly → use that.
    ///   * User set `mtpDepth` (a fixed numeric depth) but NOT
    ///     `mtpAdaptiveDepth` → `false` (pin to user's depth).
    ///   * Neither field set → `false` (pin to default depth 1). Set
    ///     `mtpAdaptiveDepth=true` explicitly to enable the adaptive
    ///     policy.
    ///
    /// Families may post-resolve this generic default. Gemma4 DSpark and
    /// Muse-Glimmer DFlash enable their measured target-AR break-even guard
    /// when both raw fields are unset.
    pub mtp_adaptive_depth: bool,
}

/// Resolve the effective `enable_thinking` value from `reasoning_effort`.
///
/// In vLLM, `enable_thinking` is a low-level template kwarg nested inside
/// `chat_template_kwargs`. `reasoning_effort` is the user-facing control that
/// drives it. This function maps the user-facing API to the template parameter.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve_enable_thinking(config: &ChatConfig) -> Option<bool> {
    resolve_enable_thinking_inner(config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_enable_thinking(config: &ChatConfig) -> Option<bool> {
    resolve_enable_thinking_inner(config)
}

fn resolve_enable_thinking_inner(config: &ChatConfig) -> Option<bool> {
    match config.reasoning_effort.as_deref() {
        Some("none" | "off") => Some(false),
        Some("minimal" | "low" | "medium" | "high" | "xhigh" | "max") => Some(true),
        _ => None, // not set → default (template decides, typically true)
    }
}

/// Default thinking-token budget for models whose chat template CANNOT suppress thinking
/// (e.g. LFM2). None = unlimited. Qwen3.5 must NOT call this (its template honors enable_thinking).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn default_thinking_budget_for_effort(reasoning_effort: Option<&str>) -> Option<i32> {
    default_thinking_budget_for_effort_inner(reasoning_effort)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn default_thinking_budget_for_effort(reasoning_effort: Option<&str>) -> Option<i32> {
    default_thinking_budget_for_effort_inner(reasoning_effort)
}

fn default_thinking_budget_for_effort_inner(reasoning_effort: Option<&str>) -> Option<i32> {
    match reasoning_effort {
        Some("none" | "off") => Some(0), // force </think> ASAP → minimal thinking
        Some("minimal" | "low") => Some(256), // small cap; short reasoning still leaves room to answer
        _ => None, // medium/high/unset → unlimited (preserves current default)
    }
}

/// Declarative thinking-mode policy for one family. [`resolve`] turns
/// this + the request `ChatConfig` into the concrete
/// [`crate::engine::backend::ThinkingSetup`] the engine feeds
/// `ReasoningTracker::from_setup`.
pub enum ThinkingPolicy {
    /// No think-budget machinery: tracker permanently outside a think
    /// block (`enabled:false, budget:None`). gemma4.
    None,
    /// Honor the chat template's `enable_thinking` (default-on when
    /// unset); budget = the explicit `thinking_token_budget` only. qwen3 /
    /// qwen3_5 / qwen3_5_moe. This is the DEFAULT policy.
    TemplateHonoring,
    /// Always inside a think block; explicit `thinking_token_budget`
    /// wins, else derive from `reasoning_effort` via
    /// [`default_thinking_budget_for_effort`]. lfm2 (whose template
    /// ignores `enable_thinking`). Footgun: `reasoning_effort:"low"` caps
    /// the budget to 256 but does NOT disable thinking (`enabled` stays
    /// `true`).
    AlwaysOnBudgetFromEffort,
    /// Dynamic open-token thinking policy for families whose prompt does NOT
    /// pre-open `<think>` (e.g. Inkling2 emits `<|content_thinking|>` dynamically):
    /// `ReasoningTracker` starts outside thinking and enters thinking when
    /// `ThinkEndResolution::think_open_id` is observed. When `reasoning_effort`
    /// disables thinking (`"none"` or numeric `0`) or `thinking_token_budget <= 0`,
    /// `resolve` keeps `enabled: true` with `budget: Some(0)` and
    /// `cycle_guard: false` so any dynamically opened thinking block is immediately
    /// closed while compliant turns incur zero work.
    OpenTokenHonoring,
}

/// Whether `config` disables thinking for [`ThinkingPolicy::OpenTokenHonoring`]
/// (`reasoning_effort = "none"`, numeric `0`, or `thinking_token_budget <= 0`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn is_open_token_thinking_disabled(config: &ChatConfig) -> bool {
    is_open_token_thinking_disabled_inner(config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn is_open_token_thinking_disabled(config: &ChatConfig) -> bool {
    is_open_token_thinking_disabled_inner(config)
}

fn is_open_token_thinking_disabled_inner(config: &ChatConfig) -> bool {
    matches!(resolve_enable_thinking(config), Some(false))
        || config
            .reasoning_effort
            .as_deref()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .is_some_and(|v| v == 0.0)
        || config.thinking_token_budget.is_some_and(|b| b <= 0)
}

/// Public `thinking_enabled` provenance reported in `ChatResult.thinking_enabled`
/// and the terminal `ChatStreamChunk.thinking_enabled`.
///
/// Distinct from [`resolve`]'s `ThinkingSetup::enabled` (which controls whether
/// `ReasoningTracker` is armed): [`ThinkingPolicy::OpenTokenHonoring`] keeps the
/// tracker armed with `budget = Some(0)` when reasoning effort or a non-positive
/// `thinking_token_budget` disables thinking (`"none"`, numeric `0`, or
/// `budget <= 0`), while public provenance still reports `false`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve_public_thinking_enabled(policy: ThinkingPolicy, config: &ChatConfig) -> bool {
    resolve_public_thinking_enabled_inner(policy, config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_public_thinking_enabled(policy: ThinkingPolicy, config: &ChatConfig) -> bool {
    resolve_public_thinking_enabled_inner(policy, config)
}

fn resolve_public_thinking_enabled_inner(policy: ThinkingPolicy, config: &ChatConfig) -> bool {
    match policy {
        ThinkingPolicy::OpenTokenHonoring => !is_open_token_thinking_disabled(config),
        ThinkingPolicy::None
        | ThinkingPolicy::TemplateHonoring
        | ThinkingPolicy::AlwaysOnBudgetFromEffort => {
            resolve_enable_thinking(config).unwrap_or(true)
        }
    }
}

/// Resolve a [`ThinkingPolicy`] + request config into the concrete
/// per-turn [`crate::engine::backend::ThinkingSetup`].
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve(
    policy: ThinkingPolicy,
    config: &ChatConfig,
) -> crate::engine::backend::ThinkingSetup {
    resolve_inner(policy, config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve(
    policy: ThinkingPolicy,
    config: &ChatConfig,
) -> crate::engine::backend::ThinkingSetup {
    resolve_inner(policy, config)
}

fn resolve_inner(
    policy: ThinkingPolicy,
    config: &ChatConfig,
) -> crate::engine::backend::ThinkingSetup {
    use crate::engine::backend::ThinkingSetup;
    let cycle_guard = config.thinking_cycle_guard.unwrap_or(false);
    match policy {
        ThinkingPolicy::None => ThinkingSetup {
            enabled: false,
            budget: None,
            cycle_guard: false,
        },
        ThinkingPolicy::TemplateHonoring => ThinkingSetup {
            enabled: resolve_enable_thinking(config).unwrap_or(true),
            budget: config.thinking_token_budget,
            cycle_guard,
        },
        ThinkingPolicy::AlwaysOnBudgetFromEffort => ThinkingSetup {
            enabled: true,
            budget: config
                .thinking_token_budget
                .or_else(|| default_thinking_budget_for_effort(config.reasoning_effort.as_deref())),
            cycle_guard,
        },
        ThinkingPolicy::OpenTokenHonoring => {
            if is_open_token_thinking_disabled(config) {
                ThinkingSetup {
                    enabled: true,
                    budget: Some(0),
                    cycle_guard: false,
                }
            } else {
                ThinkingSetup {
                    enabled: true,
                    budget: config.thinking_token_budget,
                    cycle_guard,
                }
            }
        }
    }
}

/// Resolve `include_reasoning` from config, with `reasoning_effort: "none" | "off"` default.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve_include_reasoning(config: &ChatConfig) -> bool {
    resolve_include_reasoning_inner(config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_include_reasoning(config: &ChatConfig) -> bool {
    resolve_include_reasoning_inner(config)
}

fn resolve_include_reasoning_inner(config: &ChatConfig) -> bool {
    config.include_reasoning.unwrap_or(!matches!(
        config.reasoning_effort.as_deref(),
        Some("none" | "off")
    ))
}

/// Extract ChatConfig fields into flat variables with defaults.
pub fn extract_chat_params(config: &ChatConfig) -> ChatParams {
    let perf_metrics = config.perf_metrics.unwrap_or(false);
    ChatParams {
        cache_salt: cache_salt(config.cache_salt.as_deref()),
        cache_owner_id: config.cache_owner_id.clone().unwrap_or_default(),
        cache_root_owner_id: config.cache_root_owner_id.clone(),
        // Nonpositive budgets clamp to 0 (AR-equivalent empty completion)
        // so downstream max_kv_len / cache sizing / the decode macro never
        // see a negative budget. This single point feeds qwen3_5
        // dense/paged + qwen3_5_moe (incl. MTP); it is the core backstop
        // behind the server-side reject in `/v1/responses`.
        max_new_tokens: config.max_new_tokens.unwrap_or(2048).max(0),
        repetition_penalty: config.repetition_penalty.unwrap_or(1.0),
        repetition_context_size: config.repetition_context_size.unwrap_or(256),
        presence_penalty: config.presence_penalty.unwrap_or(0.0),
        presence_context_size: config.presence_context_size.unwrap_or(20),
        frequency_penalty: config.frequency_penalty.unwrap_or(0.0),
        frequency_context_size: config.frequency_context_size.unwrap_or(20),
        max_consecutive_tokens: config
            .max_consecutive_tokens
            .unwrap_or(crate::sampling::DEFAULT_MAX_CONSECUTIVE_TOKENS),
        max_ngram_repeats: config
            .max_ngram_repeats
            .unwrap_or(crate::sampling::DEFAULT_MAX_NGRAM_REPEATS),
        ngram_size: config
            .ngram_size
            .unwrap_or(crate::sampling::DEFAULT_NGRAM_SIZE),
        sampling_config: Some(SamplingConfig {
            temperature: config.temperature,
            top_k: config.top_k,
            top_p: config.top_p,
            min_p: config.min_p,
        }),
        report_performance: config.report_performance.unwrap_or(false) || perf_metrics,
        perf_metrics,
        reuse_cache: config.reuse_cache.unwrap_or(true),
        include_reasoning: resolve_include_reasoning(config),
        // Empty by default; whole-turn cores populate this from
        // `ModelGenerationDefaults::eos_token_ids`. On the generic path
        // this stays empty so every union stop-check is a true no-op.
        extra_eos_ids: Vec::new(),
        // MTP defaults OFF. When MTP is enabled and the caller does not
        // choose a depth, pin depth 1: current M5 Max measurements show
        // deeper bf16 MTP-head cycles lose more verify/draft time than
        // they recover from acceptance.
        enable_mtp: config.enable_mtp.unwrap_or(false),
        // Clamp the SIGNED depth before casting to usize: a negative
        // `mtpDepth` (reachable via the public `ChatConfig` surface) would
        // otherwise wrap (`-1 as usize` == usize::MAX) and clamp UP to 5,
        // forcing the slowest/deepest MTP path. Clamping first preserves the
        // documented `<1 → 1` behavior.
        mtp_depth: config
            .mtp_depth
            .map(|d| d.clamp(1, 5) as usize)
            .unwrap_or(1),
        // Adaptive depth policy is opt-in by default. An explicit
        // `mtpAdaptiveDepth` always wins. See
        // `ChatParams::mtp_adaptive_depth` docs.
        mtp_adaptive_depth: config.mtp_adaptive_depth.unwrap_or(false),
    }
}

/// Reduce the public string cache domain to the adapter's compact identity.
/// SHA-256 avoids exposing caller strings in allocator metadata; the leading
/// 64 bits are sufficient for the existing `u64` cache-hash contract. Reserve
/// zero as the no-domain sentinel even for the vanishingly unlikely digest
/// prefix of all zeroes.
pub fn cache_salt(value: Option<&str>) -> u64 {
    let Some(value) = value else {
        return 0;
    };
    let digest = Sha256::digest(value.as_bytes());
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(bytes).max(1)
}

/// Round a `(prefill_len + max_new_tokens)` token budget up to the next multiple of 256
/// for KV-cache capacity sizing. Computed in i64 so a hostile or absurd `max_new_tokens`
/// near `i32::MAX` cannot overflow the i32 sum (which would panic in debug / silently wrap
/// in release) before cache initialization. Inputs are floored at 0 (callers already clamp
/// budgets to >= 0 via `extract_chat_params`; this is defense in depth — for any
/// non-negative input the result equals
/// `((prefill_len + max_new_tokens + 255) / 256) * 256`).
///
/// Returns `Err` when the rounded capacity would exceed `i32::MAX`, since the native
/// cache/FFI APIs are i32-typed; the caller surfaces this as a normal request error
/// instead of overflowing.
pub fn kv_capacity_round_up(prefill_len: i32, max_new_tokens: i32) -> Result<i32> {
    let total = (prefill_len.max(0) as i64) + (max_new_tokens.max(0) as i64) + 255;
    let rounded = (total / 256) * 256;
    if rounded > i32::MAX as i64 {
        return Err(Error::from_reason(format!(
            "requested KV-cache capacity {rounded} (prefill_len={prefill_len} + \
             max_new_tokens={max_new_tokens}, rounded up to a multiple of 256) exceeds the \
             maximum supported size of {}",
            i32::MAX
        )));
    }
    Ok(rounded as i32)
}

/// Saturating variant for DISPLAY/TRACE only — never errors. Clamps to the largest
/// multiple of 256 representable in i32. MUST NOT be used to size a real allocation.
pub fn kv_capacity_round_up_saturating(prefill_len: i32, max_new_tokens: i32) -> i32 {
    kv_capacity_round_up(prefill_len, max_new_tokens).unwrap_or((i32::MAX / 256) * 256)
}

/// Eager-allocation cap for generated-output `Vec::with_capacity` hints. A
/// `Vec::with_capacity` reserves memory immediately, so a hostile-but-accepted
/// token budget near `i32::MAX` would otherwise reserve gigabytes up front
/// (~8 GiB for a `Vec<u32>`). Real budgets up to this cap pre-allocate exactly;
/// larger budgets pre-allocate this much then grow via amortized doubling (a few
/// reallocs of a few KiB — negligible next to multi-second decode). Bounding the
/// HINT changes no observable behavior because the Vec still grows to hold every
/// generated token.
pub const GENERATED_CAPACITY_HINT_CAP: usize = 8192;

/// Bounded `Vec::with_capacity` hint for a generated-output buffer (tokens or
/// logprobs) sized from an untrusted `max_new_tokens` budget. Floors negatives at
/// 0 (so a negative budget can never produce a `usize::MAX` capacity that aborts)
/// and caps the eager reservation at [`GENERATED_CAPACITY_HINT_CAP`]; the buffer
/// still grows as needed during decode.
pub fn generated_capacity_hint(max_new_tokens: i32) -> usize {
    (max_new_tokens.max(0) as usize).min(GENERATED_CAPACITY_HINT_CAP)
}
