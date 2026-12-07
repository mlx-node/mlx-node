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
pub(crate) fn apply_generation_defaults(cfg: &mut ChatConfig, d: &ModelGenerationDefaults) {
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
pub(crate) fn resolve_enable_thinking(config: &ChatConfig) -> Option<bool> {
    match config.reasoning_effort.as_deref() {
        Some("none" | "off") => Some(false),
        Some("minimal" | "low" | "medium" | "high" | "xhigh" | "max") => Some(true),
        _ => None, // not set → default (template decides, typically true)
    }
}

/// Default thinking-token budget for models whose chat template CANNOT suppress thinking
/// (e.g. LFM2). None = unlimited. Qwen3.5 must NOT call this (its template honors enable_thinking).
pub(crate) fn default_thinking_budget_for_effort(reasoning_effort: Option<&str>) -> Option<i32> {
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
pub(crate) fn is_open_token_thinking_disabled(config: &ChatConfig) -> bool {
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
pub(crate) fn resolve_public_thinking_enabled(policy: ThinkingPolicy, config: &ChatConfig) -> bool {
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
pub(crate) fn resolve(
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
pub(crate) fn resolve_include_reasoning(config: &ChatConfig) -> bool {
    config.include_reasoning.unwrap_or(!matches!(
        config.reasoning_effort.as_deref(),
        Some("none" | "off")
    ))
}

/// Extract ChatConfig fields into flat variables with defaults.
pub fn extract_chat_params(config: &ChatConfig) -> ChatParams {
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
        report_performance: config.report_performance.unwrap_or(false),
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

#[cfg(test)]
mod cache_salt_tests {
    use super::cache_salt;

    #[test]
    fn cache_salt_is_stable_distinct_and_reserves_zero_for_shared_cache() {
        assert_eq!(cache_salt(None), 0);
        let tenant_a = cache_salt(Some("tenant-a/high-entropy-secret"));
        assert_ne!(tenant_a, 0);
        assert_eq!(tenant_a, cache_salt(Some("tenant-a/high-entropy-secret")));
        assert_ne!(tenant_a, cache_salt(Some("tenant-b/high-entropy-secret")));
    }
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

#[cfg(test)]
mod mtp_params_tests {
    //! MTP defaults + override plumbing for `ChatParams`. No Metal
    //! required; purely tests the `ChatConfig → ChatParams` extraction.

    use super::extract_chat_params;
    use crate::engine::types::ChatConfig;

    fn base_config() -> ChatConfig {
        ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            max_new_tokens: None,
            max_new_tokens_is_default: None,
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            repetition_context_size: None,
            presence_penalty: None,
            presence_context_size: None,
            frequency_penalty: None,
            frequency_context_size: None,
            max_consecutive_tokens: None,
            max_ngram_repeats: None,
            ngram_size: None,
            tools: None,
            reasoning_effort: None,
            thinking_token_budget: None,
            thinking_cycle_guard: None,
            thinking_end_text: None,
            include_reasoning: None,
            report_performance: None,
            reuse_cache: None,
            enable_mtp: None,
            mtp_depth: None,
            mtp_adaptive_depth: None,
            prefix_breakpoint_hints: None,
        }
    }

    /// Defaults: MTP off, depth 1.
    #[test]
    fn defaults_disable_mtp() {
        let cfg = base_config();
        let p = extract_chat_params(&cfg);
        assert!(!p.enable_mtp, "enable_mtp must default to false");
        assert_eq!(p.mtp_depth, 1, "mtp_depth must default to 1");
    }

    #[test]
    fn cache_owner_defaults_empty_and_preserves_explicit_session_id() {
        let defaults = extract_chat_params(&base_config());
        assert_eq!(defaults.cache_owner_id, "");
        assert_eq!(defaults.cache_root_owner_id, None);

        let mut cfg = base_config();
        cfg.cache_owner_id = Some("pi-child-42".to_owned());
        cfg.cache_root_owner_id = Some("pi-root-7".to_owned());
        let explicit = extract_chat_params(&cfg);
        assert_eq!(explicit.cache_owner_id, "pi-child-42");
        assert_eq!(explicit.cache_root_owner_id.as_deref(), Some("pi-root-7"));
    }

    /// User override: `enable_mtp=true`, `mtp_depth=2` flows through.
    #[test]
    fn user_overrides_pass_through() {
        let mut cfg = base_config();
        cfg.enable_mtp = Some(true);
        cfg.mtp_depth = Some(2);
        let p = extract_chat_params(&cfg);
        assert!(p.enable_mtp);
        assert_eq!(p.mtp_depth, 2);
    }

    /// Depth clamping: <1 clamps to 1, >5 clamps to 5.
    #[test]
    fn depth_clamps_to_verify_ffi_range() {
        let mut cfg = base_config();
        cfg.mtp_depth = Some(0);
        let p = extract_chat_params(&cfg);
        assert_eq!(p.mtp_depth, 1, "mtp_depth=0 must clamp to 1");

        cfg.mtp_depth = Some(99);
        let p = extract_chat_params(&cfg);
        assert_eq!(
            p.mtp_depth, 5,
            "mtp_depth=99 must clamp to verify-FFI max 5"
        );

        // Negative depths are "<1" and must clamp to 1 — NOT wrap to
        // usize::MAX and clamp up to the slowest depth 5.
        cfg.mtp_depth = Some(-1);
        let p = extract_chat_params(&cfg);
        assert_eq!(p.mtp_depth, 1, "mtp_depth=-1 must clamp to 1, not 5");

        cfg.mtp_depth = Some(i32::MIN);
        let p = extract_chat_params(&cfg);
        assert_eq!(p.mtp_depth, 1, "mtp_depth=i32::MIN must clamp to 1");
    }

    /// `mtp_adaptive_depth` default resolution.
    ///
    ///   * Neither `mtpAdaptiveDepth` nor `mtpDepth` set → adaptive OFF.
    ///   * `mtpDepth` set, `mtpAdaptiveDepth` unset → adaptive OFF
    ///     (caller pinned a depth).
    ///   * `mtpAdaptiveDepth = Some(true)`, `mtpDepth` set → adaptive
    ///     ON (explicit field wins; depth becomes initial seed).
    ///   * `mtpAdaptiveDepth = Some(false)`, `mtpDepth` unset → OFF.
    #[test]
    fn adaptive_depth_default_resolution() {
        // Default: no fields set → adaptive OFF.
        let cfg = base_config();
        let p = extract_chat_params(&cfg);
        assert!(
            !p.mtp_adaptive_depth,
            "mtp_adaptive_depth must default to false when neither field is set"
        );

        // User pinned depth → adaptive OFF.
        let mut cfg = base_config();
        cfg.mtp_depth = Some(4);
        let p = extract_chat_params(&cfg);
        assert!(
            !p.mtp_adaptive_depth,
            "setting mtpDepth alone must pin (adaptive OFF)"
        );
        assert_eq!(p.mtp_depth, 4);

        // Explicit adaptive=true with pinned depth → adaptive ON.
        let mut cfg = base_config();
        cfg.mtp_depth = Some(2);
        cfg.mtp_adaptive_depth = Some(true);
        let p = extract_chat_params(&cfg);
        assert!(p.mtp_adaptive_depth);
        assert_eq!(p.mtp_depth, 2, "depth becomes the initial seed");

        // Explicit adaptive=false with no depth → OFF (uses default 1).
        let mut cfg = base_config();
        cfg.mtp_adaptive_depth = Some(false);
        let p = extract_chat_params(&cfg);
        assert!(!p.mtp_adaptive_depth);
        assert_eq!(p.mtp_depth, 1);
    }

    /// Repetition cutoff is OFF by default: with all three knobs unset the
    /// resolved params are zero, which the `check_consecutive` / `check_ngram`
    /// guards treat as disabled. This matches vLLM, which ships no
    /// repetition-stop heuristic out of the box.
    #[test]
    fn repetition_cutoff_disabled_by_default() {
        let cfg = base_config();
        let p = extract_chat_params(&cfg);
        assert_eq!(
            p.max_consecutive_tokens, 0,
            "max_consecutive_tokens must default to 0 (disabled)"
        );
        assert_eq!(
            p.max_ngram_repeats, 0,
            "max_ngram_repeats must default to 0 (disabled)"
        );
        assert_eq!(p.ngram_size, 0, "ngram_size must default to 0 (disabled)");
    }

    /// Opt-in still works: a positive value re-enables detection and the
    /// per-request override wins over the disabled default.
    #[test]
    fn repetition_cutoff_opt_in_overrides_default() {
        let mut cfg = base_config();
        cfg.max_consecutive_tokens = Some(16);
        let p = extract_chat_params(&cfg);
        assert_eq!(
            p.max_consecutive_tokens, 16,
            "explicit max_consecutive_tokens must pass through"
        );
        // Knobs left unset stay at the disabled default.
        assert_eq!(p.max_ngram_repeats, 0);
        assert_eq!(p.ngram_size, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference closed-form the helper must reproduce on the valid
    /// (non-overflowing, non-negative) range.
    fn legacy_round_up(prefill_len: i32, max_new_tokens: i32) -> i32 {
        ((prefill_len + max_new_tokens + 255) / 256) * 256
    }

    #[test]
    fn kv_capacity_round_up_matches_legacy_formula() {
        // Spread of normal (prefill_len, max_new_tokens) pairs that cannot
        // overflow i32. For every non-negative non-overflowing input the
        // helper equals the reference closed-form.
        let cases = [
            (0, 0),
            (1, 1),
            (255, 1),
            (256, 1),
            (1000, 2048),
            (10, 2038),
            (4096, 0),
            (0, 4096),
            (8192, 8192),
            (123_456, 654_321),
        ];
        for (p, m) in cases {
            let expected = legacy_round_up(p, m);
            assert_eq!(
                kv_capacity_round_up(p, m).unwrap(),
                expected,
                "kv_capacity_round_up({p}, {m}) must match the reference closed-form"
            );
        }
        // Spot-check a couple of the trickier ones by hand.
        assert_eq!(kv_capacity_round_up(0, 0).unwrap(), 0);
        assert_eq!(kv_capacity_round_up(1, 1).unwrap(), 256);
        assert_eq!(kv_capacity_round_up(255, 1).unwrap(), 256);
        assert_eq!(kv_capacity_round_up(256, 1).unwrap(), 512);
        // 10 + 2038 + 255 = 2303; 2303 / 256 = 8; 8 * 256 = 2048.
        assert_eq!(kv_capacity_round_up(10, 2038).unwrap(), 2048);
    }

    #[test]
    fn kv_capacity_round_up_boundary_exact() {
        // Largest representable multiple of 256 in i32.
        assert_eq!((i32::MAX / 256) * 256, 2_147_483_392);

        // Already a multiple of 256 (after +255 it lands exactly on i32::MAX,
        // which floors back to 2_147_483_392) — no overflow.
        assert_eq!(
            kv_capacity_round_up(0, 2_147_483_392).unwrap(),
            2_147_483_392
        );

        // One more token rounds up to 2_147_483_648 (> i32::MAX) -> Err.
        assert!(kv_capacity_round_up(0, 2_147_483_393).is_err());

        // Any non-empty prompt + an i32::MAX budget would overflow a naive
        // i32 sum; the i64 computation surfaces it as a clean Err instead.
        assert!(kv_capacity_round_up(1, i32::MAX).is_err());

        // i32::MAX budget alone already rounds up past i32::MAX -> Err.
        assert!(kv_capacity_round_up(0, i32::MAX).is_err());
    }

    #[test]
    fn kv_capacity_round_up_saturating_never_panics() {
        // Saturating variant clamps to the largest in-range multiple of 256
        // instead of erroring — for display/trace only.
        assert_eq!(kv_capacity_round_up_saturating(1, i32::MAX), 2_147_483_392);
        // Valid inputs pass through unchanged.
        assert_eq!(kv_capacity_round_up_saturating(1, 1), 256);
    }

    #[test]
    fn kv_capacity_round_up_floors_negative_inputs() {
        // Defense in depth: negative inputs are floored at 0 (callers already
        // clamp, but the helper must never produce a negative or wrapped size).
        assert_eq!(kv_capacity_round_up(-5, -5).unwrap(), 0);
        assert_eq!(kv_capacity_round_up(-1, 1).unwrap(), 256);
        // (256, -1000) floors to (256, 0): 256 + 0 + 255 = 511; 511/256 = 1; *256 = 256.
        assert_eq!(kv_capacity_round_up(256, -1000).unwrap(), 256);
        // Negative input must produce the SAME result as the floored positive input.
        assert_eq!(
            kv_capacity_round_up(256, -1000).unwrap(),
            kv_capacity_round_up(256, 0).unwrap()
        );
    }

    #[test]
    fn generated_capacity_hint_caps_and_floors() {
        // [high] scenario: a hostile-but-accepted budget near i32::MAX must NOT
        // trigger a multi-GiB eager reservation — the hint is capped.
        assert_eq!(generated_capacity_hint(i32::MAX), 8192);
        assert_eq!(
            generated_capacity_hint(i32::MAX),
            GENERATED_CAPACITY_HINT_CAP
        );
        // Negative budgets floor at 0 (never wrap to usize::MAX → abort).
        assert_eq!(generated_capacity_hint(-5), 0);
        assert_eq!(generated_capacity_hint(i32::MIN), 0);
        // Below-cap budgets pass through exactly (behavior-neutral pre-alloc).
        assert_eq!(generated_capacity_hint(0), 0);
        assert_eq!(generated_capacity_hint(100), 100);
        assert_eq!(generated_capacity_hint(2048), 2048);
        // Exact cap boundary.
        assert_eq!(generated_capacity_hint(8192), 8192);
        assert_eq!(generated_capacity_hint(8193), 8192);
    }

    #[test]
    fn effective_temperature_honors_do_sample() {
        // do_sample:false forces greedy (Some(0.0)) regardless of the
        // gen-config temperature — matching HuggingFace transformers, where
        // do_sample=False ignores temperature.
        let greedy_no_temp = ModelGenerationDefaults {
            do_sample: Some(false),
            ..Default::default()
        };
        assert_eq!(
            greedy_no_temp.effective_temperature(),
            Some(0.0),
            "do_sample:false with no temperature must force greedy 0.0"
        );

        let greedy_with_temp = ModelGenerationDefaults {
            temperature: Some(0.7),
            do_sample: Some(false),
            ..Default::default()
        };
        assert_eq!(
            greedy_with_temp.effective_temperature(),
            Some(0.0),
            "do_sample:false must override a gen-config temperature"
        );

        // do_sample:true returns the gen-config temperature unchanged.
        let sample_with_temp = ModelGenerationDefaults {
            temperature: Some(0.7),
            do_sample: Some(true),
            ..Default::default()
        };
        assert_eq!(
            sample_with_temp.effective_temperature(),
            Some(0.7),
            "do_sample:true must pass the gen-config temperature through"
        );

        // do_sample:None also returns the gen-config temperature unchanged.
        let unset_with_temp = ModelGenerationDefaults {
            temperature: Some(0.9),
            do_sample: None,
            ..Default::default()
        };
        assert_eq!(
            unset_with_temp.effective_temperature(),
            Some(0.9),
            "do_sample:None must pass the gen-config temperature through"
        );

        // do_sample:None with no temperature stays None (no-op default).
        assert_eq!(
            ModelGenerationDefaults::default().effective_temperature(),
            None,
            "no do_sample and no temperature must stay None"
        );
    }

    #[test]
    fn test_default_thinking_budget_for_effort() {
        // none / off → Some(0): force </think> ASAP (minimal thinking).
        assert_eq!(default_thinking_budget_for_effort(Some("none")), Some(0));
        assert_eq!(default_thinking_budget_for_effort(Some("off")), Some(0));
        // minimal / low → Some(256): small cap.
        assert_eq!(
            default_thinking_budget_for_effort(Some("minimal")),
            Some(256)
        );
        assert_eq!(default_thinking_budget_for_effort(Some("low")), Some(256));
        // medium / high / unset / unknown → None (unlimited; preserves default).
        assert_eq!(default_thinking_budget_for_effort(Some("medium")), None);
        assert_eq!(default_thinking_budget_for_effort(Some("high")), None);
        assert_eq!(default_thinking_budget_for_effort(None), None);
        assert_eq!(default_thinking_budget_for_effort(Some("bogus")), None);
    }

    #[test]
    fn reasoning_effort_off_matches_none_across_params_helpers() {
        let off_cfg = ChatConfig {
            reasoning_effort: Some("off".to_string()),
            ..ChatConfig::default()
        };
        let none_cfg = ChatConfig {
            reasoning_effort: Some("none".to_string()),
            ..ChatConfig::default()
        };

        assert_eq!(resolve_enable_thinking(&off_cfg), Some(false));
        assert_eq!(
            resolve_enable_thinking(&off_cfg),
            resolve_enable_thinking(&none_cfg)
        );
        assert!(!resolve_include_reasoning(&off_cfg));
        assert_eq!(
            resolve_include_reasoning(&off_cfg),
            resolve_include_reasoning(&none_cfg)
        );
        assert!(is_open_token_thinking_disabled(&off_cfg));

        let explicit_include = ChatConfig {
            include_reasoning: Some(true),
            ..off_cfg.clone()
        };
        assert!(resolve_include_reasoning(&explicit_include));

        for policy in [
            || ThinkingPolicy::None,
            || ThinkingPolicy::TemplateHonoring,
            || ThinkingPolicy::AlwaysOnBudgetFromEffort,
            || ThinkingPolicy::OpenTokenHonoring,
        ] {
            assert!(!resolve_public_thinking_enabled(policy(), &off_cfg));
            let off_setup = resolve(policy(), &off_cfg);
            let none_setup = resolve(policy(), &none_cfg);
            assert_eq!(off_setup.enabled, none_setup.enabled);
            assert_eq!(off_setup.budget, none_setup.budget);
            assert_eq!(off_setup.cycle_guard, none_setup.cycle_guard);
        }
    }

    #[test]
    fn the_cycle_guard_is_off_unless_the_request_sets_it() {
        use crate::engine::backend::ThinkEndResolution;
        use crate::engine::penalties::{ReasoningClose, ReasoningTracker};
        let close = ThinkEndResolution {
            think_end_id: Some(9),
            think_end_str: Some("</think>".to_string()),
            thinking_end: std::sync::Arc::from([8, 9]),
            think_end_extra_ids: Vec::new(),
            think_open_id: None,
        };
        let run = |policy: ThinkingPolicy, guard: Option<bool>| {
            let config = ChatConfig {
                thinking_cycle_guard: guard,
                ..ChatConfig::default()
            };
            let mut tracker = ReasoningTracker::from_setup(&resolve(policy, &config), &close);
            let thought = (1000..1100).chain((0..).flat_map(|_| 2000..2300));
            for token in thought.take(1500) {
                if tracker.ending() {
                    break;
                }
                tracker.observe_token(token);
            }
            tracker.outcome()
        };
        for policy in [
            || ThinkingPolicy::TemplateHonoring,
            || ThinkingPolicy::AlwaysOnBudgetFromEffort,
        ] {
            let off = run(policy(), None);
            assert_eq!(off.close, Some(ReasoningClose::Open));
            assert_eq!((off.cut_at, off.cycle_period), (None, None));
            assert_eq!(off.tokens, 1500);
            let on = run(policy(), Some(true));
            assert_eq!((on.cut_at, on.cycle_period), (Some(764), Some(300)));
        }
        let none = run(ThinkingPolicy::None, Some(true));
        assert_eq!(none.close, None);
        assert_eq!(none.cycle_period, None);
    }

    #[test]
    fn open_token_honoring_policy_resolves_effort_budget_and_cycle_guard() {
        let default_cfg = ChatConfig::default();
        assert!(!is_open_token_thinking_disabled(&default_cfg));
        let setup = resolve(ThinkingPolicy::OpenTokenHonoring, &default_cfg);
        assert!(setup.enabled);
        assert_eq!(setup.budget, None);
        assert!(!setup.cycle_guard);

        // reasoning_effort = "none" keeps the dynamic-open tracker armed with budget = Some(0)
        // and cycle_guard = false, regardless of thinking_token_budget (None, Some(0), Some(128)).
        for (budget, guard) in [(None, None), (Some(0), None), (Some(128), Some(true))] {
            let none_cfg = ChatConfig {
                reasoning_effort: Some("none".to_string()),
                thinking_token_budget: budget,
                thinking_cycle_guard: guard,
                ..ChatConfig::default()
            };
            assert!(is_open_token_thinking_disabled(&none_cfg));
            let disabled = resolve(ThinkingPolicy::OpenTokenHonoring, &none_cfg);
            assert!(
                disabled.enabled,
                "OpenTokenHonoring must stay armed to cut dynamic thought blocks when effort=none"
            );
            assert_eq!(disabled.budget, Some(0));
            assert!(!disabled.cycle_guard);
        }

        // Numeric zero reasoning_effort spellings ("0", "0.0", "-0.0", "0.00") also enforce budget=0.
        for effort in ["0", "0.0", "-0.0", "0.00", " 0.0 "] {
            let zero_cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                thinking_token_budget: Some(128),
                thinking_cycle_guard: Some(true),
                ..ChatConfig::default()
            };
            assert!(
                is_open_token_thinking_disabled(&zero_cfg),
                "effort={effort:?} must disable open-token thinking"
            );
            let disabled = resolve(ThinkingPolicy::OpenTokenHonoring, &zero_cfg);
            assert!(disabled.enabled, "effort={effort:?} must stay armed");
            assert_eq!(disabled.budget, Some(0), "effort={effort:?} must cap to 0");
            assert!(!disabled.cycle_guard);
        }

        // Non-zero named and numeric efforts with positive budget preserve request budget and cycle_guard.
        for effort in ["low", "0.2", "0.9"] {
            let active_cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                thinking_token_budget: Some(64),
                thinking_cycle_guard: Some(true),
                ..ChatConfig::default()
            };
            assert!(
                !is_open_token_thinking_disabled(&active_cfg),
                "effort={effort:?} must not disable open-token thinking"
            );
            let enabled = resolve(ThinkingPolicy::OpenTokenHonoring, &active_cfg);
            assert!(enabled.enabled);
            assert_eq!(enabled.budget, Some(64));
            assert!(enabled.cycle_guard);
        }

        // Zero/non-positive `thinking_token_budget` disables open-token thinking (both when
        // `reasoning_effort` is unset and when paired with an explicit non-zero effort) so
        // prompt effort and tracker budget stay aligned without entering a cut loop.
        for (effort, budget) in [
            (None, 0),
            (None, -1),
            (Some("high"), 0),
            (Some("0.5"), 0),
            (Some("low"), -4),
        ] {
            let zero_budget_cfg = ChatConfig {
                reasoning_effort: effort.map(str::to_string),
                thinking_token_budget: Some(budget),
                thinking_cycle_guard: Some(true),
                ..ChatConfig::default()
            };
            assert!(
                is_open_token_thinking_disabled(&zero_budget_cfg),
                "effort={effort:?}, budget={budget} must disable open-token thinking"
            );
            assert!(
                !resolve_public_thinking_enabled(
                    ThinkingPolicy::OpenTokenHonoring,
                    &zero_budget_cfg
                ),
                "public thinking_enabled must be false for effort={effort:?}, budget={budget}"
            );
            let disabled = resolve(ThinkingPolicy::OpenTokenHonoring, &zero_budget_cfg);
            assert!(
                disabled.enabled,
                "tracker must stay armed as reactive cut backstop"
            );
            assert_eq!(disabled.budget, Some(0));
            assert!(!disabled.cycle_guard);
        }
    }

    #[test]
    fn open_token_honoring_disabled_effort_cuts_dynamic_thought_and_noops_when_obeyed() {
        use crate::engine::backend::ThinkEndResolution;
        use crate::engine::penalties::{ReasoningClose, ReasoningTracker};

        const OPEN_THOUGHT_ID: u32 = 200_008;
        const CONTENT_TEXT_ID: u32 = 200_007;
        const END_MESSAGE_ID: u32 = 200_005;

        let close = ThinkEndResolution::with_open_token(
            OPEN_THOUGHT_ID,
            std::sync::Arc::from([END_MESSAGE_ID]),
        );

        for effort in ["none", "0", "0.0"] {
            let none_cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                ..ChatConfig::default()
            };
            let setup = resolve(ThinkingPolicy::OpenTokenHonoring, &none_cfg);

            // 1. Model disobeys soft hint and emits OPEN_THOUGHT_ID -> immediate budget=0 cut.
            let mut tracker = ReasoningTracker::from_setup(&setup, &close);
            assert_eq!(
                tracker.speculative_wave_limit(&[OPEN_THOUGHT_ID, 100, 101]),
                1,
                "effort={effort:?} must truncate speculative thought tokens immediately after open"
            );
            assert!(tracker.observe_token(OPEN_THOUGHT_ID));
            assert!(tracker.ending());
            assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
            assert!(tracker.observe_token(END_MESSAGE_ID));
            assert!(!tracker.ending());
            assert_eq!(tracker.outcome().tokens, 0);
            assert_eq!(tracker.outcome().close, Some(ReasoningClose::Budget));
            assert_eq!(tracker.outcome().cut_at, Some(0));

            // Re-emitting OPEN_THOUGHT_ID later in the turn cuts immediately again.
            assert!(tracker.observe_token(OPEN_THOUGHT_ID));
            assert!(tracker.ending());
            assert_eq!(tracker.take_forced_token(), Some(END_MESSAGE_ID));
            assert!(tracker.observe_token(END_MESSAGE_ID));
            assert!(!tracker.ending());
            assert_eq!(tracker.outcome().tokens, 0);
            assert_eq!(tracker.outcome().close, Some(ReasoningClose::Budget));

            // 2. Model obeys soft hint and never emits OPEN_THOUGHT_ID -> zero intervention.
            let mut compliant = ReasoningTracker::from_setup(&setup, &close);
            assert_eq!(
                compliant.speculative_wave_limit(&[CONTENT_TEXT_ID, 100, 101, END_MESSAGE_ID]),
                4
            );
            for token in [CONTENT_TEXT_ID, 100, 101, END_MESSAGE_ID] {
                assert!(!compliant.observe_token(token));
                assert_eq!(compliant.take_forced_token(), None);
                assert_eq!(compliant.thinking_cut(), None);
            }
            let outcome = compliant.outcome();
            assert_eq!(outcome.tokens, 0);
            assert_eq!(outcome.close, None);
            assert_eq!(outcome.cut_at, None);
            assert_eq!(outcome.stray_closes, 0);
        }
    }

    #[test]
    fn resolve_public_thinking_enabled_matches_policy_and_keeps_open_token_tracker_armed() {
        let cfg_for = |effort: Option<&str>| ChatConfig {
            reasoning_effort: effort.map(str::to_string),
            ..ChatConfig::default()
        };

        // OpenTokenHonoring: disabled efforts report public thinking_enabled=false while
        // keeping ThinkingSetup armed (enabled=true, budget=Some(0), cycle_guard=false).
        for effort in ["none", "0", "0.0", "-0.0", "0.00", " 0.0 "] {
            let cfg = cfg_for(Some(effort));
            assert!(
                !resolve_public_thinking_enabled(ThinkingPolicy::OpenTokenHonoring, &cfg),
                "OpenTokenHonoring public thinking_enabled must be false for effort={effort:?}"
            );
            let setup = resolve(ThinkingPolicy::OpenTokenHonoring, &cfg);
            assert!(
                setup.enabled,
                "tracker must stay armed for effort={effort:?}"
            );
            assert_eq!(setup.budget, Some(0));
            assert!(!setup.cycle_guard);
        }
        for effort in [
            None,
            Some("minimal"),
            Some("low"),
            Some("0.25"),
            Some("max"),
        ] {
            let cfg = cfg_for(effort);
            assert!(
                resolve_public_thinking_enabled(ThinkingPolicy::OpenTokenHonoring, &cfg),
                "OpenTokenHonoring public thinking_enabled must be true for effort={effort:?}"
            );
        }

        // Non-OpenTokenHonoring policies keep exact resolve_enable_thinking(config).unwrap_or(true).
        for policy in [
            || ThinkingPolicy::None,
            || ThinkingPolicy::TemplateHonoring,
            || ThinkingPolicy::AlwaysOnBudgetFromEffort,
        ] {
            assert!(!resolve_public_thinking_enabled(
                policy(),
                &cfg_for(Some("none"))
            ));
            for effort in [None, Some("low"), Some("0"), Some("0.0")] {
                assert!(
                    resolve_public_thinking_enabled(policy(), &cfg_for(effort)),
                    "non-OpenTokenHonoring policy must preserve template provenance for effort={effort:?}"
                );
            }
        }
    }
}
