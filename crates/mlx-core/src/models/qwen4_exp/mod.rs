//! Qwen3.8-Flash-Next with SSD-streamed experts and hashed PLE rows.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod auxiliary;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod clef;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod clef;
pub mod config;
pub mod copy_history;
pub mod decoder;
pub mod gguf;
pub mod live;
pub mod load_plan;
pub mod math;
pub mod media;
pub mod memory;
pub mod mtp;
#[cfg(unix)]
pub mod packed_cache;
pub mod paged;
pub mod precision;
pub mod prefix_disk;
pub mod prefix_state;
pub mod route_plan;
pub mod row_fetch;
pub mod ssd_kv;
pub mod weights;

pub const MAX_PREFILL_CHUNK: usize = 1024;
/// Default sequences the continuous-batching scheduler runs at once on
/// `< 64 GiB` hosts, non-Metal backends, and bounded test fixtures.
pub const LANES: usize = 4;

/// Maximum concurrent sequences supported across Qwen4 Metal kernels,
/// `DraftSlot`, and `WaveCostModel` (unlocked on `>= 64 GiB` Metal hosts
/// when memory headroom supports it, or via `MLX_QWEN4_MAX_LANES`).
pub const MAX_LANES: usize = 8;

/// Host physical RAM threshold (`64 GiB`) from which Metal Qwen4 loads unlock
/// up to [`MAX_LANES`] (`8`) concurrent scheduler lanes when the memory plan
/// headroom comfortably supports them.
pub const HIGH_RAM_LANES_PHYSICAL_BYTES: u64 = 64 << 30;

/// Optional explicit override for Qwen4's concurrent lane ceiling via
/// `MLX_QWEN4_MAX_LANES` (positive integer, clamped to `1..=MAX_LANES`).
pub(crate) fn env_max_lanes() -> Option<usize> {
    std::env::var("MLX_QWEN4_MAX_LANES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map(|v| v.clamp(1, MAX_LANES))
}

/// Pure host-tier ceiling for Qwen4 concurrent lanes:
/// - Explicit `env_override` (`MLX_QWEN4_MAX_LANES`) clamps to `1..=MAX_LANES`
///   on Metal (`metal_only == true`), or `1..=LANES` (`4`) on non-Metal
///   backends (CUDA/CPU) where multi-lane `VerifyTree` and CUDA GDN cap at
///   [`LANES`].
/// - On Metal (`metal_only == true`) with `>= 64 GiB` physical RAM: [`MAX_LANES`] (`8`).
/// - Otherwise (`< 64 GiB` hosts, unreadable RAM, CUDA, CPU): [`LANES`] (`4`).
pub fn lane_ceiling_for(
    physical_bytes: Option<u64>,
    metal_only: bool,
    env_override: Option<usize>,
) -> usize {
    let backend_cap = if metal_only { MAX_LANES } else { LANES };
    if let Some(explicit) = env_override.filter(|&v| v > 0) {
        return explicit.clamp(1, backend_cap);
    }
    if metal_only && physical_bytes.is_some_and(|bytes| bytes >= HIGH_RAM_LANES_PHYSICAL_BYTES) {
        MAX_LANES
    } else {
        LANES
    }
}

/// Host lane ceiling for the current machine and backend before per-load
/// memory-budget clamping (`load_plan::plan_max_lanes`).
pub fn host_lane_ceiling() -> usize {
    let metal_only =
        crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available();
    lane_ceiling_for(
        crate::utils::host::physical_memory(),
        metal_only,
        env_max_lanes(),
    )
}

/// Preferred prefill chunk size for checkpoint `c`: honours
/// `MLX_QWEN4_PREFILL_CHUNK` (`256..=4096`, multiple of 32) and defaults to
/// `4096` on `>= 64 GiB` Metal/CUDA hosts for compact MoE checkpoints
/// (`num_hidden_layers <= 48 && hidden_size <= 2048 && num_experts <= 256`,
/// e.g. `Qwen4-35B-A3B`) when memory allows, while keeping
/// `MAX_PREFILL_CHUNK = 1024` on `< 64 GiB` hosts and for Flash-Next
/// (`48L/2560H/512E`).
pub fn prefill_chunk_for(c: &config::Config) -> usize {
    let has_env = std::env::var("MLX_QWEN4_PREFILL_CHUNK")
        .ok()
        .is_some_and(|v| !v.trim().is_empty());
    if !has_env && (c.served_context_tokens() as usize) < 2048 {
        return MAX_PREFILL_CHUNK;
    }
    memory::preferred_prefill_chunk(c, MAX_PREFILL_CHUNK)
}

pub use load_plan::{Qwen4ExpContextEstimate, estimate_qwen4_exp_context_window};

#[cfg(any(test, feature = "test-hooks"))]
pub use memory::{draft_state_bytes, flash_next_config, prefill_scratch, row_state_bytes};

/// MLX's own `MLX_ENABLE_TF32` (default on), governed by [`precision::Plan`].
/// The NAX kernels refuse TF32-off processes in C++; the Rust callers check
/// the same setting first so a refused window is never entered tentatively.
#[inline]
pub fn tf32_enabled() -> bool {
    precision::Plan::current().allow_tf32()
}

#[cfg(any(test, feature = "test-hooks"))]
std::thread_local! {
    static CUDA_QWEN4_FAST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Temporarily override [`cuda_qwen4_fast_enabled`] on the current test thread
/// for deterministic in-process A/B parity tests (`MLX_QWEN4_CUDA_FAST=1` vs `0`).
#[cfg(any(test, feature = "test-hooks"))]
pub fn with_cuda_qwen4_fast<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            CUDA_QWEN4_FAST_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = CUDA_QWEN4_FAST_OVERRIDE.with(|c| c.replace(Some(enabled)));
    let _guard = Guard(prev);
    f()
}

/// Pure-CPU route predicate backing [`cuda_qwen4_fast_enabled`]: honors the
/// test override [`with_cuda_qwen4_fast`], then [`precision::Plan::current`]
/// (which mirrors `MLX_QWEN4_CUDA_FAST` and caches in a `OnceLock` outside tests).
#[inline]
pub(crate) fn cuda_qwen4_fast_enabled_for(cuda_available: bool) -> bool {
    if !cuda_available {
        return false;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(val) = CUDA_QWEN4_FAST_OVERRIDE.with(|c| c.get()) {
        return val;
    }
    precision::Plan::current().allow_cuda_fast()
}

/// Whether Wave A fused CUDA kernels for `qwen4_exp` are enabled.
///
/// Default on whenever CUDA GPU execution is active; set `MLX_QWEN4_CUDA_FAST=0`
/// or `MLX_QWEN4_PLAN=exact` to fall back to the Phase 0 generic MLX path.
#[inline]
pub fn cuda_qwen4_fast_enabled() -> bool {
    cuda_qwen4_fast_enabled_for(crate::accelerator::cuda_ops_available())
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_PAGED_CUDA_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn with_paged_cuda_enabled<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_PAGED_CUDA_OVERRIDE.with(|c| c.replace(Some(enabled)));
    let res = f();
    TEST_PAGED_CUDA_OVERRIDE.with(|c| c.set(prev));
    res
}

/// Whether native paged BF16 KV pool + prefix disk are enabled on CUDA.
///
/// Default on whenever CUDA is available; set `MLX_QWEN4_PAGED=0` (or `false`,
/// `off`, `no`) to fall back to the legacy flat KV cache on CUDA.
#[inline]
pub(super) fn paged_cuda_enabled() -> bool {
    let parse = || match std::env::var("MLX_QWEN4_PAGED") {
        Ok(v) => {
            let trimmed = v.trim();
            !(trimmed.eq_ignore_ascii_case("0")
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("no"))
        }
        Err(_) => true,
    };
    #[cfg(any(test, feature = "test-hooks"))]
    {
        if let Some(v) = TEST_PAGED_CUDA_OVERRIDE.with(std::cell::Cell::get) {
            return v;
        }
        parse()
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(parse)
    }
}

/// Whether `c`'s pool and indexer page geometry is supported by the 32-token
/// `LayerKVPool` (`PagedAttentionConfig::validate` + `32 % ratio == 0`).
#[inline]
pub(super) fn paged_config_supported(c: &config::Config) -> bool {
    paged::supports_pool_config(c)
}

/// Whether a CUDA compute capability `(major, minor)` supports Ampere+ BF16
/// `cp.async` / Tensor Core instructions used by `qwen4_qsa_paged.cu.inc`
/// (SM 8.0+).
#[inline]
pub fn cuda_sm_supports_paged_qsa(sm: Option<(u8, u8)>) -> bool {
    sm.is_some_and(|(major, _)| major >= 8)
}

/// Whether a CUDA compute capability `(major, minor)` supports Blackwell
/// native NVFP4 KV cache + FP8 E4M3 QSA indexer cache (`sm_120`/`sm_121`,
/// SM 12.0+).
#[inline]
pub fn cuda_sm_supports_nvfp4_kv(sm: Option<(u8, u8)>) -> bool {
    sm.is_some_and(|(major, _)| major >= 12)
}

/// Optional `MLX_QWEN4_KV_FORMAT` environment override (`"nvfp4"`, `"bf16"`,
/// `"int8"`; empty or `"auto"` ignored).
pub(super) fn env_kv_format_override() -> Option<String> {
    let raw = std::env::var("MLX_QWEN4_KV_FORMAT").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Whether the host CUDA GPU meets the SM 8.0+ requirement for native CUDA
/// BF16 paged QSA kernels.
#[inline]
pub(super) fn cuda_paged_qsa_host_supported() -> bool {
    crate::accelerator::host_has_cuda()
        && cuda_sm_supports_paged_qsa(crate::accelerator::caps().cuda_sm)
}

/// Whether the active GPU backend is CUDA on SM 8.0+ (matching
/// `crate::accelerator::cuda_sym8_available()`).
#[inline]
pub fn cuda_paged_qsa_sm_supported() -> bool {
    crate::accelerator::cuda_ops_available()
        && cuda_sm_supports_paged_qsa(crate::accelerator::caps().cuda_sm)
}

/// Config-aware paged backend check: Metal preserves its existing behavior,
/// while CUDA requires SM 8.0+ and a compatible paged indexer layout (falling
/// back cleanly to flat KV on pre-Ampere GPUs or incompatible geometries such
/// as `indexer_compress_ratio = 3`).
#[inline]
pub fn paged_backend_enabled_for_config(c: &config::Config) -> bool {
    crate::accelerator::host_has_metal()
        || (cuda_paged_qsa_sm_supported() && paged_cuda_enabled() && paged_config_supported(c))
}

/// Host-level equivalent of [`paged_backend_enabled_for_config`].
#[inline]
pub(super) fn paged_host_enabled_for_config(c: &config::Config) -> bool {
    crate::accelerator::host_has_metal()
        || (cuda_paged_qsa_host_supported() && paged_cuda_enabled() && paged_config_supported(c))
}

use crate::array::MxArray;
use crate::engine::backend::{ChatBackend, DecodeStep, ResetScope, SaveStateArgs, TurnSetup};
use crate::engine::model_command::ModelCommand;
use crate::engine::paged_epilogue::FinalTokenPolicy;
use crate::engine::paged_stepper::{EvalPolicy, PagedStepModel};
use crate::engine::params::{ModelGenerationDefaults, ThinkingPolicy};
use crate::model_thread::ModelThread;
use crate::stream::{Stream, StreamContext};
use crate::tokenizer::ChatMessage;
use crate::tokenizer::Qwen3Tokenizer;
use crate::vision::qwen::prompt::IMAGE_TOKEN_ID;
use napi::bindgen_prelude::Uint32Array;
use napi::{Error, Result};
use napi_derive::napi;
use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic::AtomicBool};

/// Splash server/constraints.py `validate_tokenizer` (d8af1054): refuse a
/// tokenizer that does not encode the reasoning and tool-call tags as one
/// token each, or the turn end as one token. The finalize reads these tags in
/// decoded text, so each must also survive a skip-special decode.
pub fn check_tokenizer_tags(tokenizer: &Qwen3Tokenizer) -> Result<()> {
    for tag in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
        let ids = tokenizer.encode_sync(tag, Some(false))?;
        let kept = match ids.as_slice() {
            [id] => tokenizer.decode_sync(&[*id], true)? == tag,
            _ => false,
        };
        if !kept {
            return Err(Error::from_reason(format!(
                "Qwen4Exp tokenizer: {tag:?} must be one token that a skip-special decode keeps \
                 (it encodes to {ids:?}); without it the reasoning split and tool calls are lost"
            )));
        }
    }
    let ids = tokenizer.encode_sync("<|im_end|>", Some(false))?;
    if ids.len() != 1 {
        return Err(Error::from_reason(format!(
            "Qwen4Exp tokenizer: the stop text \"<|im_end|>\" must be one token (it encodes to {ids:?})"
        )));
    }
    Ok(())
}

/// Zero-copy representation of `Inner`'s cached token history frontier.
///
/// Most decode/verify/switch transitions match `decoder.history` (or a parked
/// `rows[&seq].history`) verbatim; storing only a prefix length avoids cloning
/// multi-kilobyte `Vec<u32>` buffers on every `activate_row`, `commit_mtp`,
/// `save_cache_state`, and `save_paged_history`.
pub enum SavedHistory {
    /// First `len` tokens of `self.decoder.history`.
    DecoderPrefix(usize),
    /// First `len` tokens of `self.rows[&seq].history` (after parking a row).
    ParkedSeq { seq: u32, len: usize },
    /// Standalone history detached from live decoder/parked state
    /// (`replace_cached_token_history`, `install_owner_state`, `execute_chat_barrier`).
    Override(Vec<u32>),
}

impl Default for SavedHistory {
    fn default() -> Self {
        Self::DecoderPrefix(0)
    }
}

fn read_chat_template_in_dir(dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| {
            v.get("chat_template")
                .and_then(|t| t.as_str())
                .map(str::to_owned)
        })
        .or_else(|| std::fs::read_to_string(dir.join("chat_template.jinja")).ok())
}

/// Load the tokenizer from `<assets>/tokenizer.json`, falling back to
/// `<assets>/tokenizer-compat/tokenizer.json` for non-GGUF checkpoints (such as
/// ModelOpt NVFP4 snapshots whose root carries a v5 tokenizer). For non-GGUF
/// checkpoints, structural Qwen4 reasoning/tool tags marked `"special": true`
/// in `added_tokens` are normalized to `"special": false` in memory so
/// skip-special decodes keep them; GGUF checkpoints are left unmodified so
/// `check_tokenizer_tags` still rejects checkpoints with CONTROL tag rows.
/// If the compat directory omits a chat template, fall back to
/// `<assets>/tokenizer_config.json` or `<assets>/chat_template.jinja`.
pub fn load_qwen4_tokenizer(assets: &Path, is_gguf: bool) -> Result<Qwen3Tokenizer> {
    const STRUCTURAL_TAGS: &[&str] = &[
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];
    let direct = assets.join("tokenizer.json");
    let (tokenizer_path, used_compat) = if !is_gguf && !direct.is_file() {
        let compat = assets.join("tokenizer-compat").join("tokenizer.json");
        if compat.is_file() {
            (compat, true)
        } else {
            (direct, false)
        }
    } else {
        (direct, false)
    };
    let bytes = std::fs::read(&tokenizer_path).map_err(|e| {
        Error::from_reason(format!(
            "Failed to load tokenizer from {}: {e}",
            tokenizer_path.display()
        ))
    })?;
    let mut patched_bytes: Option<Vec<u8>> = None;
    if !is_gguf
        && let Ok(mut json) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && let Some(added) = json.get_mut("added_tokens").and_then(|v| v.as_array_mut())
    {
        let mut changed = false;
        for tok in added.iter_mut() {
            let is_structural = tok
                .get("content")
                .and_then(|c| c.as_str())
                .is_some_and(|c| STRUCTURAL_TAGS.contains(&c));
            if is_structural
                && tok.get("special").and_then(|s| s.as_bool()) == Some(true)
                && let Some(obj) = tok.as_object_mut()
            {
                obj.insert("special".to_owned(), serde_json::Value::Bool(false));
                changed = true;
            }
        }
        if changed {
            patched_bytes = Some(serde_json::to_vec(&json).map_err(|e| {
                Error::from_reason(format!("Failed to serialize patched tokenizer: {e}"))
            })?);
        }
    }
    let mut template = tokenizer_path.parent().and_then(read_chat_template_in_dir);
    if template.is_none() && used_compat {
        template = read_chat_template_in_dir(assets);
    }
    let raw = mlx_tokenizer::Tokenizer::from_bytes(patched_bytes.as_deref().unwrap_or(&bytes))
        .map_err(|e| Error::from_reason(format!("Failed to load tokenizer: {e}")))?;
    Qwen3Tokenizer::from_tokenizer(raw, template)
}

pub struct Inner {
    pub decoder: decoder::Decoder,
    pub tokenizer: Arc<Qwen3Tokenizer>,
    pub defaults: ModelGenerationDefaults,
    pub saved_history: SavedHistory,
    pub rows: std::collections::HashMap<u32, decoder::DecoderState>,
    pub row_access_seq: u64,
    pub row_last_used: std::collections::HashMap<u32, u64>,
    /// Idle victims actually evicted during an exclusive barrier turn once it
    /// reached `prime_prefix_state`/decode/verify (used for deferred draft-lane
    /// cleanup and test observability; evicted owners stay in `owner_sequences`
    /// and `owner_states` as history-only entries).
    pub evicted_barrier_seqs: Vec<u32>,
    /// True while inside `execute_chat_barrier`, authorizing LRU eviction of
    /// idle parked rows on KV-pool and `state_room` pressure.
    pub in_chat_barrier: bool,
    /// Resolved `cache_salt` of the turn currently passing through
    /// `admit_paged_turn` -> `render_live_continuation`, so
    /// `session_media_matches_payloads` can force cold multimodal replay when
    /// a `SessionContinue` changes `cache_salt` instead of stripping images.
    pub pending_turn_salt: std::cell::Cell<Option<u64>>,
    pub active_seq: Option<u32>,
    pub mtp: mtp::State,
    pub has_mtp: bool,
    pub vision: media::Vision,
    pub media_prefill: Option<media::Prepared>,
    /// Per-sequence media identity for scheduled cached-image turns whose image
    /// spans lie strictly inside a covering cached prefix.
    pub media_specs: std::collections::HashMap<u32, media::MediaPrefixSpec>,
    pub exclusive_draft_armed: bool,
    pub _pool_guard: Option<crate::cache_limit::PoolCacheLimitGuard>,
    /// The memory plan the load settled on: the pool, the window and the
    /// dynamic budget the scheduled state shares with the pool.
    pub memory_plan: crate::engine::memory_plan::MemoryPlan,
    /// `--max-context`: the context every turn may hold.
    pub max_context: Option<u32>,
    /// Scheduled turns admitted and not yet finished; the first to open
    /// after the set emptied starts a live window, every open adds its
    /// turn to the one in progress.
    pub open_turns: std::collections::HashSet<u32>,
    /// Sequence IDs currently live in the hybrid scheduler (`Waiting`,
    /// `Running`, `WaitingForSsd`) synced via `set_active_scheduled_seqs`,
    /// protecting active lanes from idle row eviction on `state_room` pressure.
    pub active_scheduled_seqs: std::collections::HashSet<u32>,
    /// A whole turn of the exclusive lane is open (its cancel flag is
    /// installed); it is one window of its own.
    pub exclusive_turn: bool,
    pub wired: Option<Arc<crate::stream::WiredResidency>>,
    /// Stored states for warm prefix reuse and the running turns' points.
    pub prefix_states: prefix_state::States,
    /// Bounded RAM store of recurrent `prefix_state::Cell`s paired with sealed
    /// 1,024-token content-addressed slabs inside multi-sequence `SsdKvPool`.
    pub ssd_prefix_cells: paged::SsdPrefixCellStore,
    /// Sequences whose current turn opted out of prefix-cache reuse/publication
    /// (`reuse_cache = false`), suppressing `SsdKvPool` slab sealing, recurrent
    /// `Cell` publication, and promotion slab sealing until turn end/release.
    pub ssd_kv_no_publish_seqs:
        std::collections::HashSet<crate::transformer::paged_kv_cache_adapter::SeqId>,
    /// Active layer-sliced resumable prefill runs paused across ~100ms budgets.
    pub prefill_runs: std::collections::HashMap<u32, decoder::ResumablePrefill>,
    /// The stored states' disk tier; `None` when it is off.
    pub disk: Option<prefix_disk::Disk>,
    pub telemetry: Arc<prefix_disk::Telemetry>,
    /// The DFlash2 draft of the load's `draftModelPath`. Its cycle runs
    /// only in a scheduled turn that `draft_turn` admits at the turn's
    /// start.
    pub draft: Option<decoder::DraftSlot>,
    /// Planned SSD-backed KV swap pool extending physical RAM capacity up to
    /// 256K tokens on tight-RAM Metal loads without evicting routed experts.
    pub ssd_kv_plan: Option<load_plan::SsdKvPlan>,
    /// Live `(SeqId, cache_salt)` currently owning `decoder.ssd_kv` when active.
    pub ssd_kv_owner: Option<(crate::transformer::paged_kv_cache_adapter::SeqId, u64)>,
    /// True after dropping `decoder.paged` or `decoder.ssd_kv` during a pool
    /// switch until either `decoder.ssd_kv` or `decoder.paged` is installed
    /// again. Blocks silent fallback to flat KV and forces recovery on the
    /// next turn or `reset_caches`.
    pub paged_restore_pending: bool,
    /// Set by `prime_prefix_state_inner` when an SSD KV pre-commit check or
    /// activation fails BEFORE releasing live requests or dropping
    /// `LayerKVPool`. Consumed by `abort_paged_turn` so the error exit of
    /// `run_paged_turn` preserves the caller's intact warm `LayerKVPool`
    /// session instead of destroying it.
    pub preserve_warm_paged_on_abort: bool,
    /// Set by `prime_prefix_state_inner` when a pre-commit check (such as
    /// `context_length_exceeded`, early cancellation, or lazy ViT failure)
    /// fails BEFORE mutating the active owner's healthy warm `SsdKvPool` or
    /// `decoder.history`. Consumed by `abort_paged_turn` so the error exit
    /// preserves the owner's warm SSD KV frontier instead of tearing it down.
    pub preserve_warm_ssd_on_abort: Option<crate::transformer::paged_kv_cache_adapter::SeqId>,
    /// Caller-specified explicit `max_new_tokens` (> 0) for the active whole
    /// turn (`ChatBackend::run_paged_turn` / `run_media_owned`), captured
    /// before rest-of-window budget clamping fills `config.max_new_tokens`.
    /// Lets `prime_prefix_state_inner` mirror `turn_requires_exclusive_ssd_kv`
    /// 1:1 (migrating explicit-output-crossing turns at prime before prefill
    /// mutates a warm prefix) without forcing omitted-budget turns onto SSD KV.
    pub turn_explicit_max_new_tokens: Option<usize>,
    /// Resolved concurrent scheduler lane capacity for this load (`1..=MAX_LANES`).
    pub max_lanes: usize,
}

impl Drop for Inner {
    /// A dispose writes the waiting states and drains the copies within one
    /// bound before the tier closes.
    fn drop(&mut self) {
        let allow_gpu_sync = self.resolve_disk_draft_window_sync_ready(true);
        if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.decoder.paged.as_mut()) {
            disk.with_draft_windows(&mut self.prefix_states, allow_gpu_sync, |disk, store| {
                disk.dispose(store, adapter);
            });
        }
    }
}

/// The disk tier a load of `options` plans, under the persistence switch's
/// environment value `env`: its options and whether it is on. On unless
/// `--max-cache-disk 0`; persistent with the switch on and a GGUF identity
/// the stored objects are bound to, else temporary. The load, the tier's
/// open and the context estimate all decide through this one function.
pub fn disk_plan(
    label: &str,
    options: &Qwen4ExpLoadOptions,
    env: Option<&str>,
) -> Result<(crate::disk_tier::DiskTierOptions, bool)> {
    let tier = crate::disk_tier::DiskTierOptions::from_load(
        options.cache_disk.as_deref(),
        crate::disk_tier::resolve_persist(options.persist_paged_cache, env),
        options.cache_dir.clone(),
    )
    .map_err(|message| Error::from_reason(format!("{label} load: {message}")))?;
    let on = tier.cache_disk != crate::disk_tier::CacheDisk::Off;
    Ok((tier, on))
}

impl Inner {
    /// Whether this model runs with a KV pool (an active `LayerKVPool`, an
    /// active `SsdKvPool`, or a pending paged-pool restore after a failed pool
    /// transition so turns never silently fall back to flat KV).
    #[inline]
    pub fn has_kv_pool(&self) -> bool {
        self.decoder.has_kv_pool() || self.paged_restore_pending
    }
    /// Opens the stored states' tier of `options` and hands its store to the
    /// adapter for the states' KV blocks: persistent, a namespace directory
    /// of the checkpoint `identity` and the math the fingerprint binds, where
    /// the switch asks for it and it opens; else temporary. Fails open: the
    /// states stay in memory.
    pub fn open_prefix_disk(
        &mut self,
        options: &crate::disk_tier::DiskTierOptions,
        identity: Option<&str>,
        auxiliary: Option<&Path>,
    ) {
        let Some(adapter) = self.decoder.paged.as_ref() else {
            return;
        };
        let window = self.decoder.prefill_slice_size();
        let base_span = memory::encoded_state_bytes_for(&self.decoder.config, window, self.has_mtp);
        let draft_window_layout = self.draft.as_ref().and_then(|slot| {
            let width = slot.model.config.context_width();
            let slots = slot.model.config.sliding_window as u32;
            (width > 0
                && width.is_multiple_of(crate::models::qwen3_5::draft_context::DRAFT_CONTEXT_GROUP)
                && slots > 0)
                .then_some((width, slots))
        });
        let draft_window_span = draft_window_layout.map_or(0, |(width, slots)| {
            prefix_disk::draft_window_trailer_bytes(width, slots)
        });
        let state_span = base_span.saturating_add(draft_window_span);
        let scratch = self.decoder.host_prefill_scratch;
        let tier = crate::disk_tier::open_disk_tier(
            options,
            || {
                let fingerprint = prefix_disk::fingerprint_with_draft_window(
                    identity?,
                    auxiliary,
                    self.vision.identity(),
                    &self.decoder.config,
                    adapter.layer_kv_pool(),
                    window,
                    &self.prefix_states.open,
                    scratch,
                    self.has_mtp,
                    draft_window_layout,
                )?;
                Some(crate::disk_tier::PersistentIdentity {
                    namespace: fingerprint.to_hex().get(..32)?.to_string(),
                    state: fingerprint,
                    kv: fingerprint,
                })
            },
            state_span,
        );
        let Some(tier) = tier else {
            tracing::warn!("qwen4_exp: stored states stay in memory: the SSD cache did not open");
            return;
        };
        let shape = prefix_disk::LaneShape {
            span: state_span,
            layers: self.decoder.caches.len(),
            grid: window,
            has_mtp: self.has_mtp,
        };
        match prefix_disk::Disk::open(tier, Arc::clone(&self.telemetry), &shape) {
            Ok(mut disk) => {
                if let Some(adapter) = self.decoder.paged.as_mut() {
                    disk.attach(adapter);
                    disk.adopt_with_tokenizer(
                        &mut self.prefix_states.store,
                        &self.decoder.config,
                        Some(&self.tokenizer),
                    );
                    self.telemetry.sync(&self.prefix_states);
                    self.disk = Some(disk);
                }
            }
            Err(error) => {
                tracing::warn!("qwen4_exp: stored states stay in memory: {error}");
            }
        }
    }
    /// The context every turn may hold: `--max-context`, else the served
    /// window.
    fn context_cap(&self) -> u32 {
        self.max_context
            .unwrap_or_else(|| self.decoder.config.served_context_tokens())
    }
    /// Every newly opened turn polls/resumes direct fill and refreshes
    /// `direct_fill_pass` and the prefill window so an overlapping turn opened
    /// after direct fill finishes never inherits a sticky `direct_fill_pass`.
    fn open_turn(&mut self) {
        self.prefix_states.note_turn_open();
        if let Some(disk) = self.disk.as_ref() {
            disk.set_wake_at(None);
        }
        let _ = weights::maybe_release_pinned_ple_on_critical_pressure();
        if let Err(error) = self.decoder.weights.begin_turn() {
            tracing::warn!("qwen4 residency: direct fill not resumed: {error}");
        }
        self.decoder.refresh_prefill_window();
    }
    /// The last open turn closed: a store the host gate refused at load
    /// moves up to whole when the host has room now.
    fn close_turns(&mut self) {
        if !self.open_turns.is_empty() || self.exclusive_turn {
            return;
        }
        if let Err(error) = self.promote_store(&mut memory::admit_direct) {
            tracing::warn!("qwen4 residency: the partial store stays: {error}");
        }
        if crate::array::cuda_memory_pressure_is_tight_now() {
            self.release_idle_vmm_pool_extents();
            self.decoder.weights.trim_idle_safe_ple_buffers();
        }
        crate::array::trim_metal_cache_on_idle();
        crate::array::trim_cuda_cache_on_idle();
        if !cfg!(any(test, feature = "test-hooks"))
            && !crate::accelerator::host_has_metal()
            && cuda_qwen4_fast_enabled()
        {
            self.flush_disk_when_idle();
        }
        if let Some(disk) = self.disk.as_ref() {
            let due = self
                .prefix_states
                .note_turns_closed(std::time::Instant::now());
            disk.set_wake_at(Some(due));
        } else if self.decoder.ssd_kv.is_some() && self.ssd_kv_owner.is_none() {
            let _ = self
                .prefix_states
                .note_turns_closed(std::time::Instant::now());
        }
    }
    /// The bytes of this model the host holds that its ledgers count: the
    /// store's banks, slots and rows, the KV pool and the stored states.
    fn own_bytes(&self) -> u64 {
        let pool = self
            .decoder
            .paged
            .as_ref()
            .map(|adapter| adapter.pool_resident_bytes())
            .or_else(|| {
                self.decoder
                    .ssd_kv
                    .as_ref()
                    .map(ssd_kv::SsdKvPool::allocated_bytes)
            })
            .unwrap_or(0);
        let ledgered = self
            .decoder
            .weights
            .ledgered_bytes()
            .saturating_add(pool)
            .saturating_add(self.prefix_states.bytes())
            .saturating_add(self.ssd_prefix_cells.bytes())
            .saturating_add(self.prefix_states.live_draft_windows_bytes())
            .saturating_add(self.draft_bytes_held());
        // Cap against the process's actual physical footprint on macOS so
        // unfaulted demand-paged PurgeableBank slots never phantom-subtract
        // bytes XNU never added to `host.non_reclaimable()`.
        #[cfg(target_os = "macos")]
        {
            let (phys_footprint, _, _) = crate::utils::host::rusage();
            if phys_footprint > 0 {
                return ledgered.min(phys_footprint);
            }
        }
        ledgered
    }
    /// [`decoder::Decoder::promote_whole_with`] through the load's host gate.
    /// A load with the MTP head keeps its store: the whole branch also sizes
    /// the draft banks, which no promotion re-plans.
    pub fn promote_store(&mut self, admit: &mut impl FnMut(u64) -> Result<()>) -> Result<bool> {
        if self.has_mtp {
            return Ok(false);
        }
        let own = self.own_bytes();
        self.decoder
            .promote_whole_with(own, &mut memory::direct_gate_beside, admit)
    }
}
pub struct Step<'a>(&'a mut Inner);
impl DecodeStep for Step<'_> {
    fn forward(&mut self, ids: &MxArray) -> Result<(MxArray, bool)> {
        let token = ids.item_at_int32(0)? as u32;
        self.forward_with_token(ids, token)
    }
    fn forward_with_token(&mut self, _ids: &MxArray, token: u32) -> Result<(MxArray, bool)> {
        self.0.ensure_barrier_kv_headroom_for_active(1)?;
        let lazy = cuda_qwen4_fast_enabled();
        let prev = std::mem::replace(&mut self.0.decoder.cuda_ar_lazy_logits, lazy);
        let res = self.0.decoder.step(token);
        self.0.decoder.cuda_ar_lazy_logits = prev;
        Ok((res?, true))
    }
    fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
        if cuda_qwen4_fast_enabled() {
            self.0
                .decoder
                .flush_cuda_ar_step(next_token, logits, budget_forced);
        } else if budget_forced {
            MxArray::async_eval_arrays(&[next_token, logits]);
        } else {
            MxArray::async_eval_arrays(&[next_token]);
        }
    }
    fn end_decode(&mut self) -> Result<()> {
        if cuda_qwen4_fast_enabled() {
            self.0.decoder.sync_cuda_pending_states()?;
        }
        Ok(())
    }
    fn maintain_cache(&mut self, step: i32) {
        let _ = weights::maybe_release_pinned_ple_on_critical_pressure();
        if (step + 1) % 256 == 0 {
            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Decode);
        }
    }
}
/// Paged lane: [`crate::engine::paged_stepper::PagedStepper`] wraps the
/// same `Step` state (`PagedBackend::PagedDecode` aliases
/// `PagedStepper<Step>`); the FLAT lane keeps the `DecodeStep` impl
/// above. `decoder.step` returns the raw `[1, 1, vocab]` logits the
/// stepper squeezes itself.
impl PagedStepModel for Step<'_> {
    /// `AsyncTokenAndForcedLogits` — the `DecodeStep::eval_step` default
    /// the bare paged impl inherited.
    const EVAL: EvalPolicy = EvalPolicy::AsyncTokenAndForcedLogits;
    /// `AlwaysDrop` — DO NOT re-forward the final token: `decoder.step`
    /// advances the GDN/conv/indexer/PLE recurrent state and
    /// `decoder.history`, so a replayed step would desync the frontier
    /// `save_paged_history` publishes (the exact forwarded-token set,
    /// never an unconsumed sample).
    const FINAL_TOKEN_POLICY: FinalTokenPolicy = FinalTokenPolicy::AlwaysDrop;

    fn paged_step(&mut self, token_id: u32) -> Result<MxArray> {
        self.0.ensure_barrier_kv_headroom_for_active(1)?;
        let lazy = cuda_qwen4_fast_enabled();
        let prev = std::mem::replace(&mut self.0.decoder.cuda_ar_lazy_logits, lazy);
        let res = self.0.decoder.step(token_id);
        self.0.decoder.cuda_ar_lazy_logits = prev;
        let logits = res?;
        if let Some(seq) = self.0.active_seq {
            self.0.maybe_capture_bf16_decode_checkpoint(seq);
        }
        Ok(logits)
    }

    fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
        if cuda_qwen4_fast_enabled() {
            self.0
                .decoder
                .flush_cuda_ar_step(next_token, logits, budget_forced);
        } else {
            Self::EVAL.eval_step(next_token, logits, budget_forced);
        }
    }

    fn end_decode(&mut self) -> Result<()> {
        if cuda_qwen4_fast_enabled() {
            self.0.decoder.sync_cuda_pending_states()?;
        }
        Ok(())
    }

    fn supports_greedy_step(&self) -> bool {
        self.0.decoder.supports_lm_head_greedy()
    }

    fn paged_step_greedy(&mut self, token_id: u32) -> Result<MxArray> {
        self.0.ensure_barrier_kv_headroom_for_active(1)?;
        self.0.decoder.step_greedy(token_id)
    }

    fn maintain_cache(&mut self, step: i32) {
        let _ = weights::maybe_release_pinned_ple_on_critical_pressure();
        // Every-256-step cache maintenance: soft-trim LRU buffers with 2x
        // hysteresis on both Metal and CUDA (preserving warm working set).
        if (step + 1) % 256 == 0 {
            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Decode);
        }
        if !cfg!(any(test, feature = "test-hooks"))
            && !crate::accelerator::host_has_metal()
            && cuda_qwen4_fast_enabled()
        {
            self.0.poll_disk_landings();
        } else {
            self.0.top_up_disk();
        }
    }
}
impl ChatBackend for Inner {
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        Ok(Arc::clone(&self.tokenizer))
    }
    fn render_prompt_with_breakpoints(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        tok.apply_chat_template_with_breakpoints(messages, true, config, preserve_thinking)
    }
    fn render_prompt_counted(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        // Qwen4's prompt parts are telemetry only. Counting them re-renders the
        // template several times (shadow renders for tokens, tool calls and
        // images), so opt in through the existing `/perf-metrics on` switch
        // while always extracting explicit structural prefix breakpoints.
        if config.perf_metrics.unwrap_or(false) {
            tok.apply_chat_template_with_breakpoints_counted(messages, config, preserve_thinking)
        } else {
            let (tokens, breakpoints) = tok.apply_chat_template_with_breakpoints(
                messages,
                true,
                config,
                preserve_thinking,
            )?;
            Ok((tokens, breakpoints, None))
        }
    }
    fn prompt_prerenderer(&self) -> Option<crate::engine::prerender::PromptPrerenderer> {
        let tok = self.tokenizer().ok()?;
        Some(crate::engine::prerender::PromptPrerenderer::new(
            tok,
            crate::engine::prerender::PromptDialect::JinjaCountedOnPerfMetrics,
            self.uses_jinja_continuation(),
            Self::REASONING_CLOSE_TAG,
        ))
    }
    fn set_pending_prefix_breakpoints(&mut self, prompt_tokens: u32, breakpoints: &[u32]) {
        let seq = self.active_seq.unwrap_or(0);
        self.set_seq_prefix_breakpoints_inner(seq, prompt_tokens, breakpoints);
    }
    fn execution_plan(&self) -> crate::engine::plan::ExecutionPlan {
        use crate::engine::plan::*;
        let has_kv = self.has_kv_pool();
        let speculative = if self.draft.is_some() {
            let media_caps = if has_kv {
                MediaCapabilities::IMAGES
            } else {
                MediaCapabilities::NONE
            };
            Some(SpeculativePlan {
                kind: SpeculativeKind::DraftModel,
                supported_input_media: media_caps,
                supported_context_media: media_caps,
                supports_paged_attention: has_kv,
                supports_streaming: true,
            })
        } else if self.has_mtp && has_kv {
            Some(SpeculativePlan {
                kind: SpeculativeKind::NativeMtp,
                supported_input_media: MediaCapabilities::NONE,
                supported_context_media: MediaCapabilities::NONE,
                supports_paged_attention: true,
                supports_streaming: true,
            })
        } else {
            None
        };
        ExecutionPlan {
            media: MediaPlan::with_backend_validation(
                if self.vision.available() {
                    MediaCapabilities::IMAGES
                } else {
                    MediaCapabilities::NONE
                },
                MediaCapabilities::IMAGES,
            ),
            paged_attention: has_kv.then_some(PagedAttentionPlan {
                supports_delta: true,
            }),
            speculative,
        }
    }
    fn run_speculative_turn(
        &mut self,
        args: &mut crate::engine::backend::WholeTurnArgs<'_>,
    ) -> Result<crate::engine::backend::TurnOutput> {
        if !self.has_kv_pool()
            && matches!(
                args.plan.decoder,
                crate::engine::plan::DecoderPlan::Speculative(
                    crate::engine::plan::SpeculativeKind::DraftModel
                )
            )
        {
            return self.flat_dflash2_turn(args);
        }
        Err(Error::from_reason(
            "qwen4_exp flat speculative turn requires an attached DFlash2 draft model",
        ))
    }
    fn run_paged_turn(
        &mut self,
        args: &mut crate::engine::backend::WholeTurnArgs<'_>,
    ) -> Result<crate::engine::backend::TurnOutput> {
        let was_paged_restore_pending = self.paged_restore_pending;
        self.ensure_kv_pool_restored()?;
        let explicit_max_new = args
            .config
            .explicit_max_new_tokens()
            .filter(|&m| m > 0)
            .map(|m| m as usize);
        let reuse_cache = if args.plan.is_delta {
            true
        } else {
            args.params.reuse_cache
        };
        let seq = self.active_seq.unwrap_or(0);
        let warm_ssd_prefix = self
            .decoder
            .ssd_kv
            .as_ref()
            .is_some_and(|s| s.check_writer_health().is_ok() && s.has_normal_kv_planes())
            && reuse_cache
            && self.ssd_kv_owner == Some((seq, args.params.cache_salt))
            && self.decoder.media_digests.is_empty()
            && !self.decoder.history.is_empty()
            && args.tokens.len() > self.decoder.history.len()
            && args.tokens.starts_with(&self.decoder.history);
        let will_use_ssd_kv = self.turn_uses_ssd_kv(
            args.tokens.len(),
            explicit_max_new.unwrap_or(0),
            warm_ssd_prefix,
        );
        let force_serial =
            crate::engine::hybrid_scheduler::HybridSchedulerState::<Self>::force_serial();
        let allow_ssd_kv_ar_fallback = will_use_ssd_kv
            || (!force_serial && (self.decoder.ssd_kv.is_some() || was_paged_restore_pending));
        // Native MTP runs only on the scheduled lane; an ownerless MTP request
        // that lands here would otherwise decode AR under `enableMtp: true`,
        // unless it was legitimately routed to the exclusive SSD-KV lane.
        if matches!(
            args.plan.decoder,
            crate::engine::plan::DecoderPlan::Speculative(
                crate::engine::plan::SpeculativeKind::NativeMtp
            )
        ) && args.params.cache_owner_id.is_empty()
            && !allow_ssd_kv_ar_fallback
        {
            return Err(Error::from_reason(if force_serial {
                "qwen4_exp runs enableMtp only on its shared scheduler, which MLX_SERVE_FORCE_SERIAL turns off; set enableMtp: false or unset MLX_SERVE_FORCE_SERIAL"
            } else {
                "qwen4_exp runs enableMtp only on its shared scheduler, and this ownerless request was routed to the exclusive lane; set enableMtp: false"
            }));
        }
        let clamped_budget = if self.ssd_kv_plan.is_some() {
            let effective_window = self.effective_context_limit().min(u32::MAX as usize) as u32;
            let max_output = crate::engine::scheduler::context_output_budget(
                args.tokens.len(),
                effective_window,
            )?;
            let mut clamped_params = args.params.clone();
            clamped_params.max_new_tokens = clamped_params
                .max_new_tokens
                .min(i32::try_from(max_output).unwrap_or(i32::MAX));
            let mut clamped_config = args.config.clone();
            clamped_config.max_new_tokens = Some(clamped_params.max_new_tokens);
            Some((clamped_params, clamped_config))
        } else {
            None
        };
        let arm_draft = matches!(
            args.plan.decoder,
            crate::engine::plan::DecoderPlan::Speculative(
                crate::engine::plan::SpeculativeKind::DraftModel
            )
        ) && self.decoder.weights.refresh_direct_fill_ready()
            && self.exclusive_draft_eligible();
        if arm_draft {
            self.arm_exclusive_draft_turn()?;
        }
        self.turn_explicit_max_new_tokens = explicit_max_new;
        let result = if let Some((ref clamped_params, ref clamped_config)) = clamped_budget {
            let mut plan = args.plan;
            if allow_ssd_kv_ar_fallback
                && matches!(
                    plan.decoder,
                    crate::engine::plan::DecoderPlan::Speculative(
                        crate::engine::plan::SpeculativeKind::NativeMtp
                    )
                )
            {
                plan.decoder = crate::engine::plan::DecoderPlan::Autoregressive;
            }
            let mut clamped_args = crate::engine::backend::WholeTurnArgs {
                tokens: args.tokens,
                tokenizer: args.tokenizer,
                eos_id: args.eos_id,
                config: clamped_config,
                params: clamped_params,
                thinking: args.thinking,
                plan,
                sink: args.sink,
                cancelled: args.cancelled,
                media: args.media,
            };
            crate::engine::paged_turn::run_paged_turn(self, &mut clamped_args)
        } else {
            crate::engine::paged_turn::run_paged_turn(self, args)
        };
        self.turn_explicit_max_new_tokens = None;
        self.disarm_exclusive_draft_turn();
        result
    }
    fn validate_image_messages_budget(&self, messages: &[ChatMessage]) -> Result<()> {
        media::IMAGE_LIMITS.validate_message_byte_budget(messages)
    }
    fn run_multimodal_turn(
        &mut self,
        args: &mut crate::engine::backend::WholeTurnArgs<'_>,
    ) -> Result<crate::engine::backend::TurnOutput> {
        self.ensure_kv_pool_restored()?;
        let images = args.media.images.to_vec();
        self.run_media_owned(args, images)
    }
    fn run_multimodal_turn_owned(
        &mut self,
        mut args: crate::engine::backend::WholeTurnArgs<'_>,
        images: Vec<Vec<u8>>,
    ) -> Result<crate::engine::backend::TurnOutput> {
        self.ensure_kv_pool_restored()?;
        self.run_media_owned(&mut args, images)
    }
    fn session_media(&self) -> crate::engine::plan::MediaCapabilities {
        if self.decoder.media_digests.is_empty() {
            crate::engine::plan::MediaCapabilities::NONE
        } else {
            crate::engine::plan::MediaCapabilities::IMAGES
        }
    }
    fn session_media_matches_payloads(&self, images: &[Vec<u8>], audio: &[Vec<u8>]) -> bool {
        let digests = crate::engine::cache::compute_image_cache_keys(images).1;
        let Some(words) = media::digest_words(&digests) else {
            return false;
        };
        if !audio.is_empty() || self.decoder.media_digests != words {
            return false;
        }
        match self.pending_turn_salt.get() {
            Some(salt) if self.decoder.ssd_kv.is_some() => {
                self.ssd_kv_owner == Some((self.active_seq.unwrap_or(0), salt))
            }
            Some(_) if self.paged_restore_pending => false,
            Some(salt) => match self.decoder.paged.as_ref() {
                Some(adapter) => {
                    let seq = self.active_seq.unwrap_or(0);
                    adapter.is_live_for_continue_for(seq)
                        && adapter.request_cache_salt_for(seq) == Some(salt)
                }
                None => true,
            },
            None => true,
        }
    }
    fn template_history_comparison_tokens<'a>(
        &self,
        tokens: &'a [u32],
    ) -> std::borrow::Cow<'a, [u32]> {
        let positions: Vec<(u32, u64)> = if self.decoder.media_digests.is_empty() {
            Vec::new()
        } else {
            let media_len = self
                .decoder
                .media_prompt_len
                .max(self.decoder.positions.len());
            self.decoder
                .history
                .iter()
                .take(media_len)
                .enumerate()
                .filter(|(_, t)| **t == IMAGE_TOKEN_ID as u32)
                .map(|(i, _)| (i as u32, 0))
                .collect()
        };
        crate::engine::cache::collapse_cached_media_placeholder_runs(
            tokens,
            IMAGE_TOKEN_ID as u32,
            &positions,
        )
    }
    fn family_name(&self) -> &'static str {
        "qwen4_exp"
    }
    fn policy(&self) -> ThinkingPolicy {
        ThinkingPolicy::TemplateHonoring
    }
    fn generation_defaults(&self) -> Option<&ModelGenerationDefaults> {
        Some(&self.defaults)
    }
    fn resolve_params(
        &self,
        config: &crate::engine::types::ChatConfig,
    ) -> crate::engine::params::ChatParams {
        let mut config = config.clone();
        crate::engine::params::apply_generation_defaults(&mut config, &self.defaults);
        let mut params = crate::engine::params::extract_chat_params(&config);
        let drafted = self.draft.is_some();
        let inline_mtp = !drafted && self.decoder.weights.inline_mtp_block.is_some();
        let max_depth = if drafted {
            decoder::DRAFT_VERIFY_ROWS - 1
        } else {
            3
        };
        let unset_depth = if drafted {
            max_depth
        } else if inline_mtp {
            // Updated Dec-7 official Qwen4 inline `blk.40` MTP weights sustain
            // ~3.0-3.3 tok/step at depth = 3 (+18.5% at 8K, +10.6% at 128K vs
            // depth = 1 once `blk.40` runs in direct residency with flat draft KV).
            3
        } else {
            2
        };
        // Clamp from the RAW `config.mtp_depth` (not `params.mtp_depth`, which
        // `extract_chat_params` caps at 5 for native MTP verify-FFI), matching
        // `gemma4`, `inkling2`, and `hy_v4_flash` so DFlash2 `mtpDepth = 7`
        // reaches `max_depth = 7` and passes solo verify-tree gating.
        params.mtp_depth = config
            .mtp_depth
            .map_or(unset_depth, |d| (d.max(1) as usize).min(max_depth));
        // Native MTP stays fixed-depth on stochastic turns; DFlash2's adaptive
        // verify length uses only prior-cycle `DraftRecord::kept` on sampled
        // turns (strictly F_{t-1}-measurable -> zero distribution bias).
        let greedy = crate::sampling::is_greedy_temperature(
            params
                .sampling_config
                .and_then(|c| c.temperature)
                .unwrap_or(1.0),
        );
        params.mtp_adaptive_depth = if drafted {
            config
                .mtp_adaptive_depth
                .unwrap_or(config.mtp_depth.is_none())
        } else {
            greedy && params.mtp_adaptive_depth
        };
        self.pending_turn_salt.set(Some(params.cache_salt));
        params
    }
    fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32> {
        Ok(tok.im_end_id().unwrap_or(self.decoder.config.eos_token_id))
    }
    fn extra_eos_ids(&self) -> Vec<u32> {
        let mut v = self.defaults.eos_token_ids.clone();
        v.push(self.decoder.config.eos_token_id);
        v
    }
    fn context_window(&self) -> Option<u32> {
        (!self.has_kv_pool()).then(|| self.decoder.context_window.min(u32::MAX as usize) as u32)
    }
    fn cached_token_history(&self) -> &[u32] {
        self.saved_history_slice()
    }
    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        self.preserve_warm_paged_on_abort = false;
        self.preserve_warm_ssd_on_abort = None;
        self.turn_explicit_max_new_tokens = None;
        self.prefix_states.clear_idle();
        if let Some(disk) = self.disk.as_ref() {
            disk.set_wake_at(None);
        }
        self.decoder.clear_scheduled_chunk_ple();
        let _ = self
            .confirm_pending_tree_commit_for_peer(self.active_seq, "qwen4::decoder::reset_caches");
        if let Some(adapter) = &mut self.decoder.paged {
            paged::drain_paged_writes_before_release(adapter);
        } else {
            if let Some(ssd_kv) = &mut self.decoder.ssd_kv {
                ssd_kv.discard_pending_gpu_writes();
            }
            paged::synchronize_gpu_streams();
        }
        if matches!(scope, ResetScope::Command) {
            if let Some(adapter) = &mut self.decoder.paged {
                for seq in adapter.live_seq_ids() {
                    adapter
                        .release_request_for(seq)
                        .map_err(Error::from_reason)?;
                }
            }
            self.rows.clear();
            self.row_last_used.clear();
            self.evicted_barrier_seqs.clear();
            self.active_scheduled_seqs.clear();
            self.pending_turn_salt.set(None);
            self.active_seq = None;
            self.exclusive_draft_armed = false;
            self.vision.clear_cache();
            self.media_specs.clear();
            self.mtp = mtp::State::default();
            self.prefill_runs.clear();
            self.reset_all_draft_lanes();
            self.prefix_states.reset(self.disk.is_some());
            self.ssd_prefix_cells.clear();
            self.ssd_kv_no_publish_seqs.clear();
            if let Some(disk) = &mut self.disk {
                disk.reset();
            }
            self.telemetry.sync(&self.prefix_states);
            self.decoder.clear_all_tree_commit_failed();
            self.decoder.reset();
            self.clear_saved_history();
            if self.decoder.ssd_kv.is_some() {
                self.deactivate_ssd_kv_and_restore_paged()?;
            } else if self.paged_restore_pending {
                self.ensure_kv_pool_restored()?;
            } else if let Some(adapter) = &mut self.decoder.paged {
                adapter
                    .release_request_and_purge_prefix_cache()
                    .map_err(Error::from_reason)?;
                self.release_idle_vmm_pool_extents();
            }
            self.decoder.weights.trim_idle_safe_ple_buffers();
            crate::array::trim_cuda_cache_on_reset();
            return Ok(());
        }
        if let Some(seq) = self.active_seq {
            self.ssd_kv_no_publish_seqs.remove(&seq);
        }
        self.decoder.reset();
        self.clear_saved_history();
        Ok(())
    }
    fn verify_cache_prefix(&self, tokens: &[u32], reuse: bool) -> usize {
        let h = self.saved_history_slice();
        if reuse
            && !h.is_empty()
            && self.decoder.history == h
            && tokens.len() > h.len()
            && tokens.starts_with(h)
        {
            h.len()
        } else {
            0
        }
    }
    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        if args.reuse_cache {
            self.sync_saved_history_from_decoder();
        } else {
            self.reset_decoder_preserving_peer_commit_quarantine(
                self.active_seq,
                "qwen4::decoder::save_cache_state",
            );
            self.clear_saved_history();
        }
    }
    fn eval_caches(&self) -> Result<()> {
        Ok(())
    }
    /// The model's `WiredResidency` holds the lease for its life.
    fn wired_limit_bytes(&self) -> Option<usize> {
        None
    }
    /// The exclusive lane installs its flag once per whole turn and clears
    /// it after; the scheduler installs one per admission and prefill slice
    /// of turns it has already opened (`scheduled_turn_opened`), so those
    /// never start a window here.
    fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        if flag.is_none() {
            self.exclusive_turn = false;
            self.close_turns();
        } else if self.open_turns.is_empty() && !self.exclusive_turn {
            self.exclusive_turn = true;
            self.open_turn();
        }
        self.decoder.cancelled = flag;
    }
    fn prefill(&mut self, tokens: &[u32], stream: Stream) -> Result<MxArray> {
        let window = self.decoder.context_window;
        if tokens.len().saturating_add(self.decoder.history.len()) > window {
            return Err(Error::from_reason(format!(
                "qwen4_exp prompt exceeds the {window}-token window of the memory plan"
            )));
        }
        if let Some(seq) = self.active_seq {
            self.evict_excess_idle_rows(seq)?;
        }
        let _context = StreamContext::new(stream);
        self.decoder.prefill_prompt(tokens)?.squeeze(Some(&[1]))
    }
    type Decode<'a>
        = Step<'a>
    where
        Self: 'a;
    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Step<'_>> {
        Ok(Step(self))
    }
}

#[napi(object)]
#[derive(Default)]
pub struct Qwen4ExpLoadOptions {
    /// Original matching HF checkpoint containing MTP/vision omitted by GGUF.
    pub auxiliary_model_path: Option<String>,
    /// A DFlash2 draft checkpoint directory (`DFlash2DraftModel`) for this
    /// target. The load fails when the draft does not serve the model. A
    /// turn that asks for speculation (`enableMtp`) runs the draft's cycle
    /// when it starts alone on a whole store whose banks are filled.
    pub draft_model_path: Option<String>,
    /// Host-discovered candidate DFlash2 draft directory; soft-skipped with a
    /// warning if invalid, incompatible, or unable to preserve whole-store
    /// direct expert residency. Ignored when `draftModelPath` is set or
    /// `autoLoadDraft` is `false`.
    pub auto_draft_model_path: Option<String>,
    /// Opt out of automatic DFlash2 draft discovery when `false` (default
    /// `true` when unset). Ignored when `draftModelPath` is explicitly set.
    pub auto_load_draft: Option<bool>,
    /// The Metal memory budget (`--max-memory`) the memory plan sizes the
    /// stores, the pool and the windows within.
    pub max_memory_bytes: Option<i64>,
    /// Context token limit (`--max-context`), 1 to 1,010,000: the KV
    /// allowance the stores leave room for and the most any turn holds; the
    /// load fails when its plan holds fewer. Past the native window the
    /// target's RoPE takes YaRN.
    pub max_context_tokens: Option<i64>,
    /// Element format of the attention K/V pages: `'int8'` (per-token
    /// symmetric int8 rows with one fp32 scale each) or `'bf16'`. Unset:
    /// int8 where the int8 page kernels serve the head dimension (128 or
    /// 256), bf16 elsewhere; an explicit `'int8'` they cannot serve fails
    /// the load.
    #[napi(ts_type = "'int8' | 'bf16' | undefined")]
    pub kv_format: Option<String>,
    /// SSD cache for the stored states (`--max-cache-disk`): `'auto'` (the
    /// default: up to 32 GiB, a quarter of the volume's room), a byte count,
    /// or `'0'`, which turns the SSD cache off.
    pub cache_disk: Option<String>,
    /// The paged KV disk cache switch every family shares (`--no-persist-cache`):
    /// keep the stored states on SSD across restarts in a directory of the
    /// model's own under `cacheDir`; off, the cache is temporary: a directory
    /// under the temp root that takes copies only while memory drops states,
    /// removed at the stop. Unset ⇒ `MLX_PERSIST_PAGED_CACHE`, else off.
    pub persist_paged_cache: Option<bool>,
    /// The persistent cache's root (`--cache-dir`), default
    /// `~/.cache/mlx-node/prefix-cache`; needs `persistPagedCache`.
    pub cache_dir: Option<String>,
    /// Optional path to a trained Qwen4-35B-A3B `qwen4-index.safetensors`
    /// lookahead overlay (`scope="qsa"`, `shared="residual"`, `lead="3"`).
    /// Falls back to `MLX_QWEN4_INDEX_OVERLAY` when unset.
    pub index_overlay_path: Option<String>,
}

/// Resolve the optional Qwen4 index overlay path from explicit load options
/// (`options.index_overlay_path`) or the `MLX_QWEN4_INDEX_OVERLAY` env var.
pub fn resolve_index_overlay_path(options: &Qwen4ExpLoadOptions) -> Option<String> {
    resolve_index_overlay_path_with_env(
        options,
        std::env::var("MLX_QWEN4_INDEX_OVERLAY").ok().as_deref(),
    )
}

/// Pure helper backing [`resolve_index_overlay_path`] (testable without
/// mutating process environment variables).
pub fn resolve_index_overlay_path_with_env(
    options: &Qwen4ExpLoadOptions,
    env: Option<&str>,
) -> Option<String> {
    options
        .index_overlay_path
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| env.filter(|s| !s.trim().is_empty()).map(str::to_owned))
}

/// Resolve and attach an optional Qwen4 index overlay onto `weights` before
/// `load_plan` and weight loading. Returns `Ok(true)` if an overlay was attached.
pub fn attach_index_overlay_from_options(
    weights: &mut weights::Store,
    config: &config::Config,
    options: &Qwen4ExpLoadOptions,
) -> Result<bool> {
    if let Some(overlay) = resolve_index_overlay_path(options) {
        weights.attach_qwen4_index_overlay(Path::new(&overlay), config)?;
        return Ok(true);
    }
    Ok(false)
}

/// Load-time residency decision (the budget is admitted before payload
/// reads) plus the live pinned-bank total.
#[napi(object)]
#[derive(Default)]
pub struct Qwen4ExpResidencyInfo {
    pub weight_budget_bytes: f64,
    pub hot_weight_bytes: f64,
    pub prefill_chunk_tokens: u32,
    /// Free plus reclaimable file-backed memory observed at bootstrap.
    pub available_memory_bytes: Option<f64>,
    pub physical_memory_bytes: Option<f64>,
    /// Assembled matrices actually pinned right now: partial projection banks
    /// and the MTP expert banks built at load.
    pub resident_bank_bytes: f64,
    /// Shared partial-slot capacity, or the expert count at full direct
    /// identity residency.
    pub partial_expert_slots: u32,
    /// Every routed expert has an anonymous bank filled directly from GGUF,
    /// with slot id equal to expert id.
    pub direct: bool,
    /// Anonymous bytes allocated to direct expert banks.
    pub direct_bytes: f64,
    /// Routed layers in the direct schedule and layers whose fill completed.
    pub direct_layers: u32,
    pub direct_filled_layers: u32,
    /// A direct layered fill is still running.
    pub direct_fill_in_progress: bool,
    /// Bytes of direct banks the host could hold beside what stays anonymous
    /// when residency was chosen: physical RAM minus a margin, the live
    /// non-reclaimable memory below and the anonymous need.
    pub bank_budget_bytes: f64,
    /// Wired, compressed and other processes' anonymous memory when the
    /// residency was chosen.
    pub live_non_reclaimable_bytes: f64,
    /// The host read behind `liveNonReclaimableBytes`: wired + compressor +
    /// anonymous - purgeable. All 0 without a host read.
    pub host_wired_bytes: f64,
    pub host_compressor_bytes: f64,
    pub host_anonymous_bytes: f64,
    pub host_purgeable_bytes: f64,
    /// What the plan holds beside the experts (fixed weights, draft banks,
    /// row cache, KV allowance, state staging) when residency was chosen.
    pub anonymous_need_bytes: f64,
    /// This process's MLX active plus cache bytes when residency was chosen.
    pub self_mlx_bytes: f64,
    /// Times since load a store the host gate refused at load moved up to
    /// whole banks after a turn, the host having room by then.
    pub residency_promotions: f64,
    /// Times since load the gate admitted such a move but the host could not
    /// take its growth (the whole banks less the partial banks, plus a
    /// layer's staging), so the store stayed partial with every slot kept.
    pub residency_promotion_refusals: f64,
    /// Drafted cycles since load whose rows the rule set to one: the draft
    /// proposed and the verify took the anchor alone. The speculative cycle
    /// counts (`mtpCycles`) leave these out.
    pub draft_one_row_cycles: f64,
    /// Decode steps since load that ran the rows of 2..=8 scheduled turns in
    /// one pass (the lane step); a turn decoding alone adds none.
    pub lane_steps: f64,
    /// Scheduled DFlash2 verify-tree cycles since load, by tree path, with
    /// the tree widths and phase wall times they spent. Solo cycles count per
    /// turn; multi-lane cycles count per wave and carry separate lane and
    /// total-node sums. Microsecond fields are cumulative wall time.
    pub tree_solo_cycles: f64,
    pub tree_solo_nodes: f64,
    pub tree_solo_propose_micros: f64,
    pub tree_solo_verify_micros: f64,
    /// Solo verify split: the forward call (graph build plus final eval) and
    /// the final eval alone. The outer readback/sync is `verify - forward`.
    pub tree_solo_verify_forward_micros: f64,
    pub tree_solo_verify_eval_micros: f64,
    pub tree_solo_commit_micros: f64,
    pub tree_multi_cycles: f64,
    pub tree_multi_lanes: f64,
    pub tree_multi_nodes: f64,
    pub tree_multi_propose_micros: f64,
    pub tree_multi_verify_micros: f64,
    pub tree_multi_commit_micros: f64,
    pub tree_multi_accepted: f64,
    /// Multi-lane tree entries that had to drain a previous deferred tree
    /// commit before proposing, and the wall time those waits took.
    pub tree_commit_wait_calls: f64,
    pub tree_commit_wait_micros: f64,
    /// Synchronous PLE layer calls inside the multi-lane tree pass.
    pub tree_ple_calls: f64,
    pub tree_ple_micros: f64,
    /// Multi-lane verify split by wave lane count 2/3/4/5+ (wide): cycles,
    /// verify rows, verify wall time, and accepted draft tokens. These sum into
    /// the aggregate multi-lane fields above, including `treeMultiAccepted`.
    pub tree_multi2_cycles: f64,
    pub tree_multi2_nodes: f64,
    pub tree_multi2_verify_micros: f64,
    pub tree_multi2_accepted: f64,
    pub tree_multi3_cycles: f64,
    pub tree_multi3_nodes: f64,
    pub tree_multi3_verify_micros: f64,
    pub tree_multi3_accepted: f64,
    pub tree_multi4_cycles: f64,
    pub tree_multi4_nodes: f64,
    pub tree_multi4_verify_micros: f64,
    pub tree_multi4_accepted: f64,
    pub tree_multi_wide_cycles: f64,
    pub tree_multi_wide_nodes: f64,
    pub tree_multi_wide_verify_micros: f64,
    pub tree_multi_wide_accepted: f64,
    /// Multi-lane tree verify split a second way: the verify forward call
    /// (graph build plus final eval) and the final eval alone. The remainder
    /// of `tree_multi_verify_micros` is outer readback/sync.
    pub tree_multi_verify_forward_micros: f64,
    pub tree_multi_verify_eval_micros: f64,
    /// Cached-only paged-KV prefix blocks allocated away or evicted by the
    /// prefix cache since load. A rising delta means the hot KV prefix was
    /// lost under pool pressure, separate from administrative removals.
    pub prefix_cache_evicted_blocks: f64,
    /// Where the routed experts live: every one in a direct bank, partial
    /// slots because the host refused the whole bank set or because the
    /// store plan streams them, or per-row imports.
    #[napi(ts_type = "'direct' | 'host-gate' | 'store-plan' | 'rows'")]
    pub residency: String,
    /// Routed experts per layer in the checkpoint.
    pub expert_count: u32,
    /// Present when the experts take partial slots: the host gate's or the
    /// store plan's reason.
    pub fallback_reason: Option<String>,
    /// Token/PLE rows asked of the decoded-row LRU since load, and the ones
    /// it had to import.
    pub decoded_row_lookups: f64,
    pub decoded_row_misses: f64,
    /// Share of decoded-row lookups served without an import.
    pub decoded_row_hit_rate: f64,
    /// Imported rows whose bytes a reader thread had ready, and those the
    /// model thread read or waited for after requesting them.
    pub prefetched_rows: f64,
    pub late_rows: f64,
    /// Decoded rows the LRU bound evicted since load, and the bytes those
    /// evictions released (a window's shared buffer goes with its last row).
    pub decoded_row_evictions: f64,
    pub decoded_row_evicted_bytes: f64,
    /// Routed experts the slots or banks served without a read since load.
    pub slot_hits: f64,
    /// Routed experts a slot fill read from the checkpoint since load.
    pub slot_misses: f64,
    /// Bytes read from the checkpoint files since load (expert fills and row
    /// imports); the page cache may serve part of them.
    pub checkpoint_bytes_read: f64,
    /// Replay passes after a tentative device route missed the slots: each
    /// pass a decode token runs again from its missed layer (on device or
    /// host routes; one token can run several) and each prefill window.
    pub route_replays: f64,
    /// Decode tokens that ran a tentative device-route pass, and those of
    /// them whose routes missed the slots.
    pub route_tries: f64,
    pub route_miss_tokens: f64,
    /// Decode layers replays ran again on device routes after reading the
    /// missed experts, and those they ran again on host routes.
    pub replayed_layers: f64,
    pub host_tail_layers: f64,
    /// Times the route guard sent decode tokens to host routes.
    pub route_guard_trips: f64,
    /// Slot fills since load, the wall time inside them in microseconds, and
    /// the bytes they asked of the checkpoint files (each wanted range
    /// rounded out to 16 KiB pages, a page two ranges share read once, no
    /// bytes between two ranges).
    pub fill_calls: f64,
    pub fill_micros: f64,
    pub fill_read_bytes: f64,
    /// The share of `fillCalls`, `fillMicros`, `fillReadBytes`,
    /// `slotMisses`, `checkpointBytesRead` and `routeReplays` that prefill
    /// passes moved since load; decode fills and MTP verification passes are
    /// not in them.
    pub prefill_fill_calls: f64,
    pub prefill_fill_micros: f64,
    pub prefill_fill_read_bytes: f64,
    pub prefill_slot_misses: f64,
    pub prefill_checkpoint_bytes_read: f64,
    pub prefill_route_replays: f64,
    /// Layer-major prefill groups of two or more windows since load, and the
    /// windows they ran.
    pub group_passes: f64,
    pub group_windows: f64,
    /// Stored prefix states with a RAM copy, and the bytes of every stored
    /// state.
    pub prefix_states: f64,
    pub prefix_state_bytes: f64,
    /// States published since load, and turns that resumed from one.
    pub prefix_published: f64,
    pub prefix_restored: f64,
    /// Points not published since load, by reason (a disk read-back the
    /// room or live check refuses counts too): the room the plan leaves for
    /// states had none even after the oldest went; the host's free memory or
    /// MLX's active ceiling had none; the blocks below the point did not
    /// register; a pass a cold prefill does not run came before it; a load
    /// with the MTP head had no draft history there.
    pub prefix_refused_room: f64,
    pub prefix_refused_live: f64,
    pub prefix_refused_register: f64,
    pub prefix_refused_off_grid: f64,
    pub prefix_refused_draft: f64,
    /// Text turns that planned no point since load: the request asked for no
    /// reuse; or no block-aligned row lies past the resume row before the
    /// prompt's last token.
    pub prefix_skipped_reuse_off: f64,
    pub prefix_skipped_no_points: f64,
    /// Turns that ended before their replay point was reached: a pass ran
    /// past it, or the turn was cancelled, failed or reset first.
    pub prefix_missed_replay: f64,
    /// States dropped since load because a block of their chain left the
    /// prefix cache, and because memory gave up their RAM copy.
    pub prefix_dropped_kv: f64,
    pub prefix_dropped_memory: f64,
    /// States a prune found stale (missing cached KV chain, or a changed
    /// grid), and RAM copies of stored states released or removed for any
    /// reason including durable RAM drops and command resets.
    pub prefix_stale_kv_states: f64,
    pub prefix_states_ram_dropped: f64,
    /// Durable-state disk reads that hit the wait window (state stays on disk;
    /// the lookup falls back to an older RAM prefix) or failed and dropped the
    /// entry.
    pub prefix_disk_read_busy: f64,
    pub prefix_disk_read_failed: f64,
    /// The stored states' disk tier is open and takes writes.
    pub prefix_disk_enabled: bool,
    /// States waiting for their disk write, the one in flight included.
    pub prefix_disk_waiting: f64,
    /// States written whose whole chain is on disk.
    pub prefix_disk_durable: f64,
    /// Waiting states not written: their conversation went on.
    pub prefix_disk_unneeded: f64,
    /// States not written or dropped (chain incomplete, room, a failed
    /// write, a closed cache), and copies the writer refused.
    pub prefix_disk_refused: f64,
    /// States read back from disk into memory.
    pub prefix_disk_restored: f64,
    /// States a persistent cache took back at load: on disk only until a
    /// turn reads one back.
    pub prefix_disk_adopted: f64,
    /// States removed from disk: a block or draft segment of their chain
    /// was not there, or they did not read back.
    pub prefix_disk_dropped_chain: f64,
    /// Block and draft-segment copies waiting for the writer.
    pub prefix_disk_owed_blocks: f64,
    /// Bytes of states written.
    pub prefix_disk_state_bytes_written: f64,
}

impl Qwen4ExpResidencyInfo {
    /// The stored states' counters, each under its `prefix*` name.
    pub fn with_prefix_counters(self, c: &prefix_state::Counters) -> Self {
        Self {
            prefix_published: c.published as f64,
            prefix_restored: c.restored as f64,
            prefix_refused_room: c.refused_room as f64,
            prefix_refused_live: c.refused_live as f64,
            prefix_refused_register: c.refused_register as f64,
            prefix_refused_off_grid: c.refused_off_grid as f64,
            prefix_refused_draft: c.refused_draft as f64,
            prefix_skipped_reuse_off: c.skipped_reuse_off as f64,
            prefix_skipped_no_points: c.skipped_no_points as f64,
            prefix_missed_replay: c.missed_replay as f64,
            prefix_dropped_kv: c.dropped_kv as f64,
            prefix_dropped_memory: c.dropped_memory as f64,
            prefix_stale_kv_states: c.stale_kv as f64,
            prefix_states_ram_dropped: c.ram_dropped as f64,
            prefix_disk_read_busy: c.disk_read_busy as f64,
            prefix_disk_read_failed: c.disk_read_failed as f64,
            ..self
        }
    }
}

#[napi(object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4ExpContextLimits {
    pub effective_window_tokens: u32,
    pub paged_block_capacity: u32,
    pub paged_block_size: u32,
    pub trained_window_tokens: u32,
    /// The output budget fills the window: a prompt leaves room for one new
    /// token and the budget is clamped to `window - prompt`.
    pub rest_of_window_output_budget: bool,
    /// An omitted budget on `effective_window_tokens` is the rest of that
    /// window.
    pub omitted_budget_is_rest_of_window: bool,
    /// Format of the K/V every turn writes.
    #[napi(ts_type = "'int8' | 'bf16'")]
    pub kv_format: String,
}

impl Qwen4ExpContextLimits {
    /// The window of the memory plan the load settled on, for every turn.
    pub fn from_plan(
        config: &config::Config,
        plan: &crate::engine::memory_plan::MemoryPlan,
        cap: u32,
    ) -> Result<Self> {
        let pool = plan
            .pool
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4Exp memory plan: the load planned no pool"))?;
        Ok(Self {
            effective_window_tokens: pool.lane.window.maximum().min(cap),
            paged_block_capacity: pool.max_blocks,
            paged_block_size: crate::engine::memory_plan::KV_PAGE_TOKENS as u32,
            trained_window_tokens: config.max_position_embeddings.min(u32::MAX as usize) as u32,
            rest_of_window_output_budget: true,
            omitted_budget_is_rest_of_window: true,
            kv_format: config.kv_format.as_str().into(),
        })
    }
}

/// Outcome of one target planning / residency / pool-setup attempt.
pub enum TargetLoadOutcome<T> {
    Ready(T),
    /// Target planning or actual residency degraded (`!store.whole` or
    /// `!plan.direct`) while an auto-discovered draft was attached; drop the
    /// auto-draft and retry target-only.
    DegradedResidency(String),
}

/// Run target planning, residency selection, bank loading, and context checks
/// with soft-skip recovery for an **auto-discovered** DFlash2 draft.
///
/// - When `auto_draft && draft.is_some()`, any target planning/residency/pool
///   error OR actual residency degradation (`!store.whole` / `!plan.direct`)
///   drops the auto-draft via `drop_draft`, logs a warning, and retries once
///   target-only (`draft = None`).
/// - When the draft was explicitly requested (`!auto_draft`), every error is
///   propagated strictly without retrying.
pub fn load_target_with_auto_draft_fallback<D, T>(
    label: &str,
    mut draft: Option<D>,
    auto_draft: bool,
    mut attempt: impl FnMut(&mut Option<D>, bool) -> Result<TargetLoadOutcome<T>>,
    mut drop_draft: impl FnMut(Option<D>),
) -> Result<(T, Option<D>)> {
    loop {
        let is_auto_attached = auto_draft && draft.is_some();
        match attempt(&mut draft, is_auto_attached) {
            Ok(TargetLoadOutcome::Ready(ready)) => return Ok((ready, draft)),
            Ok(TargetLoadOutcome::DegradedResidency(reason)) => {
                if !is_auto_attached {
                    return Err(Error::from_reason(reason));
                }
                tracing::warn!(
                    "{label} auto-draft: soft-skipping after load ({reason}); freeing draft and retrying target-only"
                );
                drop_draft(draft.take());
            }
            Err(err) => {
                if is_auto_attached {
                    tracing::warn!(
                        "{label} auto-draft: target planning/load failed with auto-draft ({}); freeing draft and retrying target-only",
                        err.reason
                    );
                    drop_draft(draft.take());
                    continue;
                }
                return Err(err);
            }
        }
    }
}

/// Qwen3.8-Flash-Next with bounded SSD weights, native MTP, image input and
/// paged scheduling. Inference and cache mutations run on one owned thread.
#[napi]
pub struct Qwen4ExpModel {
    #[napi(skip)]
    pub thread: ModelThread<ModelCommand>,
    #[napi(skip)]
    pub config: config::Config,
    #[napi(skip)]
    pub assets_path: String,
    #[napi(skip)]
    pub has_mtp: bool,
    /// Full direct residency is active and every MTP expert bank is resident in RAM
    /// (e.g. Qwen4-35B-A3B inline `blk.40` on 64–128 GB Macs).
    #[napi(skip)]
    pub mtp_banks_resident: bool,
    /// A DFlash2 draft is attached.
    #[napi(skip)]
    pub has_draft: bool,
    /// Whether this load owns a Metal block-paged KV pool (`false` on CUDA/CPU
    /// flat BF16 KV execution).
    #[napi(skip)]
    pub has_paged_cache: bool,
    #[napi(skip)]
    pub context_limits: Qwen4ExpContextLimits,
    #[napi(skip)]
    pub residency: memory::Plan,
    #[napi(skip)]
    pub live: Arc<live::Live>,
    #[napi(skip)]
    pub lookup: Arc<weights::LookupStats>,
    #[napi(skip)]
    pub supports_images: bool,
    #[napi(skip)]
    pub prefix: Arc<prefix_disk::Telemetry>,
    #[napi(skip)]
    pub prefix_closer: Option<std::sync::Weak<prefix_disk::Closer>>,
    #[napi(skip)]
    pub state_tier: crate::disk_tier::TierHandle,
    #[napi(skip)]
    pub live_pool: Arc<crate::engine::hybrid_scheduler::LivePoolSnapshot>,
    #[napi(skip)]
    pub max_lanes: usize,
    /// Lead distance (`Some(3)`) when a validated `qwen4-index.safetensors`
    /// lookahead overlay is attached to this model; `None` otherwise.
    #[napi(skip)]
    pub index_overlay_lead: Option<usize>,
    /// Checkpoint identity (including any attached index overlay digest).
    #[napi(skip)]
    pub checkpoint_identity: Option<String>,
}
#[napi]
impl Qwen4ExpModel {
    /// Frees the weights, caches and state now: the model thread drops them
    /// and exits; every later call fails.
    #[napi]
    pub async fn dispose(&self) -> Result<()> {
        self.thread.dispose().await
    }

    #[napi]
    pub async fn load(model_path: String, options: Option<Qwen4ExpLoadOptions>) -> Result<Self> {
        const LABEL: &str = "Qwen4Exp";
        let options = options.unwrap_or_default();
        let max_memory =
            crate::models::qwen3_5::load_plan::max_memory_option(LABEL, options.max_memory_bytes)?;
        let max_context =
            crate::nn::rope_scaling::max_context_option(LABEL, options.max_context_tokens)?;
        // `gguf::assets` leases the returned sidecar for the model's
        // lifetime; when init fails, the caller must release that reference
        // or the dir is pinned against the cache cap forever.
        let leased_assets = std::sync::Arc::new(std::sync::Mutex::new(None::<PathBuf>));
        let leased_assets_init = std::sync::Arc::clone(&leased_assets);
        let (thread, ready) = ModelThread::spawn_with_scheduler(
            move || {
                // Propagate `MLX_QWEN4_PLAN` (including MLX thread TF32) onto the
                // dedicated model thread before any weight load or forward ops.
                let _ = precision::Plan::current();
                let path = PathBuf::from(model_path);
                let mut weights = weights::Store::open(&path)?;
                let mut config = load_plan::checkpoint_config(&weights, &path)?;
                let overlay_path = resolve_index_overlay_path(&options);
                if let Some(ref overlay) = overlay_path {
                    weights.attach_qwen4_index_overlay(Path::new(overlay), &config)?;
                }
                let assets = if weights.gguf {
                    let a = gguf::assets(&path, &weights, &config)?;
                    *leased_assets_init
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner()) = Some(a.clone());
                    a
                } else {
                    path.clone()
                };
                let raw = load_plan::attach_auxiliary(
                    &mut weights,
                    &mut config,
                    &path,
                    options.auxiliary_model_path.as_deref(),
                )?;
                load_plan::serve_context(LABEL, &mut config, max_context)?;
                config.kv_format =
                    load_plan::resolve_kv_format(LABEL, options.kv_format.as_deref(), &config)?;
                let checkpoint_has_mtp = auxiliary::validate_mtp(&weights, &config)?;
                let draft_req = load_plan::DraftRequest::from_options(
                    options.draft_model_path.as_deref(),
                    options.auto_draft_model_path.clone(),
                    options.auto_load_draft,
                );
                let env = std::env::var(crate::cold_tier::PERSIST_PAGED_CACHE_ENV).ok();
                let (tier_options, disk) = disk_plan(LABEL, &options, env.as_deref())?;
                let use_paged = paged_backend_enabled_for_config(&config);
                let disk = disk && use_paged;
                let vision = media::Vision::metadata(&raw, &weights, &config)?;
                let supports_images = vision.available();
                let tokenizer = Arc::new(load_qwen4_tokenizer(&assets, weights.gguf)?);
                check_tokenizer_tags(&tokenizer)?;
                let (open, user_open) = match tokenizer.encode_sync("<|im_start|>", Some(false))?[..]
                {
                    [id] => {
                        let asst = match tokenizer
                            .encode_sync("<|im_start|>assistant", Some(false))?[..]
                        {
                            [first, role] if first == id => vec![id, role],
                            _ => vec![id],
                        };
                        let user_ids = tokenizer.encode_sync("<|im_start|>user", Some(false))?;
                        let user = if asst.len() > 1 && user_ids.len() > 1 && user_ids[0] == id {
                            user_ids
                        } else {
                            Vec::new()
                        };
                        (asst, user)
                    }
                    _ => (Vec::new(), Vec::new()),
                };
                let mut defaults =
                    crate::engine::persistence::parse_generation_defaults(Path::new(&assets));
                if weights.gguf {
                    gguf::fill_generation_defaults(&weights.metadata, &mut defaults);
                }
                let margin = load_plan::host_margin();
                let base_inventory = weights.load_inventory(&config, supports_images)?;
                let cand_inventory = if checkpoint_has_mtp {
                    weights.set_mtp_disabled(true);
                    let inv = weights.load_inventory(&config, supports_images)?;
                    weights.set_mtp_disabled(false);
                    inv
                } else {
                    base_inventory
                };
                let auto_draft = matches!(draft_req, load_plan::DraftRequest::Auto { .. });
                let draft = match draft_req {
                    load_plan::DraftRequest::Disabled => None,
                    load_plan::DraftRequest::Explicit(dir) => {
                        if checkpoint_has_mtp {
                            tracing::info!(
                                "{LABEL} draft: DFlash2 draft at {} takes precedence over checkpoint MTP head",
                                dir.display()
                            );
                        }
                        Some(decoder::load_draft(&dir, &config)?)
                    }
                    load_plan::DraftRequest::Auto {
                        auto_draft_model_path,
                    } => {
                        let pre_live = memory::live_memory().ok_or_else(|| {
                            Error::from_reason(format!(
                                "{LABEL} memory plan: the device working set is unreadable; refusing an unplanned load"
                            ))
                        })?;
                        let host = if weights.plan.physical_bytes.is_some() {
                            memory::host_memory().ok()
                        } else {
                            None
                        };
                        let mut loaded_auto = None;
                        for cand in load_plan::discover_qwen4_dflash2_candidates(
                            &path,
                            auto_draft_model_path.as_deref(),
                        ) {
                            let cand_price =
                                match load_plan::DraftPrice::of_checkpoint(LABEL, &config, &cand) {
                                    Ok(price) => price,
                                    Err(err) => {
                                        tracing::warn!(
                                            "{LABEL} auto-draft: skipping {}: {}",
                                            cand.display(),
                                            err.reason
                                        );
                                        continue;
                                    }
                                };
                            if let Err(reason) = load_plan::check_auto_draft_residency(
                                LABEL,
                                &config,
                                &base_inventory,
                                &cand_inventory,
                                pre_live,
                                max_memory,
                                max_context,
                                checkpoint_has_mtp,
                                disk,
                                cand_price,
                                margin,
                                host.as_ref(),
                            ) {
                                tracing::warn!(
                                    "{LABEL} auto-draft: skipping {}: {reason}",
                                    cand.display()
                                );
                                continue;
                            }
                            match decoder::load_draft(&cand, &config) {
                                Ok(d) => {
                                    if checkpoint_has_mtp {
                                        tracing::info!(
                                            "{LABEL} auto-draft: loaded DFlash2 draft from {} (takes precedence over checkpoint MTP head)",
                                            cand.display()
                                        );
                                    } else {
                                        tracing::info!(
                                            "{LABEL} auto-draft: loaded DFlash2 draft from {}",
                                            cand.display()
                                        );
                                    }
                                    loaded_auto = Some(d);
                                    break;
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        "{LABEL} auto-draft: failed to load {}: {}; soft-skipping",
                                        cand.display(),
                                        err.reason
                                    );
                                    crate::array::memory::clear_cache();
                                }
                            }
                        }
                        loaded_auto
                    }
                };
                let mut initial_weights = Some(weights);
                let (
                    (
                        decoder,
                        pool_guard,
                        memory_plan,
                        has_paged_cache,
                        context_limits,
                        effective_has_mtp,
                        ssd_kv_plan,
                        planned_lanes,
                    ),
                    draft,
                ) = load_target_with_auto_draft_fallback(
                    LABEL,
                    draft,
                    auto_draft,
                    |draft_opt, is_auto_attached| {
                        let mut weights = match initial_weights.take() {
                            Some(w) => w,
                            None => {
                                let mut reopened = weights::Store::open(&path)?;
                                let mut cfg_copy = config.clone();
                                if let Some(ref overlay) = overlay_path {
                                    reopened.attach_qwen4_index_overlay(
                                        Path::new(overlay),
                                        &cfg_copy,
                                    )?;
                                }
                                let _ = load_plan::attach_auxiliary(
                                    &mut reopened,
                                    &mut cfg_copy,
                                    &path,
                                    options.auxiliary_model_path.as_deref(),
                                )?;
                                reopened
                            }
                        };
                        weights.set_mtp_disabled(draft_opt.is_some());
                        let mut inventory = weights.load_inventory(&config, supports_images)?;
                        let mut effective_has_mtp = checkpoint_has_mtp && draft_opt.is_none();
                        let mut draft_price = draft_opt
                            .as_ref()
                            .map_or_else(load_plan::DraftPrice::default, |d| {
                                load_plan::DraftPrice::of(&config, &d.config, d.weight_bytes)
                            });
                        let live = match memory::live_memory() {
                            Some(live) => live,
                            None => {
                                initial_weights = Some(weights);
                                return Err(Error::from_reason(format!(
                                    "{LABEL} memory plan: the device working set is unreadable; refusing an unplanned load"
                                )));
                            }
                        };
                        let is_inline_mtp = effective_has_mtp
                            && weights.inline_mtp_block.is_some()
                            && options.auxiliary_model_path.is_none();
                        let decision = if is_inline_mtp {
                            let no_mtp_inv = {
                                weights.set_mtp_disabled(true);
                                let inv = weights.load_inventory(&config, supports_images)?;
                                weights.set_mtp_disabled(false);
                                inv
                            };
                            match load_plan::plan_store_with_inline_mtp_policy(
                                LABEL,
                                &config,
                                &inventory,
                                &no_mtp_inv,
                                live,
                                max_memory,
                                max_context,
                                effective_has_mtp,
                                true,
                                disk,
                                draft_price,
                                margin,
                            ) {
                                Ok((decision, keep_mtp)) => {
                                    if !keep_mtp {
                                        weights.set_mtp_disabled(true);
                                        effective_has_mtp = false;
                                        inventory = no_mtp_inv;
                                    }
                                    decision
                                }
                                Err(err) => {
                                    initial_weights = Some(weights);
                                    return Err(err);
                                }
                            }
                        } else {
                            match load_plan::plan_store_with_ssd_kv_policy(
                                LABEL,
                                &config,
                                &inventory,
                                live,
                                max_memory,
                                max_context,
                                effective_has_mtp,
                                disk,
                                draft_price,
                                margin,
                            ) {
                                Ok(decision) => decision,
                                Err(err) => {
                                    initial_weights = Some(weights);
                                    return Err(err);
                                }
                            }
                        };
                        if is_auto_attached && !decision.store.whole {
                            initial_weights = Some(weights);
                            return Ok(TargetLoadOutcome::DegradedResidency(
                                "store plan lost whole-store residency (store.whole == false)"
                                    .into(),
                            ));
                        }
                        weights.set_store_plan(decision.store, inventory.store_fixed_bytes);
                        let mut decoder = decoder::Decoder::new(config.clone(), weights)?;
                        decoder.register_cache_limit();
                        if crate::array::memory::get_cache_memory() > 0.0 {
                            crate::array::memory::clear_cache();
                        }
                        decoder.weights.select_residency(
                            inventory
                                .store_fixed_bytes
                                .saturating_add(decision.store.row_cache_bytes)
                                .saturating_add(decision.allowance)
                                .saturating_add(load_plan::state_staging(
                                    &config,
                                    effective_has_mtp,
                                    disk,
                                )),
                        )?;
                        // Only treat `plan.direct == false` as a degraded residency when
                        // the target is a GGUF direct-eligible store that actually fell
                        // back (e.g. host-gate or store-plan). Off-Metal / safetensors
                        // flat-KV loads never use direct expert banks (`fallback == None`)
                        // and must keep a compatible auto-discovered draft.
                        if is_auto_attached
                            && !decoder.weights.plan.direct
                            && decoder.weights.live.fallback().is_some()
                        {
                            return Ok(TargetLoadOutcome::DegradedResidency(
                                    "actual target residency fell back from direct expert banks (plan.direct == false)"
                                        .into(),
                                ));
                        }
                        decoder.weights.prepare_hot()?;
                        decoder.weights.prepare_post_hot_banks()?;
                        if !crate::accelerator::host_has_metal()
                            && crate::accelerator::cuda_ops_available()
                        {
                            crate::array::memory::clear_cache();
                        }
                        let (pool_guard, memory_plan, pool_bytes, ssd_kv_plan) = {
                            let mut growth_guard = Some(
                                crate::cache_limit::pool_growth_lock()
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner()),
                            );
                            let held_back = decoder.weights.held_back_bytes();
                            let vision_reserve =
                                load_plan::vision_reserve_bytes(&config, &inventory);
                            // Prebuild optional draft-only Q4 `a4g64` lm_head (Metal & CUDA —
                            // matches `load_plan::estimated_draft_q4_head_bytes`) after the
                            // target `lm_head` is resident; auto-evict cleanly and disable
                            // opt-in if it shrinks `pool.lane.window` or threatens
                            // `max_context` / `store.whole`.
                            // Note: unified-memory live/in-flight pinned PLE reservations
                            // are already included in `live.registered_pool_bytes` via
                            // `CacheLimitCoordinator::register_host_pool`.
                            if (crate::accelerator::metal_ops_available()
                                || crate::accelerator::cuda_ops_available())
                                && let Some(ref mut arc_draft) = *draft_opt
                                && let Some(draft_mut) = Arc::get_mut(arc_draft)
                            {
                                let output_ql = decoder.lm_head_qlinear();
                                let output_proj = if output_ql.is_none() {
                                    decoder.lm_head_bf16_proj()
                                } else {
                                    None
                                };
                                if output_ql.is_some() || output_proj.is_some() {
                                    let base_window = memory::live_memory()
                                        .and_then(|live_before| {
                                            load_plan::plan_engine_with_margin(
                                                LABEL,
                                                &config,
                                                live_before,
                                                held_back.saturating_add(vision_reserve),
                                                max_memory,
                                                effective_has_mtp,
                                                disk,
                                                draft_price,
                                                decision.states,
                                                margin,
                                            )
                                            .ok()
                                        })
                                        .and_then(|plan| {
                                            plan.pool.map(|p| p.lane.window.maximum())
                                        });
                                    let q4_bytes = if let Some(ql) = output_ql.as_ref() {
                                        draft_mut.prebuild_draft_af4g64_head_from_qlinear(ql)
                                    } else if let Some(proj) = output_proj.as_ref() {
                                        draft_mut.prebuild_draft_af4g64_head(proj)
                                    } else {
                                        0
                                    };
                                    if q4_bytes > 0 {
                                        let with_q4_price = load_plan::DraftPrice {
                                            weights: draft_mut.weight_bytes,
                                            ..draft_price
                                        };
                                        let q4_plan_ok = memory::live_memory()
                                                .and_then(|live_after| {
                                                    load_plan::plan_engine_with_margin(
                                                        LABEL,
                                                        &config,
                                                        live_after,
                                                        held_back.saturating_add(vision_reserve),
                                                        max_memory,
                                                        effective_has_mtp,
                                                        disk,
                                                        with_q4_price,
                                                        decision.states,
                                                        margin,
                                                    )
                                                    .ok()
                                                })
                                                .is_some_and(|plan| {
                                                    let q4_ssd_kv = if use_paged {
                                                        plan.pool.as_ref().and_then(|pool_plan| {
                                                            load_plan::SsdKvPlan::resolve(
                                                                &config,
                                                                pool_plan,
                                                                effective_has_mtp,
                                                                disk,
                                                                max_context,
                                                                crate::accelerator::host_has_metal(
                                                                ),
                                                            )
                                                        })
                                                    } else {
                                                        None
                                                    };
                                                    load_plan::check_context_with_ssd_kv(
                                                        LABEL,
                                                        &plan,
                                                        max_context,
                                                        q4_ssd_kv,
                                                    )
                                                    .is_ok()
                                                        && plan.pool.is_some()
                                                        && match (
                                                            base_window,
                                                            plan.pool
                                                                .map(|p| p.lane.window.maximum()),
                                                        ) {
                                                            (Some(base_w), Some(q4_w)) => {
                                                                load_plan::q4_draft_head_preserves_window(
                                                                    base_w, q4_w,
                                                                )
                                                            }
                                                            (Some(_), None) => false,
                                                            _ => true,
                                                        }
                                                });
                                        if q4_plan_ok && decision.store.whole {
                                            draft_price = with_q4_price;
                                            tracing::info!(
                                                "{LABEL} draft: prebuilt optional Q4 a4g64 lm_head ({:.1} MiB)",
                                                q4_bytes as f64 / (1024.0 * 1024.0)
                                            );
                                        } else {
                                            let freed = draft_mut.disable_draft_af4g64_head();
                                            draft_price.weights = draft_mut.weight_bytes;
                                            crate::array::memory::clear_cache();
                                            tracing::info!(
                                                "{LABEL} draft: evicted optional Q4 draft lm_head ({:.1} MiB) to preserve KV window; falling back to target lm_head",
                                                freed as f64 / (1024.0 * 1024.0)
                                            );
                                        }
                                    }
                                }
                            }
                            let resolve_plan = |weights: &mut weights::Store,
                                                forbid_cap_reduction: bool|
                             -> Result<(
                                crate::engine::memory_plan::MemoryPlan,
                                Option<load_plan::SsdKvPlan>,
                            )> {
                                let cur_held_back = weights.held_back_bytes();
                                let engine = |hb: u64| {
                                    let live = memory::live_memory().ok_or_else(|| {
                                        Error::from_reason(format!(
                                            "{LABEL} memory plan: the device working set is unreadable"
                                        ))
                                    })?;
                                    // Unified-memory live/in-flight pinned PLE reservations are
                                    // already inside `live.registered_pool_bytes`.
                                    load_plan::plan_engine_with_margin(
                                        LABEL,
                                        &config,
                                        live,
                                        hb.saturating_add(vision_reserve),
                                        max_memory,
                                        effective_has_mtp,
                                        disk,
                                        draft_price,
                                        decision.states,
                                        margin,
                                    )
                                };
                                let plan = load_plan::settle_preserving_unified_ple_pin(
                                    &engine,
                                    cur_held_back,
                                    decision.allowance,
                                    forbid_cap_reduction,
                                    weights,
                                )?;
                                let ssd_kv_plan = if use_paged {
                                    plan.pool.as_ref().and_then(|pool_plan| {
                                        load_plan::SsdKvPlan::resolve(
                                            &config,
                                            pool_plan,
                                            effective_has_mtp,
                                            disk,
                                            max_context,
                                            crate::accelerator::host_has_metal(),
                                        )
                                    })
                                } else {
                                    None
                                };
                                load_plan::check_context_with_ssd_kv(
                                    LABEL,
                                    &plan,
                                    max_context,
                                    ssd_kv_plan,
                                )?;
                                Ok((plan, ssd_kv_plan))
                            };
                            let plan_needs_ple_unpin =
                                |plan: &crate::engine::memory_plan::MemoryPlan,
                                 ssd_kv: Option<load_plan::SsdKvPlan>| {
                                    let Some(pool) = plan.pool.as_ref() else {
                                        return true;
                                    };
                                    let Some(requested) = max_context else {
                                        return false;
                                    };
                                    let effective_window = ssd_kv.map_or_else(
                                        || pool.lane.window.maximum(),
                                        |s| s.virtual_window_tokens.min(pool.lane.window.window),
                                    );
                                    effective_window < requested
                                };
                            let (mut plan, mut ssd_kv_plan) =
                                match resolve_plan(&mut decoder.weights, false) {
                                    Ok(ok) => ok,
                                    Err(first_err) => {
                                        if decoder.weights.unpin_safe_embed_tokens() {
                                            resolve_plan(&mut decoder.weights, false)?
                                        } else {
                                            return Err(first_err);
                                        }
                                    }
                                };
                            // Default `auto` mode streams GGUF PLE through
                            // `PlePool` + bounded `PleRowCache`, so
                            // `gguf_ple_pin_candidate_bytes()` returns `0`
                            // unless full-table pinning was explicitly opted in
                            // via `MLX_QWEN4_PLE_PIN=1`.
                            let candidate_ple = decoder.weights.gguf_ple_pin_candidate_bytes();
                            if candidate_ple > 0 {
                                let is_unified = crate::accelerator::caps().is_unified_memory;
                                let candidate_ple_unified =
                                    if is_unified { candidate_ple } else { 0 };
                                let plan_ceiling_unified = if is_unified {
                                    Some(plan.ceiling_bytes())
                                } else {
                                    None
                                };
                                if decoder.weights.can_pin_gguf_ple(plan_ceiling_unified) {
                                    let dry_run_ok = if candidate_ple_unified == 0 {
                                        true
                                    } else {
                                        // Sibling unified pinned PLEs are already in
                                        // `live_dry.registered_pool_bytes`; add only this
                                        // store's not-yet-reserved `candidate_ple_unified`.
                                        memory::live_memory().is_some_and(|live_dry| {
                                            load_plan::ple_pin_fits_engine_plan(
                                                LABEL,
                                                &config,
                                                live_dry,
                                                decoder.weights.held_back_bytes(),
                                                vision_reserve,
                                                candidate_ple_unified,
                                                max_memory,
                                                max_context,
                                                effective_has_mtp,
                                                disk,
                                                draft_price,
                                                decision.states,
                                                margin,
                                                use_paged,
                                                decision.store.whole && decoder.weights.plan.direct,
                                                decision.allowance,
                                            )
                                        })
                                    };
                                    if !dry_run_ok {
                                        let ple_gib =
                                            candidate_ple as f64 / (1024.0 * 1024.0 * 1024.0);
                                        let hard_budget_gib = plan.hard_budget_bytes as f64
                                            / (1024.0 * 1024.0 * 1024.0);
                                        tracing::warn!(
                                            target: "mlx_core::qwen4_exp",
                                            ple_mib = candidate_ple / (1 << 20),
                                            ple_gib = format!("{ple_gib:.2}"),
                                            hard_budget_gib = format!("{hard_budget_gib:.2}"),
                                            ceiling_mib = plan.ceiling_bytes() / (1 << 20),
                                            max_context = ?max_context,
                                            "MLX_QWEN4_PLE_PIN=1 skipped: PLE table ({ple_gib:.2} GiB) exceeds working-set memory plan ({hard_budget_gib:.2} GiB); falling back to streamed PlePool"
                                        );
                                    } else if let Some(prepared) =
                                        decoder.weights.prepare_gguf_ple_pin(plan_ceiling_unified)
                                    {
                                        // Release `pool_growth_lock` BEFORE allocating or reading
                                        // the multi-GiB PLE table so sibling models can probe/grow
                                        // concurrently while observing our reservation in
                                        // `CacheLimitCoordinator::registered_pool_bytes()`.
                                        drop(growth_guard.take());
                                        let _pinned = decoder.weights.finish_gguf_ple_pin(prepared);
                                        // Re-acquire `pool_growth_lock` and ALWAYS re-resolve the
                                        // memory plan because a sibling model may have grown its
                                        // KV pool while the lock was dropped.
                                        growth_guard = Some(
                                            crate::cache_limit::pool_growth_lock()
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner()),
                                        );
                                        if candidate_ple_unified > 0
                                            && load_plan::release_overbudget_pinned_ple_before_settle(
                                                &mut decoder.weights,
                                                |w| {
                                                    memory::live_memory().is_some_and(|live_now| {
                                                        load_plan::ple_pin_fits_current_live_plan(
                                                            LABEL,
                                                            &config,
                                                            live_now,
                                                            w.held_back_bytes(),
                                                            vision_reserve,
                                                            0,
                                                            max_memory,
                                                            max_context,
                                                            effective_has_mtp,
                                                            disk,
                                                            draft_price,
                                                            decision.states,
                                                            margin,
                                                            use_paged,
                                                            decision.store.whole && w.plan.direct,
                                                            decision.allowance,
                                                        )
                                                    })
                                                },
                                            )
                                        {
                                            tracing::warn!(
                                                target: "mlx_core::qwen4_exp",
                                                ple_mib = candidate_ple / (1 << 20),
                                                "MLX_QWEN4_PLE_PIN=1 no longer fits after concurrent memory growth; released pinned PLE before replanning to preserve expert residency"
                                            );
                                        }
                                        (plan, ssd_kv_plan) =
                                            load_plan::resolve_post_pin_plan_with_unpin_fallback(
                                                &mut decoder.weights,
                                                candidate_ple_unified,
                                                resolve_plan,
                                                |(p, s)| plan_needs_ple_unpin(p, *s),
                                            )?;
                                    }
                                }
                            }
                            debug_assert!(growth_guard.is_some());
                            let pool_plan = load_plan::fit_initial_pool_plan(LABEL, &config, &plan)
                                .ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "{LABEL} memory plan: the load planned no pool"
                                    ))
                                })?;
                            let pool_outcome = if use_paged {
                                let create_checked =
                                    |candidate: &crate::engine::memory_plan::PoolPlan| -> Result<(
                                        crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
                                        u64,
                                        u64,
                                    )> {
                                        let adapter = paged::create(
                                            &config,
                                            candidate,
                                            plan.ceiling_bytes(),
                                        )?;
                                        let pool_bytes = adapter
                                            .pool_allocated_bytes()
                                            .map_err(Error::from_reason)?;
                                        let pool_resident_bytes = adapter.pool_resident_bytes();
                                        load_plan::check_initial_pool_resident_budget(
                                            LABEL,
                                            &config,
                                            &plan,
                                            pool_resident_bytes,
                                        )?;
                                        Ok((adapter, pool_bytes, pool_resident_bytes))
                                    };
                                let (used_pool_plan, (adapter, pool_bytes, pool_resident_bytes)) =
                                    match create_checked(&pool_plan) {
                                        Ok(ready) => (pool_plan, ready),
                                        Err(first_err)
                                            if pool_plan.initial_blocks
                                                > pool_plan.runway_blocks =>
                                        {
                                            tracing::warn!(
                                                "{LABEL} pool: upfront initial_blocks={} exceeded budget or allocation ({first_err}); retrying at runway_blocks={}",
                                                pool_plan.initial_blocks,
                                                pool_plan.runway_blocks
                                            );
                                            let fallback_plan =
                                                crate::engine::memory_plan::PoolPlan {
                                                    initial_blocks: pool_plan.runway_blocks,
                                                    ..pool_plan
                                                };
                                            (fallback_plan, create_checked(&fallback_plan)?)
                                        }
                                        Err(first_err) => return Err(first_err),
                                    };
                                plan.pool = Some(used_pool_plan);
                                tracing::info!(
                                    "{LABEL} pool: kv_format={}, {} B blocks",
                                    config.kv_format.as_str(),
                                    adapter.bytes_per_block().map_err(Error::from_reason)?
                                );
                                decoder.paged = Some(adapter);
                                let guard = crate::cache_limit::coordinator()
                                    .register_pool(pool_resident_bytes);
                                (Some(guard), plan, pool_bytes, ssd_kv_plan)
                            } else {
                                tracing::info!(
                                    "{LABEL} flat KV cache: kv_format={}, window={} tokens",
                                    config.kv_format.as_str(),
                                    pool_plan.lane.window.maximum()
                                );
                                decoder.paged = None;
                                (None, plan, 0, None)
                            };
                            drop(growth_guard);
                            pool_outcome
                        };
                        if let (Some(adapter), Some(guard)) =
                            (decoder.paged.as_mut(), pool_guard.as_ref())
                        {
                            crate::engine::persistence::attach_pool_growth_notifier(adapter, guard);
                        }
                        tracing::info!("{LABEL} memory plan:\n{}", memory_plan.describe());
                        crate::models::qwen3_5::load_plan::audit_qwen35_load(
                            LABEL,
                            &memory_plan,
                            pool_bytes,
                        )?;
                        let has_paged_cache = decoder.paged.is_some();
                        let mut context_limits = Qwen4ExpContextLimits::from_plan(
                            &config,
                            &memory_plan,
                            max_context.unwrap_or_else(|| config.served_context_tokens()),
                        )?;
                        if !has_paged_cache {
                            context_limits.paged_block_capacity = 0;
                        }
                        if let Some(ssd_plan) = ssd_kv_plan {
                            let cap = max_context.unwrap_or_else(|| config.served_context_tokens());
                            context_limits.effective_window_tokens =
                                ssd_plan.virtual_window_tokens.min(cap);
                            tracing::info!(
                                "{LABEL} ssd_kv: format={:?}, virtual_window={} tokens (physical_ram={} tokens, hot_slots={}/layer [~{} tokens], index={:.1} MiB, budget={:.1} MiB)",
                                ssd_plan.format,
                                context_limits.effective_window_tokens,
                                ssd_plan.physical_window_tokens,
                                ssd_plan.hot_slots_per_layer,
                                u64::from(ssd_plan.hot_slots_per_layer)
                                    .saturating_mul(ssd_kv::SSD_KV_PAGE_TOKENS as u64),
                                ssd_plan.index_bytes as f64 / (1024.0 * 1024.0),
                                ssd_plan.budget_bytes as f64 / (1024.0 * 1024.0),
                            );
                        }
                        decoder
                            .weights
                            .set_active_ceiling(memory_plan.ceiling_bytes());
                        decoder.weights.publish_live();
                        // Register the final budget and the prefill window of the
                        // planned context.
                        decoder.adopt_plan(
                            context_limits.effective_window_tokens as usize,
                            decision.allowance_tokens,
                        );
                        // Start background direct expert-bank fill only after KV
                        // pool planning, creation, and audit settle so transient
                        // direct-fill staging buffers do not inflate `live_memory()`.
                        decoder.weights.start_direct_fill()?;
                        // Arm background critical-pressure auto-release for any
                        // host-pinned GGUF PLE table only after load planning,
                        // pool creation, and audit settle.
                        decoder.weights.arm_pinned_ple_pressure_release();
                        // Start optional background sequential pre-warm of
                        // mmap-backed safetensors PLE shards on high-RAM hosts
                        // only after admission, weight loading, and KV pool
                        // creation succeed.
                        decoder.weights.maybe_start_safe_ple_prewarm();
                        let lane_env = env_max_lanes();
                        let lane_ceiling = lane_ceiling_for(
                            crate::utils::host::physical_memory(),
                            crate::accelerator::host_has_metal()
                                && !crate::accelerator::cuda_ops_available(),
                            lane_env,
                        );
                        let planned_lanes = load_plan::plan_max_lanes(
                            &config,
                            &memory_plan,
                            draft_price,
                            effective_has_mtp,
                            lane_ceiling,
                            lane_env.is_some(),
                        );
                        tracing::info!(
                            "{LABEL} scheduler: max_lanes={} (host_ceiling={})",
                            planned_lanes,
                            lane_ceiling
                        );
                        Ok(TargetLoadOutcome::Ready((
                            decoder,
                            pool_guard,
                            memory_plan,
                            has_paged_cache,
                            context_limits,
                            effective_has_mtp,
                            ssd_kv_plan,
                            planned_lanes,
                        )))
                    },
                    |dropped| {
                        drop(dropped);
                        crate::array::memory::synchronize_and_clear_cache();
                    },
                )?;
                let has_mtp = effective_has_mtp;
                let residency = decoder.weights.plan.clone();
                let mtp_banks_resident =
                    has_mtp && decoder.weights.plan.direct && decoder.weights.mtp_banks_ready();
                let live = Arc::clone(&decoder.weights.live);
                let lookup = Arc::clone(&decoder.weights.lookup);
                let assets = assets.to_string_lossy().into_owned();
                let telemetry = Arc::new(prefix_disk::Telemetry::default());
                let mut inner = Inner {
                    decoder,
                    tokenizer,
                    defaults,
                    saved_history: SavedHistory::default(),
                    rows: std::collections::HashMap::new(),
                    row_access_seq: 0,
                    row_last_used: std::collections::HashMap::new(),
                    evicted_barrier_seqs: Vec::new(),
                    in_chat_barrier: false,
                    pending_turn_salt: std::cell::Cell::new(None),
                    active_seq: None,
                    mtp: mtp::State::default(),
                    has_mtp,
                    vision,
                    media_prefill: None,
                    media_specs: std::collections::HashMap::new(),
                    exclusive_draft_armed: false,
                    _pool_guard: pool_guard,
                    memory_plan,
                    max_context,
                    open_turns: std::collections::HashSet::new(),
                    active_scheduled_seqs: std::collections::HashSet::new(),
                    exclusive_turn: false,
                    wired: None,
                    prefix_states: prefix_state::States::with_user_open(open, user_open),
                    ssd_prefix_cells: paged::SsdPrefixCellStore::default(),
                    ssd_kv_no_publish_seqs: std::collections::HashSet::new(),
                    prefill_runs: std::collections::HashMap::new(),
                    disk: None,
                    telemetry: Arc::clone(&telemetry),
                    draft: None,
                    ssd_kv_plan,
                    ssd_kv_owner: None,
                    paged_restore_pending: false,
                    preserve_warm_paged_on_abort: false,
                    preserve_warm_ssd_on_abort: None,
                    turn_explicit_max_new_tokens: None,
                    max_lanes: planned_lanes,
                };
                let has_draft = draft.is_some();
                inner.set_draft(draft)?;
                let _ = inner.current_draft_fusion_fingerprint();
                if disk && has_paged_cache {
                    let identity = inner
                        .decoder
                        .weights
                        .checkpoint_identity()
                        .map(str::to_owned);
                    inner.open_prefix_disk(
                        &tier_options,
                        identity.as_deref(),
                        options.auxiliary_model_path.as_deref().map(Path::new),
                    );
                }
                let prefix_closer = inner.disk.as_ref().map(prefix_disk::Disk::closer);
                let state_tier = inner
                    .disk
                    .as_ref()
                    .map(prefix_disk::Disk::tier_handle)
                    .unwrap_or_default();
                if let Some(adapter) = inner.decoder.paged.as_ref() {
                    adapter
                        .layer_kv_pool()
                        .hold_resident()
                        .map_err(Error::from_reason)?;
                }
                let index_overlay_lead = inner.decoder.index_overlay_lead();
                let checkpoint_identity = inner
                    .decoder
                    .weights
                    .checkpoint_identity()
                    .map(str::to_owned);
                let wired_bytes = inner.wired_bytes();
                inner.wired = Some(crate::stream::WiredResidency::new(move || wired_bytes));
                let scheduler_state =
                    crate::engine::hybrid_scheduler::HybridSchedulerState::new(inner)?;
                let live_pool = scheduler_state.live_pool_snapshot();
                Ok((
                    scheduler_state,
                    (
                        config,
                        assets,
                        has_mtp,
                        mtp_banks_resident,
                        has_draft,
                        has_paged_cache,
                        context_limits,
                        residency,
                        live,
                        lookup,
                        supports_images,
                        telemetry,
                        prefix_closer,
                        state_tier,
                        live_pool,
                        planned_lanes,
                        index_overlay_lead,
                        checkpoint_identity,
                    ),
                ))
            },
            |state, receiver| state.drive(receiver),
        );
        let (
            config,
            assets_path,
            has_mtp,
            mtp_banks_resident,
            has_draft,
            has_paged_cache,
            context_limits,
            residency,
            live,
            lookup,
            supports_images,
            prefix,
            prefix_closer,
            state_tier,
            live_pool,
            max_lanes,
            index_overlay_lead,
            checkpoint_identity,
        ) = match ready.await {
            Ok(Ok(init)) => init,
            Ok(Err(error)) => {
                if let Some(dir) = leased_assets
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .take()
                {
                    crate::utils::gguf::native_gguf_unlease_in_use(&dir);
                }
                return Err(error);
            }
            Err(e) => {
                if let Some(dir) = leased_assets
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .take()
                {
                    crate::utils::gguf::native_gguf_unlease_in_use(&dir);
                }
                return Err(Error::from_reason(e.to_string()));
            }
        };
        // The closer and the disk wake the model thread through a weak
        // sender: they never keep it alive.
        if let (Some(sender), Some(closer)) = (
            thread.cmd_sender(),
            prefix_closer.as_ref().and_then(std::sync::Weak::upgrade),
        ) {
            let sender = sender.downgrade();
            closer.set_wake(Arc::new(move || {
                if let Some(sender) = sender.upgrade() {
                    let _ = sender.send(ModelCommand::MemoryControl);
                }
            }));
        }
        Ok(Self {
            thread,
            config,
            assets_path,
            has_mtp,
            mtp_banks_resident,
            has_draft,
            has_paged_cache,
            context_limits,
            residency,
            live,
            lookup,
            supports_images,
            prefix,
            prefix_closer,
            state_tier,
            live_pool,
            max_lanes,
            index_overlay_lead,
            checkpoint_identity,
        })
    }
    /// Closes the stored states' SSD cache at a clean stop: on a persistent
    /// cache it asks the model thread to write the waiting states, the
    /// newest first, then drains every copy, until `deadlineMs`
    /// (milliseconds on `Date.now()`'s clock, so models closed in turn share
    /// one deadline); a temporary cache is removed. The model thread gets
    /// all of the time but the last second (at most half of it): a turn in
    /// flight that holds it longer leaves its waiting states unwritten,
    /// while the copies already queued still land. The cache takes no write
    /// and removes nothing afterwards. Resolves true only when no state was
    /// left waiting and every copy and write landed by the deadline; true
    /// without a cache, or after `dispose`, which closed it. A call while
    /// another close runs gets that close's outcome.
    #[napi]
    pub async fn close_cache(&self, deadline_ms: f64) -> Result<bool> {
        let Some(closer) = self
            .prefix_closer
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
        else {
            return Ok(true);
        };
        let deadline = crate::models::qwen3_5::dflash2_state::disk::instant_at(deadline_ms);
        napi::bindgen_prelude::spawn_blocking(move || closer.close(deadline))
            .await
            .map_err(|error| Error::from_reason(format!("Qwen4Exp closeCache: {error}")))
    }
    /// The stored states' SSD cache: `'persistent'` or `'temp'` while it is
    /// open, `'off'` without one, after `closeCache`, and once a write failed
    /// for anything but room (it takes no write after).
    #[napi(ts_return_type = "'persistent' | 'temp' | 'off'")]
    pub fn state_tier_mode(&self) -> String {
        match self.prefix.mode(&self.state_tier) {
            1 => "persistent",
            2 => "temp",
            _ => "off",
        }
        .to_string()
    }
    /// The directory name of the stored states' open persistent SSD cache
    /// under its cache root, read from the cache itself; null without one,
    /// for a temporary cache, and after `closeCache` or `dispose`.
    #[napi]
    pub fn state_tier_namespace(&self) -> Option<String> {
        self.state_tier.namespace()
    }
    /// Snapshot of this model's per-model SSD cold-cache counters while its
    /// state tier is open; returns the disabled all-zero default when off or
    /// closed.
    #[napi]
    pub fn cold_cache_stats(&self) -> crate::cold_tier::ColdCacheStatsJs {
        self.state_tier.cold_cache_stats()
    }
    /// Whether the validated checkpoint has a supported image tower.
    #[napi]
    pub fn supports_images(&self) -> bool {
        self.supports_images
    }
    /// Plan the expanded prompt using the same processor and limits as prefill.
    #[napi]
    pub async fn expanded_prompt_token_count(
        &self,
        prompt_tokens: Uint32Array,
        messages: Vec<ChatMessage>,
    ) -> Result<u32> {
        crate::vision::qwen::prompt::expanded_prompt_token_count(
            self.supports_images
                .then(|| Arc::new(media::image_processor())),
            2,
            prompt_tokens,
            messages,
            Some(media::IMAGE_LIMITS),
        )
        .await
    }
    #[napi]
    pub fn residency_info(&self) -> Qwen4ExpResidencyInfo {
        use std::sync::atomic::Ordering;
        let (lookups, misses) = (self.lookup.lookups(), self.lookup.misses());
        let live = &self.live;
        let fallback = live.fallback();
        Qwen4ExpResidencyInfo {
            weight_budget_bytes: live.weight_budget.load(Ordering::Acquire) as f64,
            hot_weight_bytes: self.residency.hot_bytes as f64,
            prefill_chunk_tokens: live.prefill_chunk_tokens.load(Ordering::Acquire) as u32,
            available_memory_bytes: self.residency.available_bytes.map(|n| n as f64),
            physical_memory_bytes: self.residency.physical_bytes.map(|n| n as f64),
            resident_bank_bytes: self
                .residency
                .resident_bank_bytes
                .load(std::sync::atomic::Ordering::Relaxed) as f64,
            partial_expert_slots: live.partial_expert_slots.load(Ordering::Acquire) as u32,
            direct: live.direct.load(Ordering::Acquire),
            direct_bytes: live.direct_bytes.load(Ordering::Acquire) as f64,
            direct_layers: live.direct_layers.load(Ordering::Acquire) as u32,
            direct_filled_layers: live.direct_filled_layers.load(Ordering::Acquire) as u32,
            direct_fill_in_progress: live.direct_fill_in_progress.load(Ordering::Acquire),
            bank_budget_bytes: live.bank_budget.load(Ordering::Acquire) as f64,
            live_non_reclaimable_bytes: live.live_non_reclaimable.load(Ordering::Acquire) as f64,
            host_wired_bytes: live.host_wired.load(Ordering::Acquire) as f64,
            host_compressor_bytes: live.host_compressor.load(Ordering::Acquire) as f64,
            host_anonymous_bytes: live.host_anonymous.load(Ordering::Acquire) as f64,
            host_purgeable_bytes: live.host_purgeable.load(Ordering::Acquire) as f64,
            anonymous_need_bytes: live.anonymous_need.load(Ordering::Acquire) as f64,
            self_mlx_bytes: live.self_mlx_bytes.load(Ordering::Acquire) as f64,
            residency_promotions: live.promotions.load(Ordering::Acquire) as f64,
            residency_promotion_refusals: live.promotion_refusals.load(Ordering::Acquire) as f64,
            draft_one_row_cycles: live.draft_one_row_cycles.load(Ordering::Acquire) as f64,
            lane_steps: live.lane_steps.load(Ordering::Acquire) as f64,
            tree_solo_cycles: live.tree_solo_cycles.load(Ordering::Relaxed) as f64,
            tree_solo_nodes: live.tree_solo_nodes.load(Ordering::Relaxed) as f64,
            tree_solo_propose_micros: live.tree_solo_propose_micros.load(Ordering::Relaxed) as f64,
            tree_solo_verify_micros: live.tree_solo_verify_micros.load(Ordering::Relaxed) as f64,
            tree_solo_verify_forward_micros: live
                .tree_solo_verify_forward_micros
                .load(Ordering::Relaxed) as f64,
            tree_solo_verify_eval_micros: live.tree_solo_verify_eval_micros.load(Ordering::Relaxed)
                as f64,
            tree_solo_commit_micros: live.tree_solo_commit_micros.load(Ordering::Relaxed) as f64,
            tree_multi_cycles: live.tree_multi_cycles.load(Ordering::Relaxed) as f64,
            tree_multi_lanes: live.tree_multi_lanes.load(Ordering::Relaxed) as f64,
            tree_multi_nodes: live.tree_multi_nodes.load(Ordering::Relaxed) as f64,
            tree_multi_propose_micros: live.tree_multi_propose_micros.load(Ordering::Relaxed)
                as f64,
            tree_multi_verify_micros: live.tree_multi_verify_micros.load(Ordering::Relaxed) as f64,
            tree_multi_commit_micros: live.tree_multi_commit_micros.load(Ordering::Relaxed) as f64,
            tree_multi_accepted: live.tree_multi_accepted.load(Ordering::Relaxed) as f64,
            tree_commit_wait_calls: live.tree_commit_wait_calls.load(Ordering::Relaxed) as f64,
            tree_commit_wait_micros: live.tree_commit_wait_micros.load(Ordering::Relaxed) as f64,
            tree_ple_calls: live.tree_ple_calls.load(Ordering::Relaxed) as f64,
            tree_ple_micros: live.tree_ple_micros.load(Ordering::Relaxed) as f64,
            tree_multi2_cycles: live.tree_multi2_cycles.load(Ordering::Relaxed) as f64,
            tree_multi2_nodes: live.tree_multi2_nodes.load(Ordering::Relaxed) as f64,
            tree_multi2_verify_micros: live.tree_multi2_verify_micros.load(Ordering::Relaxed)
                as f64,
            tree_multi2_accepted: live.tree_multi2_accepted.load(Ordering::Relaxed) as f64,
            tree_multi3_cycles: live.tree_multi3_cycles.load(Ordering::Relaxed) as f64,
            tree_multi3_nodes: live.tree_multi3_nodes.load(Ordering::Relaxed) as f64,
            tree_multi3_verify_micros: live.tree_multi3_verify_micros.load(Ordering::Relaxed)
                as f64,
            tree_multi3_accepted: live.tree_multi3_accepted.load(Ordering::Relaxed) as f64,
            tree_multi4_cycles: live.tree_multi4_cycles.load(Ordering::Relaxed) as f64,
            tree_multi4_nodes: live.tree_multi4_nodes.load(Ordering::Relaxed) as f64,
            tree_multi4_verify_micros: live.tree_multi4_verify_micros.load(Ordering::Relaxed)
                as f64,
            tree_multi4_accepted: live.tree_multi4_accepted.load(Ordering::Relaxed) as f64,
            tree_multi_wide_cycles: live.tree_multi_wide_cycles.load(Ordering::Relaxed) as f64,
            tree_multi_wide_nodes: live.tree_multi_wide_nodes.load(Ordering::Relaxed) as f64,
            tree_multi_wide_verify_micros: live
                .tree_multi_wide_verify_micros
                .load(Ordering::Relaxed) as f64,
            tree_multi_wide_accepted: live.tree_multi_wide_accepted.load(Ordering::Relaxed) as f64,
            tree_multi_verify_forward_micros: live
                .tree_multi_verify_forward_micros
                .load(Ordering::Relaxed) as f64,
            tree_multi_verify_eval_micros: live
                .tree_multi_verify_eval_micros
                .load(Ordering::Relaxed) as f64,
            prefix_cache_evicted_blocks: live.prefix_cache_evicted_blocks.load(Ordering::Relaxed)
                as f64,
            residency: live.residency().as_str().to_owned(),
            expert_count: self.config.num_experts as u32,
            fallback_reason: fallback.as_ref().map(ToString::to_string),
            decoded_row_lookups: lookups as f64,
            decoded_row_misses: misses as f64,
            decoded_row_hit_rate: if lookups == 0 {
                0.0
            } else {
                1.0 - misses as f64 / lookups as f64
            },
            prefetched_rows: self.lookup.prefetched() as f64,
            late_rows: self.lookup.late() as f64,
            decoded_row_evictions: self.lookup.evicted_rows() as f64,
            decoded_row_evicted_bytes: self.lookup.evicted_row_bytes() as f64,
            slot_hits: live.slot_hits.load(Ordering::Relaxed) as f64,
            slot_misses: live.slot_misses.load(Ordering::Relaxed) as f64,
            checkpoint_bytes_read: live.bytes_read.load(Ordering::Relaxed) as f64,
            route_replays: live.route_replays.load(Ordering::Relaxed) as f64,
            route_tries: live.route_tries.load(Ordering::Relaxed) as f64,
            route_miss_tokens: live.route_miss_tokens.load(Ordering::Relaxed) as f64,
            replayed_layers: live.replayed_layers.load(Ordering::Relaxed) as f64,
            host_tail_layers: live.host_tail_layers.load(Ordering::Relaxed) as f64,
            route_guard_trips: live.route_guard_trips.load(Ordering::Relaxed) as f64,
            fill_calls: live.fill_calls.load(Ordering::Relaxed) as f64,
            fill_micros: live.fill_micros.load(Ordering::Relaxed) as f64,
            fill_read_bytes: live.fill_read_bytes.load(Ordering::Relaxed) as f64,
            prefill_fill_calls: live.prefill_fill_calls.load(Ordering::Relaxed) as f64,
            prefill_fill_micros: live.prefill_fill_micros.load(Ordering::Relaxed) as f64,
            prefill_fill_read_bytes: live.prefill_fill_read_bytes.load(Ordering::Relaxed) as f64,
            prefill_slot_misses: live.prefill_slot_misses.load(Ordering::Relaxed) as f64,
            prefill_checkpoint_bytes_read: live.prefill_bytes_read.load(Ordering::Relaxed) as f64,
            prefill_route_replays: live.prefill_route_replays.load(Ordering::Relaxed) as f64,
            group_passes: live.group_passes.load(Ordering::Relaxed) as f64,
            group_windows: live.group_windows.load(Ordering::Relaxed) as f64,
            prefix_states: self.prefix.states.load(Ordering::Relaxed) as f64,
            prefix_state_bytes: self.prefix.state_bytes.load(Ordering::Relaxed) as f64,
            prefix_disk_enabled: self.prefix.mode(&self.state_tier) != 0,
            prefix_disk_waiting: self.prefix.waiting.load(Ordering::Relaxed) as f64,
            prefix_disk_durable: self.prefix.durable.load(Ordering::Relaxed) as f64,
            prefix_disk_unneeded: self.prefix.unneeded.load(Ordering::Relaxed) as f64,
            prefix_disk_refused: self.prefix.refused.load(Ordering::Relaxed) as f64,
            prefix_disk_restored: self.prefix.disk_restored.load(Ordering::Relaxed) as f64,
            prefix_disk_adopted: self.prefix.adopted.load(Ordering::Relaxed) as f64,
            prefix_disk_dropped_chain: self.prefix.dropped_chain.load(Ordering::Relaxed) as f64,
            prefix_disk_owed_blocks: self.prefix.owed.load(Ordering::Relaxed) as f64,
            prefix_disk_state_bytes_written: self.prefix.state_bytes_written.load(Ordering::Relaxed)
                as f64,
            ..Default::default()
        }
        .with_prefix_counters(&self.prefix.counters())
    }
    #[napi]
    pub fn model_assets_path(&self) -> String {
        self.assets_path.clone()
    }
    /// The MTP head or a DFlash2 draft is attached: a turn that asks for
    /// speculation (`enableMtp`) can run its cycle.
    #[napi]
    pub fn has_mtp_weights(&self) -> bool {
        self.has_mtp || self.has_draft
    }
    /// Auto-enable speculation only when a DFlash2 draft model is attached.
    /// Native / inline MTP (`blk.40`) remains opt-in via `enableMtp: true` so
    /// non-DFlash2 loads stay at peak AR throughput and preserve full
    /// multimodal (`MediaCapabilities::IMAGES`) capability.
    #[napi]
    pub fn mtp_auto_enabled(&self) -> bool {
        Self::should_auto_enable_mtp(self.has_draft, self.has_mtp, self.mtp_banks_resident)
    }
    #[napi]
    pub fn has_block_paged_cache(&self) -> bool {
        self.has_paged_cache
    }
    /// Lock-free point-in-time snapshot of the paged KV pool's block counts.
    /// Never queues a scheduler barrier or blocks on the model thread.
    #[napi]
    pub fn live_pool_stats(&self) -> Option<crate::engine::hybrid_scheduler::LivePoolStats> {
        self.live_pool.read()
    }
    #[napi]
    pub fn max_concurrent_sequences(&self) -> u32 {
        if self.has_paged_cache {
            scheduler_capacity_for(self.max_lanes)
        } else {
            1
        }
    }
    #[napi]
    pub fn context_limits(&self) -> Qwen4ExpContextLimits {
        self.context_limits.clone()
    }
    #[napi]
    pub fn get_config(&self) -> Result<serde_json::Value> {
        serde_json::to_value(&self.config).map_err(|e| Error::from_reason(e.to_string()))
    }
}
crate::models::chat_napi::chat_napi_surface! {
    class: Qwen4ExpModel,
    thread_cmd: crate::engine::model_command::ModelCommand,
    thread: direct,
    image_guard: none,
    ts_stream_start: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue_tool: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
}

impl Qwen4ExpModel {
    pub fn should_auto_enable_mtp(
        has_draft: bool,
        _has_mtp: bool,
        _mtp_banks_resident: bool,
    ) -> bool {
        has_draft
    }
}

pub fn scheduler_capacity_for(physical_capacity: usize) -> u32 {
    if crate::engine::hybrid_scheduler::HybridSchedulerState::<Inner>::force_serial() {
        1
    } else {
        crate::engine::hybrid_scheduler::scheduler_max_num_seqs_for(
            physical_capacity.clamp(1, MAX_LANES),
        ) as u32
    }
}

pub fn scheduler_capacity() -> u32 {
    scheduler_capacity_for(host_lane_ceiling())
}
