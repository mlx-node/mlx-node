use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_paged_attn::CacheRecency;
use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::array::{DType, MxArray};
use crate::cache_limit::{CacheLimitGuard, PoolCacheLimitGuard};
use crate::disk_tier::{DiskTierOptions, TierHandle, resolve_persist};
use crate::engine::ThinkingPolicy;
use crate::engine::backend::{
    ChatBackend, ChunkSink, DecodeStep, DefaultStreamEmitter, FinalizeArgs, PagedBackend,
    PagedPrefix, ResetScope, SaveStateArgs, StreamEmitter, TurnOutput, TurnSetup,
    TurnTokenObserver, WholeTurnArgs,
};
use crate::engine::governor::governor::ModelGuard;
use crate::engine::memory_plan::MemoryPlan;
use crate::engine::model_command::{FamilyCommand, ModelCommand};
use crate::engine::paged_epilogue::{
    FinalTokenPolicy, reconcile_paged_surplus, save_paged_token_history,
};
use crate::engine::paged_stepper::{EvalPolicy, PagedStepModel, PagedStepper};
use crate::engine::params::ChatParams;
use crate::engine::plan::{
    ExecutionPlan, MediaPlan, PagedAttentionPlan, SpeculativeKind, SpeculativePlan,
};
use crate::engine::scheduler::DEFAULT_DECODE_SHARE;
use crate::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
use crate::model_thread::{ModelThread, ResponseTx};
use crate::models::forward as fwd;
use crate::models::gemma4::dspark::DsparkTap;
use crate::models::quantized_linear::LinearProj;
use crate::models::qwen3_5::dflash2::DFlash2Model;
use crate::models::qwen3_5::draft_context::DraftContextWindow;
use crate::nn::{Embedding, RMSNorm, rms_norm_unscaled};
use crate::stream::{Stream, WiredResidency};
use crate::tokenizer::Qwen3Tokenizer;
use crate::tools::ToolCallResult;
use crate::transformer::paged_kv_cache_adapter::{ColdTierContext, SeqId};
use crate::transformer::{
    Activations, HybridKVCacheCoordinator, HybridLayerCache, KvFormat, LayerKVCacheRoute,
    PagedWindowSlot,
};

use super::attention::PrefillChunkScopeGuard;
use super::config::{LayerKind, MuseGlimmerConfig};
use super::decoder_layer::{MuseGlimmerDecoderLayer, MusePendingPostFfn};
use super::dflash::DFlashModel;
use super::dflash2::MuseDflash2Context;
use super::output_parser::{ParsedToolCall, ResponseTemplate};
use super::state_disk::{
    BoundaryDraftWindow, CaptureOptions, MuseStateStore, PackedDraftWindow,
    checkpoint_interval_tokens,
};
use super::stream_guard::{GuardOutcome, StreamGuard};

#[path = "scheduler.rs"]
mod scheduler;
pub(crate) use scheduler::MuseSchedulerState;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use scheduler::{
    Dflash2PrefillSlicePlan, ForcePrefillPrevBarrierEvalGuard, MuseOwnerState, MusePrefillRun,
    SeqCaptureBoundaries, compute_dflash2_prefill_slice_plan, contended_cuda_subslice_tokens,
    contended_metal_subslice_tokens, contended_metal_window_layers, contended_window_known_heavy,
    force_prefill_prev_barrier_eval_for_test, planned_muse_prefill_breaks,
    planned_muse_prefill_breaks_with_structural, prefill_sub_boundaries_with_extra,
    scaled_contended_window_ms,
};
#[cfg(not(feature = "test-hooks"))]
#[allow(unused_imports)]
pub(crate) use scheduler::{
    Dflash2PrefillSlicePlan, MuseOwnerState, MusePrefillRun, SeqCaptureBoundaries,
    compute_dflash2_prefill_slice_plan, contended_cuda_subslice_tokens,
    contended_metal_subslice_tokens, contended_metal_window_layers, contended_window_known_heavy,
    planned_muse_prefill_breaks, planned_muse_prefill_breaks_with_structural,
    prefill_sub_boundaries_with_extra, scaled_contended_window_ms,
};
#[cfg(not(feature = "test-hooks"))]
#[path = "scheduled_dflash.rs"]
pub(crate) mod scheduled_dflash;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[path = "scheduled_dflash.rs"]
pub mod scheduled_dflash;

/// Legacy prefill chunk constant retained for tiny test fixtures; production
/// loads use [`super::memory::default_prefill_chunk_rows`] (`2048` Metal / `4096` CUDA).
#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
pub(super) const PREFILL_STEP_SIZE: i64 = 512;

static MUSE_MODEL_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_muse_model_id() -> u64 {
    // Distinct high namespace bit prevents collisions with other model families
    // registered in the process-wide memory Governor.
    0x4D47_0000_0000_0000u64 | MUSE_MODEL_ID_COUNTER.fetch_add(1, Ordering::Relaxed)
}

#[cfg(not(feature = "test-hooks"))]
fn resolve_dflash_schedule(
    requested_depth: Option<i32>,
    requested_adaptive: Option<bool>,
    block_size: usize,
) -> (usize, bool) {
    resolve_dflash_schedule_inner(requested_depth, requested_adaptive, block_size)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_dflash_schedule(
    requested_depth: Option<i32>,
    requested_adaptive: Option<bool>,
    block_size: usize,
) -> (usize, bool) {
    resolve_dflash_schedule_inner(requested_depth, requested_adaptive, block_size)
}

fn resolve_dflash_schedule_inner(
    requested_depth: Option<i32>,
    requested_adaptive: Option<bool>,
    block_size: usize,
) -> (usize, bool) {
    let depth = requested_depth
        .map(|value| (value.max(1) as usize).min(block_size))
        .unwrap_or(block_size);
    let adaptive = requested_adaptive.unwrap_or(requested_depth.is_none());
    (depth, adaptive)
}

/// Optional load-time configuration for [`MuseGlimmerModel::load`].
#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct MuseGlimmerLoadOptions {
    /// Explicit speculative drafter checkpoint path (DFlash2 directory).
    /// Strict: fails on load/validation error; pass `"none"` / `"off"` / `""` to disable all drafts.
    pub draft_model_path: Option<String>,
    /// Auto-discovered external DFlash2 companion candidate path tried with soft fallback when
    /// `draft_model_path` is unset and `auto_load_draft != Some(false)`.
    pub auto_draft_model_path: Option<String>,
    /// Auto-discover a colocated/sibling DFlash2 or GGUF companion drafter when `draft_model_path`
    /// is unset (default `true`).
    pub auto_load_draft: Option<bool>,
    /// Group 0 (Global full-attention) KV cache format: `'bf16'` (default) or `'int8'` (opt-in on GPU paged).
    #[napi(ts_type = "'int8' | 'bf16' | undefined")]
    pub kv_format: Option<String>,
    /// GPU/host memory budget ceiling in bytes (`--max-memory`).
    #[napi(ts_type = "number | undefined")]
    pub max_memory_bytes: Option<i64>,
    /// Maximum context token limit (`--max-context`).
    #[napi(ts_type = "number | undefined")]
    pub max_context_tokens: Option<i64>,
    /// Decode time owed per unit of prefill time while other requests generate (`--decode-share`).
    pub decode_share: Option<f64>,
    /// Paged attention activation mode (`--activations`): `'auto'` or `'bf16'`.
    #[napi(ts_type = "'auto' | 'bf16' | undefined")]
    pub activations: Option<String>,
    /// SSD StateDisk quota (`--max-cache-disk`): `'auto'`, a byte count, or `'0'` (off).
    pub cache_disk: Option<String>,
    /// Root directory for persistent StateDisk cache (`--cache-dir`); requires `persistPagedCache`.
    pub cache_dir: Option<String>,
    /// Keep the SSD StateDisk cache across restarts (`--no-persist-cache` / `MLX_PERSIST_PAGED_CACHE`).
    pub persist_paged_cache: Option<bool>,
}

impl MuseGlimmerLoadOptions {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn disk_tier(&self, label: &str) -> Result<DiskTierOptions> {
        self.disk_tier_inner(label)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disk_tier(&self, label: &str) -> Result<DiskTierOptions> {
        self.disk_tier_inner(label)
    }

    fn disk_tier_inner(&self, label: &str) -> Result<DiskTierOptions> {
        let env = std::env::var(crate::cold_tier::PERSIST_PAGED_CACHE_ENV).ok();
        self.disk_tier_with_env(label, env.as_deref())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn disk_tier_with_env(
        &self,
        label: &str,
        env_value: Option<&str>,
    ) -> Result<DiskTierOptions> {
        self.disk_tier_with_env_inner(label, env_value)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disk_tier_with_env(
        &self,
        label: &str,
        env_value: Option<&str>,
    ) -> Result<DiskTierOptions> {
        self.disk_tier_with_env_inner(label, env_value)
    }

    fn disk_tier_with_env_inner(
        &self,
        label: &str,
        env_value: Option<&str>,
    ) -> Result<DiskTierOptions> {
        DiskTierOptions::from_load(
            self.cache_disk.as_deref(),
            resolve_persist(self.persist_paged_cache, env_value),
            self.cache_dir.clone(),
        )
        .map_err(|message| Error::from_reason(format!("{label} load: {message}")))
    }
}

/// Trained and physically available active-context limits for one loaded
/// Muse-Glimmer model.
#[napi(object)]
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerContextLimits {
    pub trained_window_tokens: u32,
    pub effective_window_tokens: u32,
    pub paged_block_capacity: u32,
    pub paged_block_size: u32,
    pub rest_of_window_output_budget: bool,
    pub omitted_budget_is_rest_of_window: bool,
    #[napi(ts_type = "'int8' | 'bf16'")]
    pub kv_format: String,
    #[napi(ts_type = "'int8' | 'bf16'")]
    pub attention_queries: String,
    pub governor_model_id: Option<f64>,
}

impl MuseGlimmerContextLimits {
    #[cfg(not(feature = "test-hooks"))]
    fn from_parts(
        trained_window_tokens: u32,
        paged: Option<(u32, u32, u32)>,
        override_cap: Option<u32>,
    ) -> Self {
        Self::from_parts_inner(trained_window_tokens, paged, override_cap)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_parts(
        trained_window_tokens: u32,
        paged: Option<(u32, u32, u32)>,
        override_cap: Option<u32>,
    ) -> Self {
        Self::from_parts_inner(trained_window_tokens, paged, override_cap)
    }

    fn from_parts_inner(
        trained_window_tokens: u32,
        paged: Option<(u32, u32, u32)>,
        override_cap: Option<u32>,
    ) -> Self {
        let Some((paged_window_tokens, paged_block_capacity, paged_block_size)) = paged else {
            return Self {
                trained_window_tokens,
                effective_window_tokens: trained_window_tokens,
                paged_block_capacity: 0,
                paged_block_size: 0,
                rest_of_window_output_budget: true,
                omitted_budget_is_rest_of_window: false,
                kv_format: KvFormat::Bf16.as_str().to_string(),
                attention_queries: "bf16".to_string(),
                governor_model_id: None,
            };
        };
        Self {
            trained_window_tokens,
            effective_window_tokens: crate::engine::hybrid_scheduler::scheduled_turn_context(
                trained_window_tokens,
                paged_window_tokens,
                override_cap,
            ),
            paged_block_capacity,
            paged_block_size,
            rest_of_window_output_budget: true,
            omitted_budget_is_rest_of_window: false,
            kv_format: KvFormat::Bf16.as_str().to_string(),
            attention_queries: "bf16".to_string(),
            governor_model_id: None,
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_plan_parts(
        trained_window_tokens: u32,
        effective_window_tokens: u32,
        paged_block_capacity: u32,
        paged_block_size: u32,
        memory_window: bool,
        kv_format: KvFormat,
        int8_queries: bool,
        governor_model_id: Option<u64>,
    ) -> Self {
        Self::from_plan_parts_inner(
            trained_window_tokens,
            effective_window_tokens,
            paged_block_capacity,
            paged_block_size,
            memory_window,
            kv_format,
            int8_queries,
            governor_model_id,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_plan_parts(
        trained_window_tokens: u32,
        effective_window_tokens: u32,
        paged_block_capacity: u32,
        paged_block_size: u32,
        memory_window: bool,
        kv_format: KvFormat,
        int8_queries: bool,
        governor_model_id: Option<u64>,
    ) -> Self {
        Self::from_plan_parts_inner(
            trained_window_tokens,
            effective_window_tokens,
            paged_block_capacity,
            paged_block_size,
            memory_window,
            kv_format,
            int8_queries,
            governor_model_id,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_plan_parts_inner(
        trained_window_tokens: u32,
        effective_window_tokens: u32,
        paged_block_capacity: u32,
        paged_block_size: u32,
        memory_window: bool,
        kv_format: KvFormat,
        int8_queries: bool,
        governor_model_id: Option<u64>,
    ) -> Self {
        Self {
            trained_window_tokens,
            effective_window_tokens,
            paged_block_capacity,
            paged_block_size,
            rest_of_window_output_budget: true,
            omitted_budget_is_rest_of_window: memory_window,
            kv_format: kv_format.as_str().to_string(),
            attention_queries: if int8_queries { "int8" } else { "bf16" }.to_string(),
            governor_model_id: governor_model_id.map(|id| id as f64),
        }
    }

    pub(crate) fn from_inner(inner: &MuseGlimmerInner) -> Self {
        let trained =
            u32::try_from(inner.config.text_config.max_position_embeddings).unwrap_or(u32::MAX);
        if let Some(runtime) = inner.paged.as_ref() {
            let adapter = runtime.coordinator.full_adapter();
            let int8_queries = adapter.int8_queries_active();
            if let Some(plan) = inner.memory_plan.as_ref()
                && let Some(pool) = plan.pool.as_ref()
            {
                let effective = inner.effective_context_limit();
                let effective = crate::engine::hybrid_scheduler::scheduled_turn_context(
                    trained,
                    effective,
                    crate::engine::hybrid_scheduler::scheduler_per_seq_context_override(),
                );
                return Self::from_plan_parts(
                    trained,
                    effective,
                    pool.max_blocks,
                    adapter.block_size(),
                    inner.memory_registration.is_some(),
                    inner.kv_format,
                    int8_queries,
                    inner.memory_registration.as_ref().map(ModelGuard::model_id),
                );
            }
            let mut limits = Self::from_parts(
                trained,
                Some((
                    adapter.max_capacity_tokens(),
                    adapter.block_capacity(),
                    adapter.block_size(),
                )),
                crate::engine::hybrid_scheduler::scheduler_per_seq_context_override(),
            );
            limits.kv_format = inner.kv_format.as_str().to_string();
            limits.attention_queries = if int8_queries { "int8" } else { "bf16" }.to_string();
            limits.omitted_budget_is_rest_of_window = inner.memory_registration.is_some();
            limits.governor_model_id = inner
                .memory_registration
                .as_ref()
                .map(|g| g.model_id() as f64);
            return limits;
        }
        Self::from_plan_parts(
            trained,
            inner.max_context.map_or(trained, |req| req.min(trained)),
            0,
            super::memory::MUSE_PAGED_BLOCK_SIZE,
            false,
            inner.kv_format,
            false,
            None,
        )
    }
}

/// Family-specific commands routed to Muse-Glimmer's dedicated model thread.
pub enum MuseFamilyCommand {
    /// Flush waiting ordinary states (if persistent) and close the SSD StateDisk cache by
    /// `deadline_ms` (Unix epoch milliseconds on `Date.now()`'s clock).
    CloseCache {
        deadline_ms: f64,
        reply: ResponseTx<bool>,
    },
}

impl FamilyCommand<MuseGlimmerInner> for MuseFamilyCommand {
    fn execute(self, inner: &mut MuseGlimmerInner) {
        match self {
            MuseFamilyCommand::CloseCache { deadline_ms, reply } => {
                let ok =
                    inner.close_state_disk(crate::disk_tier::state_disk::instant_at(deadline_ms));
                let _ = reply.send(Ok(ok));
            }
        }
    }
}

pub(crate) type MuseGlimmerCmd = ModelCommand<MuseFamilyCommand>;

use crate::disk_tier::sliding_cold::{
    GroupedSlidingColdCheckpoint, PreparedSlidingPrefix, build_sliding_cold_tier_context,
    capture_grouped_sliding_cold_sidecar, cold_rung_candidates, prepare_grouped_sliding_prefix,
    remember_grouped_sliding_cold_checkpoints,
};

mod inner_vis {
    use super::*;

    /// Restored DFlash2 context window metadata handed from prefix restoration to
    /// `begin_scheduled_dflash` so Turn 2+ and prefix hits continue speculating.
    pub struct RestoredDraftContext {
        pub depth: u32,
        pub suffix_len: usize,
        pub window: Option<PackedDraftWindow>,
    }

    pub struct MusePagedRuntime {
        pub coordinator: HybridKVCacheCoordinator,
        pub routes: Vec<LayerKVCacheRoute>,
        pub(crate) prefill_windows: Vec<PagedWindowSlot>,
        pub(crate) decode_windows: Vec<PagedWindowSlot>,
        pub(crate) state_store: MuseStateStore,
        pub(crate) prefill_chunk_size: usize,
        pub(crate) draft_windows: HashMap<SeqId, DraftContextWindow>,
        pub(crate) block_boundary_draft_window: HashMap<SeqId, (u32, BoundaryDraftWindow)>,
        pub(crate) restored_draft_windows: HashMap<SeqId, RestoredDraftContext>,
        pub(crate) seq_reuse_cache: HashMap<SeqId, bool>,
        pub(crate) seq_cache_salt: HashMap<SeqId, u64>,
        pub(crate) seq_extra_capture_boundaries: HashMap<SeqId, SeqCaptureBoundaries>,
        pub(crate) active_scheduled_seqs: HashSet<SeqId>,
        pub(crate) exclusive_turn_active: bool,
        pub(crate) last_active_disk_tick: Option<Instant>,
        #[cfg(feature = "test-hooks")]
        pub(crate) state_hit_group0_attempts: u64,
    }

    /// Settle basis for one [`MuseGlimmerInner::run_paged_layer_loop`] call.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum MusePagedSettle {
        /// Settle at the write cursor — every recorded token is committed.
        Cursor,
        /// Settle at the COMMITTED frontier.
        Committed(u32),
    }

    /// Core runtime state owned by Muse-Glimmer's dedicated model thread.
    ///
    /// Field drop order is deliberate: `paged` and `pool_guards` drop BEFORE
    /// `memory_registration` unregisters from the global [`Governor`].
    pub struct MuseGlimmerInner {
        pub config: MuseGlimmerConfig,
        pub(crate) model_id: u64,
        pub(crate) embed_tokens: Embedding,
        pub(crate) layers: Vec<MuseGlimmerDecoderLayer>,
        pub(crate) final_norm: RMSNorm,
        /// Explicit output projection for untied checkpoints. Tied checkpoints
        /// project through `embed_tokens.as_linear()`.
        pub(crate) lm_head: Option<LinearProj>,
        pub caches: Vec<HybridLayerCache>,
        pub(crate) tokenizer: Option<Arc<Qwen3Tokenizer>>,
        pub(crate) response_template: Arc<ResponseTemplate>,
        pub cached_token_history: Vec<u32>,
        pub(crate) turn_cancel: Option<Arc<AtomicBool>>,
        pub(crate) gen_defaults: crate::engine::ModelGenerationDefaults,
        pub(crate) dflash: Option<DFlashModel>,
        pub(crate) dflash_turn_state: Option<super::super::dflash_decode::DFlashTurnState>,
        pub(crate) dflash_context: Option<super::super::dflash::DFlashContextCache>,
        pub(crate) dflash2: Option<DFlash2Model>,
        pub(crate) dflash2_identity: Option<Vec<u8>>,
        pub(crate) dflash2_turn_contexts: HashMap<SeqId, Box<MuseDflash2Context>>,
        pub(crate) scheduled_dflash_states: HashMap<SeqId, scheduled_dflash::ScheduledDFlashState>,
        pub(crate) scheduled_dflash_verify:
            Option<crate::engine::scheduled_verify::ScheduledVerifyBatch>,
        pub(crate) open_multi_lane_tree: Option<scheduled_dflash::MuseOpenMultiLaneTree>,
        pub(crate) prefetched_multi_lane_tree:
            Option<scheduled_dflash::MusePrefetchedMultiLaneTree>,
        pub(crate) cache_recency: Arc<CacheRecency>,
        pub paged: Option<MusePagedRuntime>,
        pub(crate) pool_guards: Vec<PoolCacheLimitGuard>,
        pub(crate) memory_plan: Option<MemoryPlan>,
        pub(crate) memory_registration: Option<ModelGuard<'static>>,
        pub(crate) wired: Option<Arc<WiredResidency>>,
        pub(crate) decode_share: f64,
        pub(crate) max_context: Option<u32>,
        pub(crate) activations: Activations,
        pub(crate) kv_format: KvFormat,
        pub(crate) disk_options: DiskTierOptions,
        pub(crate) weight_bytes_cached: u64,
        /// Opt-in singleton decode projection graphs (`MLX_MUSE_ROW_EXACT=1`);
        /// defaults to `false` to eliminate N× weight reads on Metal and CUDA.
        pub(crate) row_exact_decode_projections: bool,
        /// True when `config.text_config.output_multiplier` has been folded into
        /// `final_norm.weight` at load time (skipping runtime `mul_scalar` on
        /// every prefill and decode wave). Defaults to `false` for synthetic/test
        /// constructors so unit tests stay behavior-identical.
        pub(crate) output_multiplier_folded: bool,
        pub(crate) decode_tuning: crate::engine::decode_tuning::DecodeTuning,
        pub(crate) decode_timing: Option<Instant>,
        pub(crate) active_paged_seq: u32,
        pub(crate) active_flat_session: bool,
        pub(super) sliding_cold_checkpoints: HashMap<SeqId, VecDeque<GroupedSlidingColdCheckpoint>>,
        /// Sequences whose DFlash2 draft context ring was already flushed inside
        /// `append_committed_taps_batch` during the active `commit_scheduled_dflash`
        /// call (prevents double-flushing in `commit_scheduled_dflash_inner`).
        pub(crate) commit_flushed_dflash_seqs: HashSet<SeqId>,
        /// Active layer-pass prefill runs keyed by `SeqId` (`prefill_runs_in_passes = true`).
        pub(crate) prefill_runs: HashMap<SeqId, MusePrefillRun>,
        /// Last measured contended prefill layer-window `(ms, rows, layers)` carried
        /// across prefill units and turns so fresh [`MusePrefillRun`]s start with an
        /// accurate Window-0 pause estimate.
        pub(crate) last_contended_prefill_window: Option<(f64, usize, usize)>,
    }

    /// Muse paged decode state; wrapped by [`PagedStepper`] for `DecodeStep`.
    pub struct MusePagedDecode<'a> {
        pub(super) inner: &'a mut MuseGlimmerInner,
        pub(super) in_flight_lazy_step: bool,
        pub(super) pending_cache_error: Option<String>,
    }

    /// Prefix state resolved by `prime_prefix_state` / `prepare_scheduled_prefix`.
    pub struct MusePrefixState {
        pub(crate) effective_cached_prefix_len: usize,
        pub(crate) suffix_len: usize,
        pub(crate) cache_salt: u64,
        pub(crate) reuse_cache: bool,
        /// Where the reused prompt prefix came from:
        /// `"warm_live"`, `"ram_state"`, `"ssd_state"`, or `"none"`.
        pub(crate) match_source: &'static str,
    }

    /// Per-turn flat decode stepper for [`ChatBackend`].
    pub struct MuseGlimmerDecode<'a> {
        pub(super) inner: &'a mut MuseGlimmerInner,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use inner_vis::{
    MuseGlimmerDecode, MuseGlimmerInner, MusePagedDecode, MusePagedRuntime, MusePagedSettle,
    MusePrefixState, RestoredDraftContext,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use inner_vis::{
    MuseGlimmerDecode, MuseGlimmerInner, MusePagedDecode, MusePagedRuntime, MusePagedSettle,
    MusePrefixState, RestoredDraftContext,
};

impl Drop for MuseGlimmerInner {
    fn drop(&mut self) {
        let _ = self.close_state_disk(Instant::now() + Duration::from_secs(2));
    }
}

impl MusePagedRuntime {
    pub(crate) fn from_coordinator(
        coordinator: HybridKVCacheCoordinator,
        prefill_windows: Vec<PagedWindowSlot>,
        decode_windows: Vec<PagedWindowSlot>,
        prefill_chunk_size: usize,
        recency: Arc<CacheRecency>,
    ) -> Self {
        let block_size = coordinator.full_adapter().block_size().max(1);
        let routes = coordinator.routes().to_vec();
        Self {
            coordinator,
            routes,
            prefill_windows,
            decode_windows,
            state_store: MuseStateStore::new_ram_only(block_size, recency),
            prefill_chunk_size: prefill_chunk_size.max(1),
            draft_windows: HashMap::new(),
            block_boundary_draft_window: HashMap::new(),
            restored_draft_windows: HashMap::new(),
            seq_reuse_cache: HashMap::new(),
            seq_cache_salt: HashMap::new(),
            seq_extra_capture_boundaries: HashMap::new(),
            active_scheduled_seqs: HashSet::new(),
            exclusive_turn_active: false,
            last_active_disk_tick: None,
            #[cfg(feature = "test-hooks")]
            state_hit_group0_attempts: 0,
        }
    }

    /// True when this runtime uses Gen-2 [`MuseStateStore`] + StateDisk instead
    /// of the legacy `cold_sidecar` unit-test fixture path.
    pub(crate) fn uses_state_disk(&self) -> bool {
        self.state_store.geometry.is_some()
    }

    pub(crate) fn seq_reuse_cache(&self, seq_id: SeqId) -> bool {
        self.seq_reuse_cache.get(&seq_id).copied().unwrap_or(true)
    }

    pub(crate) fn live_seq_matches_cache_salt(&self, seq_id: SeqId, cache_salt: u64) -> bool {
        self.seq_cache_salt
            .get(&seq_id)
            .is_none_or(|&salt| salt == cache_salt)
    }

    pub(crate) fn invalidate_draft_window(&mut self, seq_id: SeqId) {
        self.draft_windows.remove(&seq_id);
        self.block_boundary_draft_window.remove(&seq_id);
        self.restored_draft_windows.remove(&seq_id);
    }

    pub(crate) fn draft_windows_bytes(&self) -> u64 {
        let live = self
            .draft_windows
            .values()
            .fold(0u64, |sum, w| sum.saturating_add(w.nbytes()));
        let boundary = self
            .block_boundary_draft_window
            .values()
            .fold(0u64, |sum, (_, w)| sum.saturating_add(w.device_bytes()));
        live.saturating_add(boundary)
    }

    pub(crate) fn release_sequence(&mut self, seq_id: SeqId) -> std::result::Result<u32, String> {
        self.state_store.end_seq_use(seq_id);
        self.state_store.clear_seq_checkpoint(seq_id);
        self.draft_windows.remove(&seq_id);
        self.block_boundary_draft_window.remove(&seq_id);
        self.restored_draft_windows.remove(&seq_id);
        self.seq_reuse_cache.remove(&seq_id);
        self.seq_cache_salt.remove(&seq_id);
        self.seq_extra_capture_boundaries.remove(&seq_id);
        self.active_scheduled_seqs.remove(&seq_id);
        self.coordinator.release_request_all(seq_id)
    }

    pub(crate) fn reset_sequence(&mut self, seq_id: SeqId) -> std::result::Result<(), String> {
        self.state_store.end_seq_use(seq_id);
        self.state_store.clear_seq_checkpoint(seq_id);
        self.draft_windows.remove(&seq_id);
        self.block_boundary_draft_window.remove(&seq_id);
        self.restored_draft_windows.remove(&seq_id);
        self.seq_extra_capture_boundaries.remove(&seq_id);
        self.coordinator.reset_scheduled_request(seq_id)
    }
}

impl PagedPrefix for MusePrefixState {
    fn effective_cached_prefix_len(&self) -> usize {
        self.effective_cached_prefix_len
    }

    fn suffix_len(&self) -> usize {
        self.suffix_len
    }

    fn prefix_match_source(&self) -> Option<&'static str> {
        Some(self.match_source)
    }
}

fn init_caches(config: &MuseGlimmerConfig) -> Vec<HybridLayerCache> {
    config
        .text_config
        .layer_kinds
        .iter()
        .map(|kind| match kind {
            LayerKind::Sliding => HybridLayerCache::new_sliding(
                i32::try_from(config.text_config.sliding_window).unwrap_or(i32::MAX),
            ),
            LayerKind::Full => HybridLayerCache::new_global(),
        })
        .collect()
}

fn lm_head_has_bias(lm_head: Option<&LinearProj>) -> bool {
    match lm_head {
        Some(LinearProj::Standard(lin)) => lin.bias_ref().is_some(),
        Some(LinearProj::Quantized(ql)) => ql.get_bias().is_some(),
        Some(LinearProj::SplashTiled64Q8(sq8)) => sq8.bias().is_some(),
        None => false,
    }
}

fn push_linear_proj_arrays(proj: &LinearProj, out: &mut Vec<MxArray>) {
    match proj {
        LinearProj::Standard(lin) => {
            out.push(lin.weight_ref().clone());
            if let Some(b) = lin.bias_ref() {
                out.push(b.clone());
            }
        }
        LinearProj::Quantized(ql) => {
            out.push(ql.get_weight().clone());
            out.push(ql.get_scales().clone());
            if let Some(b) = ql.get_biases() {
                out.push(b.clone());
            }
            if let Some(bias) = ql.get_bias() {
                out.push(bias.clone());
            }
            if let Some(os) = ql.outer_scale() {
                out.push(os.clone());
            }
            if let Some((seg_s, seg_e)) = ql.nvfp4_seg_scales_arrays() {
                out.push(seg_s.clone());
                out.push(seg_e.clone());
            }
        }
        LinearProj::SplashTiled64Q8(sq8) => {
            out.push(sq8.plane0().clone());
            out.push(sq8.meta().clone());
            if let Some(b) = sq8.bias() {
                out.push(b.clone());
            }
        }
    }
}

impl MuseGlimmerInner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_loaded(
        config: MuseGlimmerConfig,
        embed_tokens: Embedding,
        layers: Vec<MuseGlimmerDecoderLayer>,
        final_norm: RMSNorm,
        lm_head: Option<LinearProj>,
        tokenizer: Arc<Qwen3Tokenizer>,
        response_template: ResponseTemplate,
        gen_defaults: crate::engine::ModelGenerationDefaults,
        dflash: Option<DFlashModel>,
        paged: Option<MusePagedRuntime>,
    ) -> Self {
        let caches = init_caches(&config);
        Self {
            config,
            model_id: next_muse_model_id(),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            caches,
            tokenizer: Some(tokenizer),
            response_template: Arc::new(response_template),
            cached_token_history: Vec::new(),
            turn_cancel: None,
            gen_defaults,
            dflash,
            dflash_turn_state: None,
            dflash_context: None,
            dflash2: None,
            dflash2_identity: None,
            dflash2_turn_contexts: HashMap::new(),
            scheduled_dflash_states: HashMap::new(),
            scheduled_dflash_verify: None,
            open_multi_lane_tree: None,
            prefetched_multi_lane_tree: None,
            cache_recency: Arc::new(CacheRecency::new()),
            paged,
            pool_guards: Vec::new(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            decode_share: DEFAULT_DECODE_SHARE,
            max_context: None,
            activations: Activations::Auto,
            kv_format: KvFormat::Bf16,
            disk_options: DiskTierOptions::default(),
            weight_bytes_cached: 0,
            row_exact_decode_projections: false,
            output_multiplier_folded: false,
            decode_tuning: crate::engine::decode_tuning::DecodeTuning::default(),
            decode_timing: None,
            active_paged_seq: 0,
            active_flat_session: false,
            sliding_cold_checkpoints: HashMap::new(),
            commit_flushed_dflash_seqs: HashSet::new(),
            prefill_runs: HashMap::new(),
            last_contended_prefill_window: None,
        }
    }

    /// Persist a measured contended prefill layer-window `(ms, rows, layers)` across
    /// prefill units and turns so fresh [`MusePrefillRun`]s start with an accurate
    /// Window-0 pause estimate. Ignores tiny sub-slices (`< MIN_CARRY_UPSCALE_ROWS`)
    /// so fixed launch overhead on short tails never poisons full-chunk estimates.
    pub(crate) fn record_contended_prefill_window(&mut self, ms: f64, rows: usize, layers: usize) {
        if ms.is_finite() && ms > 0.0 && rows >= scheduler::MIN_CARRY_UPSCALE_ROWS && layers > 0 {
            self.last_contended_prefill_window = Some((ms, rows, layers));
        }
    }

    pub(crate) fn has_any_draft(&self) -> bool {
        self.dflash2.is_some() || self.dflash.is_some()
    }

    pub(crate) fn active_draft_tap_layers(&self) -> Option<&[usize]> {
        if let Some(ref draft) = self.dflash2 {
            Some(&draft.config.target_layers)
        } else {
            self.dflash
                .as_ref()
                .map(|draft| draft.config.target_layers.as_slice())
        }
    }

    pub(crate) fn active_draft_block_size(&self) -> Option<usize> {
        if let Some(ref draft) = self.dflash2 {
            Some(draft.config.block_size)
        } else {
            self.dflash.as_ref().map(|draft| draft.config.block_size)
        }
    }

    pub(crate) fn effective_context_limit(&self) -> u32 {
        let trained = u32::try_from(self.config.text_config.max_position_embeddings)
            .unwrap_or(u32::MAX)
            .max(1);
        let planned = self
            .memory_plan
            .as_ref()
            .and_then(|p| p.pool.as_ref())
            .map(|p| p.lane.window.maximum())
            .or_else(|| {
                self.paged
                    .as_ref()
                    .map(|rt| rt.coordinator.full_adapter().max_capacity_tokens())
            })
            .unwrap_or(trained);
        let limit = trained.min(planned);
        self.max_context.map_or(limit, |req| req.min(limit)).max(1)
    }

    pub(crate) fn prefill_chunk_size(&self) -> i64 {
        self.paged
            .as_ref()
            .map(|rt| rt.prefill_chunk_size as i64)
            .unwrap_or_else(|| super::memory::default_prefill_chunk_rows() as i64)
            .max(1)
    }

    pub(crate) fn resident_weight_arrays(&self) -> Vec<MxArray> {
        let mut arrays = self.embed_tokens.resident_weight_arrays();
        arrays.reserve(self.layers.len() * 14 + 8);
        for layer in &self.layers {
            layer.resident_weight_arrays(&mut arrays);
        }
        arrays.push(self.final_norm.weight().clone());
        if let Some(ref head) = self.lm_head {
            push_linear_proj_arrays(head, &mut arrays);
        }
        arrays
    }

    #[allow(dead_code)]
    pub(crate) fn weight_bytes(&self) -> u64 {
        let base = if self.weight_bytes_cached > 0 {
            self.weight_bytes_cached
        } else {
            self.resident_weight_arrays()
                .iter()
                .map(|a| a.nbytes() as u64)
                .sum::<u64>()
        };
        base.saturating_add(self.dflash2.as_ref().map_or(0, |d| d.weight_bytes))
    }

    pub(crate) fn ensure_cuda_device_weights(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        // Batch-promote all RMSNorms (209 dense weights), `embed_tokens`, and
        // `lm_head` in ONE CUDA stream sync instead of 210+ serial syncs.
        let mut batch_refs: Vec<&mut MxArray> = Vec::with_capacity(self.layers.len() * 4 + 16);
        self.embed_tokens
            .collect_cuda_device_arrays(&mut batch_refs);
        for layer in &mut self.layers {
            layer.collect_norm_cuda_device_arrays(&mut batch_refs);
        }
        batch_refs.push(self.final_norm.weight_mut());
        let lm_head_start = batch_refs.len();
        if let Some(ref mut head) = self.lm_head {
            head.collect_cuda_device_arrays(&mut batch_refs);
        }
        let lm_head_had_host = batch_refs[lm_head_start..]
            .iter()
            .any(|a| a.cuda_host_bytes() > 0);
        let mut promoted = MxArray::promote_cuda_device_batch(&mut batch_refs)?;
        if lm_head_had_host && let Some(ref mut head) = self.lm_head {
            head.refresh_after_cuda_promote()?;
        }
        for layer in &mut self.layers {
            promoted += layer.attention.ensure_cuda_device()?;
            promoted += layer.mlp.ensure_cuda_device()?;
        }
        if let Some(ref mut draft) = self.dflash2 {
            promoted += draft.ensure_cuda_device()?;
        }
        Ok(promoted)
    }

    pub(crate) fn close_state_disk(&mut self, deadline: Instant) -> bool {
        let Some(paged) = self.paged.as_mut() else {
            return true;
        };
        paged.state_store.close_cache(&paged.coordinator, deadline)
    }

    /// Record fused DFlash2 context rows (`[1, n, H]` or `[n, H]`) into `seq_id`'s live
    /// 4-bit [`DraftContextWindow`] and snapshot every `bs`-aligned boundary into
    /// `block_boundary_draft_window` (used on prefill so prompt junctions, extra heads,
    /// and rolling prefill checkpoints have exact detached snapshots; best-effort: never
    /// fails the target forward).
    /// Whether `win` covers the full logical DFlash2 sliding window required to
    /// rebuild a parked/restored draft context at `position`.
    ///
    /// Live windows carry `+block_size` guard slots (`2048 + 16 = 2064`), so
    /// after restoring a `2048`-slot StateDisk window and appending fewer than
    /// `block_size` tokens, `win.begin()` lags `position - win.slots()` while
    /// still covering `[position.saturating_sub(logical_slots), position)`.
    pub(crate) fn draft_window_covers_position(
        &self,
        win: &DraftContextWindow,
        position: u32,
    ) -> bool {
        if position == 0 || win.end() < position {
            return false;
        }
        if let Some(draft) = self.dflash2.as_ref() {
            let needed_slots = u32::try_from(draft.config.sliding_window)
                .ok()
                .unwrap_or_else(|| win.slots());
            win.width() == draft.config.context_width()
                && win.slots() >= needed_slots
                && win.begin() <= position.saturating_sub(needed_slots)
        } else {
            win.begin() <= position.saturating_sub(win.slots())
        }
    }

    pub(crate) fn record_fused_to_draft_window_best_effort(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused: &MxArray,
    ) {
        self.record_fused_to_draft_window_inner(seq_id, first_pos, fused, true);
    }

    /// Decode variant of [`Self::record_fused_to_draft_window_best_effort`]: updates live
    /// `draft_windows` continuously, skips the `7.67 MB` `detach_snapshot()` `deep_copy`
    /// on ordinary intermediate 16-token decode boundaries, and detaches ONLY when
    /// crossing a StateDisk rolling checkpoint boundary (`checkpoint_interval_tokens()`
    /// multiple, e.g. `4096, 8192, ...`). Turn-end / preemption captures lazily pack
    /// from live `draft_windows` inside [`Self::maybe_capture_state_boundary_best_effort`].
    pub(crate) fn record_fused_to_draft_window_decode_best_effort(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused: &MxArray,
    ) {
        self.record_fused_to_draft_window_inner(seq_id, first_pos, fused, false);
    }

    fn record_fused_to_draft_window_inner(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused: &MxArray,
        snapshot_every_block: bool,
    ) {
        let Some(draft) = self.dflash2.as_ref() else {
            return;
        };
        let width = draft.config.context_width();
        let Ok(logical_slots) = u32::try_from(draft.config.sliding_window) else {
            return;
        };
        if width == 0 || logical_slots == 0 {
            return;
        }
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        let bs = rt.coordinator.full_adapter().block_size().max(1);
        // Reserve `bs` guard slots on the live decode ring (e.g. 2048 + 16 = 2064,
        // +60 KB VRAM) so off-boundary turn ends (`end_pos - boundary <= bs - 1`)
        // never overwrite the oldest rows of `[boundary - logical_slots, boundary)`
        // before lazy packing in `maybe_capture_state_boundary_best_effort`.
        let live_slots = logical_slots.saturating_add(bs);
        let snap_step = if snapshot_every_block {
            Some(bs)
        } else if rt.uses_state_disk() {
            let interval = checkpoint_interval_tokens().max(bs);
            Some(interval.next_multiple_of(bs))
        } else {
            None
        };
        let rows = match fused.ndim() {
            Ok(3) => fused.shape_at(1).unwrap_or(0) as u32,
            Ok(2) => fused.shape_at(0).unwrap_or(0) as u32,
            _ => 0,
        };
        if rows == 0 {
            return;
        }
        let res = (|| -> Result<()> {
            let win = match rt.draft_windows.entry(seq_id) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    let w = e.into_mut();
                    if w.end() != first_pos {
                        if first_pos > w.begin() && first_pos < w.end() {
                            // Live rollback inside the retained window: truncate `end`
                            // back to `first_pos` while preserving `[new_begin, first_pos)`
                            // so future restores and checkpoints keep full sliding coverage.
                            let target_slots = w.slots().max(live_slots);
                            let new_begin = w.begin().max(first_pos.saturating_sub(target_slots));
                            let raw = w.repack_range_bytes(new_begin, first_pos, target_slots)?;
                            let mut truncated = DraftContextWindow::new(width, target_slots)?;
                            if truncated.read_bytes(&raw, new_begin, first_pos)? {
                                *w = truncated;
                            } else {
                                if w.slots() < live_slots {
                                    *w = DraftContextWindow::new(width, live_slots)?;
                                }
                                w.restart(first_pos);
                            }
                        } else {
                            if w.slots() < live_slots {
                                *w = DraftContextWindow::new(width, live_slots)?;
                            }
                            w.restart(first_pos);
                        }
                    } else if w.slots() < live_slots {
                        // One-time upgrade of a `logical_slots` window restored
                        // from `PackedDraftWindow::to_window()` so subsequent
                        // off-boundary turn ends retain `[boundary - logical_slots, boundary)`.
                        *w = w.repack_into_slots(live_slots)?;
                    }
                    w
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    let mut w = DraftContextWindow::new(width, live_slots)?;
                    w.restart(first_pos);
                    e.insert(w)
                }
            };
            let end_pos = first_pos.saturating_add(rows);
            let boundary = snap_step.map_or(0, |step| (end_pos / step) * step);
            if boundary > first_pos && boundary < end_pos {
                let prefix_len = (boundary - first_pos) as i64;
                let part_a = if fused.ndim()? == 3 {
                    fused.slice_axis(1, 0, prefix_len)?
                } else {
                    fused.slice_axis(0, 0, prefix_len)?
                };
                win.store_rows(&part_a, first_pos)?;
                let snap = win.detach_snapshot()?;
                rt.block_boundary_draft_window.insert(
                    seq_id,
                    (boundary, BoundaryDraftWindow::from_device(boundary, snap)),
                );
                let part_b = if fused.ndim()? == 3 {
                    fused.slice_axis(1, prefix_len, rows as i64)?
                } else {
                    fused.slice_axis(0, prefix_len, rows as i64)?
                };
                win.store_rows(&part_b, boundary)?;
            } else {
                win.store_rows(fused, first_pos)?;
                if boundary > first_pos && boundary == end_pos {
                    let snap = win.detach_snapshot()?;
                    rt.block_boundary_draft_window.insert(
                        seq_id,
                        (boundary, BoundaryDraftWindow::from_device(boundary, snap)),
                    );
                }
            }
            Ok(())
        })();
        if let Err(err) = res {
            tracing::warn!(
                seq_id,
                first_pos,
                error = %err,
                "Muse-Glimmer optional DFlash2 draft window update failed; invalidating window"
            );
            rt.invalidate_draft_window(seq_id);
        }
    }

    /// Record raw target taps from a non-speculative forward into `seq_id`'s live
    /// 4-bit [`DraftContextWindow`] when DFlash2 is loaded and `reuse_cache` is true.
    pub(crate) fn record_taps_to_draft_window_best_effort(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        taps: &[MxArray],
        keep: usize,
    ) {
        if keep == 0 || taps.is_empty() {
            return;
        }
        let fused_res = {
            let Some(draft) = self.dflash2.as_ref() else {
                return;
            };
            let expected = draft.config.target_layers.len();
            if taps.len() != expected {
                return;
            }
            let hidden = draft.config.hidden_size;
            (|| -> Result<MxArray> {
                let mut taps_3d = Vec::with_capacity(expected);
                for tap in taps {
                    let sliced = match tap.ndim()? {
                        2 => {
                            let s = if keep < tap.shape_at(0)? as usize {
                                tap.slice_axis(0, 0, keep as i64)?
                            } else {
                                tap.clone()
                            };
                            s.expand_dims(0)?
                        }
                        3 => {
                            let s = if keep < tap.shape_at(1)? as usize {
                                tap.slice_axis(1, 0, keep as i64)?
                            } else {
                                tap.clone()
                            };
                            if s.shape_at(0)? == 1 {
                                s
                            } else {
                                s.reshape(&[1, keep as i64, hidden as i64])?
                            }
                        }
                        other => {
                            return Err(Error::from_reason(format!(
                                "Muse-Glimmer tap ndim={other} unsupported"
                            )));
                        }
                    };
                    let bf16 = if sliced.dtype()? == DType::BFloat16 {
                        sliced
                    } else {
                        sliced.astype(DType::BFloat16)?
                    };
                    taps_3d.push(bf16);
                }
                draft.fuse_context(&taps_3d)
            })()
        };
        match fused_res {
            Ok(fused) => self.record_fused_to_draft_window_best_effort(seq_id, first_pos, &fused),
            Err(err) => {
                tracing::warn!(
                    seq_id,
                    first_pos,
                    error = %err,
                    "Muse-Glimmer optional DFlash2 tap fusion for draft window failed; invalidating"
                );
                if let Some(rt) = self.paged.as_mut() {
                    rt.invalidate_draft_window(seq_id);
                }
            }
        }
    }

    /// Capture a Gen-2 StateDisk rolling checkpoint or prompt junction at block-aligned `boundary`.
    pub(crate) fn maybe_capture_state_boundary_best_effort(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        cache_salt: u64,
        class: crate::disk_tier::store::StateClass,
        opts: CaptureOptions,
    ) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        if !rt.uses_state_disk() || !rt.seq_reuse_cache(seq_id) {
            return;
        }
        let bs = rt.coordinator.full_adapter().block_size().max(1);
        if boundary == 0 || !boundary.is_multiple_of(bs) || boundary as usize > tokens.len() {
            return;
        }
        // Defer any device-to-host draft-window readback and guard-slot repack until
        // `capture_boundary_with_source` confirms no existing complete RAM/SSD entry
        // can be reused for this lineage.
        let draft_source = rt
            .block_boundary_draft_window
            .get(&seq_id)
            .filter(|(wb, _)| *wb == boundary)
            .map(|(_, w)| super::state_disk::DraftWindowSource::Boundary(w))
            .or_else(|| {
                rt.draft_windows
                    .get(&seq_id)
                    .map(super::state_disk::DraftWindowSource::LiveDevice)
            });
        if let Err(err) = rt.state_store.capture_boundary_with_source(
            &mut rt.coordinator,
            seq_id,
            tokens,
            &[],
            boundary,
            cache_salt,
            class,
            draft_source,
            opts,
        ) {
            tracing::warn!(
                seq_id,
                boundary,
                error = %err,
                "Muse-Glimmer StateDisk boundary capture failed"
            );
        }
    }

    /// Capture a rolling checkpoint whenever decoding crosses a `checkpoint_interval_tokens()`
    /// boundary (e.g. every 4,096 tokens).
    pub(crate) fn maybe_capture_decode_rolling_checkpoint_best_effort(
        &mut self,
        seq_id: SeqId,
        prev_pos: u32,
    ) {
        let now = self.governor_now();
        let capture_args = self.paged.as_ref().and_then(|rt| {
            if !rt.uses_state_disk() || !rt.seq_reuse_cache(seq_id) {
                return None;
            }
            let bs = rt.coordinator.full_adapter().block_size().max(1);
            let interval = checkpoint_interval_tokens().max(bs);
            let step = interval.next_multiple_of(bs);
            let cur = rt.coordinator.request_token_count_all(seq_id).ok()?;
            let boundary = (cur / step) * step;
            if boundary == 0 || boundary <= prev_pos {
                return None;
            }
            let tokens = rt
                .coordinator
                .full_adapter()
                .request_tokens_for(seq_id)?
                .to_vec();
            let salt = rt.seq_cache_salt.get(&seq_id).copied().unwrap_or(0);
            Some((tokens, boundary, salt))
        });
        if let Some((tokens, boundary, salt)) = capture_args {
            self.maybe_capture_state_boundary_best_effort(
                seq_id,
                &tokens,
                boundary,
                salt,
                crate::disk_tier::store::StateClass::Checkpoint,
                CaptureOptions {
                    keep_prev_checkpoint: false,
                    enqueue_write_behind: false,
                    is_head: false,
                    now,
                },
            );
        }
    }

    fn cold_anchor_rungs(&self) -> Vec<u32> {
        let Some(full) = self
            .paged
            .as_ref()
            .map(|paged| paged.coordinator.full_adapter())
        else {
            return Vec::new();
        };
        let has_sliding_sidecar = full
            .cold_tier()
            .and_then(|cold| cold.sidecar_policy())
            .is_some_and(|policy| policy.group() == mlx_paged_attn::ColdGroup::SlidingWindow);
        if has_sliding_sidecar {
            super::cold_sidecar::anchor_rungs(full.block_size())
        } else {
            Vec::new()
        }
    }

    /// Build, but do not attach, the legacy content-addressed SSD tier for tests.
    #[allow(dead_code)]
    pub(crate) fn build_cold_tier_context(
        &self,
        model_path: &str,
        files: crate::cold_tier::CheckpointFiles<'_>,
        weights: &crate::array::memory::WeightsResident,
    ) -> Option<ColdTierContext> {
        let coordinator = self.paged.as_ref().map(|paged| &paged.coordinator)?;
        let geometry = super::cold_sidecar::geometry(&self.config)?;
        let sidecar_policy = super::cold_sidecar::policy(&self.config)?;
        let config_json = std::fs::read(Path::new(model_path).join("config.json")).ok()?;
        build_sliding_cold_tier_context(
            "muse_glimmer",
            coordinator.full_adapter(),
            &config_json,
            &geometry.fingerprint_component(),
            sidecar_policy,
            files,
            weights,
        )
    }

    #[allow(dead_code)]
    pub(crate) fn attach_cold_tier(
        &mut self,
        context: ColdTierContext,
        _weights: &crate::array::memory::WeightsResident,
    ) {
        if let Some(paged) = self.paged.as_mut() {
            paged.coordinator.full_adapter_mut().set_cold_tier(context);
        }
    }

    /// Legacy prefix preparation for unit tests without Gen-2 StateDisk.
    pub(crate) fn prepare_paged_text_request(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        reuse_cache: bool,
    ) -> Result<u32> {
        self.set_active_paged_owner(seq_id);
        let geometry = super::cold_sidecar::geometry(&self.config);
        let coordinator = &mut self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator;
        let outcome = prepare_grouped_sliding_prefix(
            coordinator,
            geometry.as_ref(),
            seq_id,
            tokens,
            cache_salt,
            reuse_cache,
            "Muse-Glimmer",
        )?;
        if !matches!(outcome, PreparedSlidingPrefix::Continued(_)) {
            self.sliding_cold_checkpoints.remove(&seq_id);
            self.abort_scheduled_multi_lane_verify_tree_dflash2(&[seq_id]);
            self.clear_prefetched_multi_lane_tree_for(seq_id);
            self.scheduled_dflash_states.remove(&seq_id);
        }
        Ok(outcome.cached_prefix_len())
    }

    pub(crate) fn remember_sliding_cold_checkpoints(&mut self, seq_id: SeqId) -> Result<()> {
        self.remember_sliding_cold_checkpoints_at_frontier(seq_id, None)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_scheduled_dflash_state(&self, seq_id: SeqId) -> bool {
        self.scheduled_dflash_states.contains_key(&seq_id)
    }

    fn remember_sliding_cold_checkpoints_at_frontier(
        &mut self,
        seq_id: SeqId,
        committed_tokens: Option<u32>,
    ) -> Result<()> {
        if self
            .paged
            .as_ref()
            .is_some_and(MusePagedRuntime::uses_state_disk)
        {
            return Ok(());
        }
        let anchors = self.cold_anchor_rungs();
        let Some(paged) = self.paged.as_mut() else {
            return Ok(());
        };
        remember_grouped_sliding_cold_checkpoints(
            &mut self.sliding_cold_checkpoints,
            &mut paged.coordinator,
            seq_id,
            committed_tokens,
            &anchors,
            cold_rung_candidates,
        )
    }

    fn capture_sliding_cold_sidecar(
        &mut self,
        seq_id: SeqId,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) {
        let Some(paged) = self.paged.as_mut() else {
            crate::cold_tier::cold_sidecar_counters().record_capture_reached();
            return;
        };
        let anchors =
            super::cold_sidecar::anchor_rungs(paged.coordinator.full_adapter().block_size());
        let geometry = super::cold_sidecar::geometry(&self.config);
        capture_grouped_sliding_cold_sidecar(
            &mut self.sliding_cold_checkpoints,
            &mut paged.coordinator,
            geometry.as_ref(),
            seq_id,
            &anchors,
            extra_keys_per_block,
            cache_salt,
            true,
            "Muse-Glimmer",
        );
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn release_paged_request(
        &mut self,
        seq_id: SeqId,
    ) -> std::result::Result<u32, String> {
        self.release_paged_request_inner(seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn release_paged_request(&mut self, seq_id: SeqId) -> std::result::Result<u32, String> {
        self.release_paged_request_inner(seq_id)
    }

    fn release_paged_request_inner(&mut self, seq_id: SeqId) -> std::result::Result<u32, String> {
        let _ = self.abort_prefill_run(seq_id);
        self.abort_scheduled_multi_lane_verify_tree_dflash2(&[seq_id]);
        self.clear_prefetched_multi_lane_tree_for(seq_id);
        self.sliding_cold_checkpoints.remove(&seq_id);
        self.scheduled_dflash_states.remove(&seq_id);
        self.dflash2_turn_contexts.remove(&seq_id);
        self.paged
            .as_mut()
            .map_or(Ok(0), |paged| paged.release_sequence(seq_id))
    }

    /// Fold `config.text_config.output_multiplier` into `final_norm.weight` at
    /// load time whenever `lm_head` is bias-free, eliminating the runtime
    /// `mul_scalar(output_multiplier)` dispatch on every prefill and decode wave
    /// while preserving `final_norm.weight`'s dtype so fused post-norm+final_norm
    /// kernels remain active.
    pub(crate) fn fold_output_multiplier_into_final_norm(&mut self) -> Result<bool> {
        if self.output_multiplier_folded {
            return Ok(true);
        }
        let mult = self.config.text_config.output_multiplier;
        if (mult - 1.0).abs() <= f32::EPSILON || lm_head_has_bias(self.lm_head.as_ref()) {
            return Ok(false);
        }
        let w = self.final_norm.weight();
        let orig_dt = w.dtype()?;
        let scaled = if orig_dt == DType::Float32 {
            w.mul_scalar(mult as f64)?
        } else {
            w.astype(DType::Float32)?
                .mul_scalar(mult as f64)?
                .astype(orig_dt)?
        };
        self.final_norm.set_weight(&scaled)?;
        self.output_multiplier_folded = true;
        Ok(true)
    }

    /// Project pre-normed `[M, H]` hidden rows through `lm_head` + `output_multiplier` +
    /// `final_logit_softcapping` (`20.0`), either returning `[M, vocab]` softcapped logits
    /// (`greedy_argmax == false`) or `[M]` Int32 argmax IDs (`greedy_argmax == true`) with
    /// zero `[M, vocab]` DRAM write when the fused Metal/CUDA kernel applies!
    pub(crate) fn project_logits_from_normed_2d(
        &self,
        normed_2d: &MxArray,
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        let text = &self.config.text_config;
        let vocab = text.vocab_size;
        let cap = text.final_logit_softcapping;
        let mult = text.output_multiplier;
        let apply_mult = !self.output_multiplier_folded && (mult - 1.0).abs() > f32::EPSILON;
        let has_bias = lm_head_has_bias(self.lm_head.as_ref());

        // Pre-multiply on `[M, 6656]` (30× smaller than `[M, 202048]`) whenever bias-free!
        let lm_in = if apply_mult && !has_bias {
            let scaled = normed_2d.mul_scalar(mult as f64)?;
            let orig_dt = normed_2d.dtype()?;
            if scaled.dtype()? != orig_dt {
                scaled.astype(orig_dt)?
            } else {
                scaled
            }
        } else {
            normed_2d.clone()
        };

        let m = lm_in.shape_at(0)?;
        #[cfg(target_os = "macos")]
        let k = lm_in.shape_at(1)?;
        let in_dtype = lm_in.dtype()?;

        // 1. Metal fused single-pass Symmetric Q8_0 LM head + softcap / zero-DRAM argmax.
        #[cfg(target_os = "macos")]
        if let Some(LinearProj::Quantized(ref ql)) = self.lm_head
            && ql.is_symmetric_q8()
            && in_dtype == DType::BFloat16
            && crate::models::inkling2::kernels::metal_is_available()
            && (1..=32).contains(&m)
            && k > 0
            && k % 32 == 0
        {
            let w = ql.get_weight();
            let sc = ql.get_scales();
            let out_cols = vocab.min(w.shape_at(0)? as usize);
            return if greedy_argmax {
                crate::models::inkling2::kernels::inkling2_lm_head_q8_softcap_argmax(
                    &lm_in, w, sc, out_cols, cap,
                )
            } else {
                crate::models::inkling2::kernels::inkling2_lm_head_q8_bf16(
                    &lm_in,
                    w,
                    sc,
                    out_cols,
                    cap,
                    DType::Float32,
                )
            };
        }

        // 2. Metal fused single-pass BF16 LM head + softcap / zero-DRAM argmax.
        #[cfg(target_os = "macos")]
        if let Some(LinearProj::Standard(ref lin)) = self.lm_head
            && lin.bias_ref().is_none()
            && in_dtype == DType::BFloat16
            && crate::models::inkling2::kernels::metal_is_available()
            && (1..=32).contains(&m)
            && k > 0
            && k % 4 == 0
            && lin.weight_ref().dtype()? == DType::BFloat16
        {
            let w = lin.weight_ref();
            let out_cols = vocab.min(w.shape_at(0)? as usize);
            return if greedy_argmax {
                crate::models::inkling2::kernels::inkling2_bf16_lm_head_softcap_argmax(
                    &lm_in, w, out_cols, cap,
                )
            } else {
                let logits_bf16 =
                    crate::models::inkling2::kernels::inkling2_bf16_linear(&lm_in, w)?;
                crate::models::inkling2::kernels::inkling2_lm_head_softcap(
                    &logits_bf16,
                    None,
                    out_cols,
                    cap,
                    false,
                )
            };
        }

        // 2b. Metal Apple10+ / CUDA fused 2-stage zero-DRAM greedy argmax for `q4k@t64` LM head
        //     (Metal: general `q4k@t64` or uniform `q4ku`, `M = 1..=32` matching `try_q4k_head_f32`
        //     bit-for-bit with exact in-kernel `softcap`; CUDA: `M = 1..=32` `Tiled64` `Q4_K`).
        let q4k_argmax_m_ok = (1..=32).contains(&m);
        if greedy_argmax
            && !has_bias
            && cap.is_finite()
            && cap >= 0.0
            && in_dtype == DType::BFloat16
            && q4k_argmax_m_ok
            && let Some(head @ LinearProj::Quantized(ql)) = self.lm_head.as_ref()
            && ql.get_weight().shape_at(0)? as usize == vocab
            && let Some(ids) = head.try_q4k_head_argmax(&lm_in, cap)?
        {
            return Ok(ids);
        }

        // 3. CUDA single-pass LM head + softcap / zero-DRAM argmax (`SymQ8` / `AffineQ8` / BF16).
        if crate::kernels::inkling2::sm80_available()
            && in_dtype == DType::BFloat16
            && (1..=32).contains(&m)
        {
            let out_mode = if greedy_argmax {
                crate::kernels::inkling2::LmHeadOutMode::GreedyArgmax
            } else {
                crate::kernels::inkling2::LmHeadOutMode::LogitsF32
            };
            let fast = match self.lm_head.as_ref() {
                Some(LinearProj::Quantized(ql))
                    if ql.grouped_moe_plain_projection()
                        && ql.mode() == crate::models::quantized_linear::DEFAULT_QUANT_MODE
                        && ql.bits() == 8
                        && ql.group_size() == 32 =>
                {
                    let out_cols = vocab.min(ql.get_weight().shape_at(0)? as usize);
                    let biases = if ql.is_symmetric_q8() {
                        Some(None)
                    } else {
                        ql.get_biases().map(Some)
                    };
                    if let (Some(biases), Ok(cols_i32)) = (biases, i32::try_from(out_cols)) {
                        crate::kernels::inkling2::lm_head_softcap_cuda(
                            &lm_in,
                            ql.get_weight(),
                            Some(ql.get_scales()),
                            biases,
                            cols_i32,
                            cap,
                            out_mode,
                        )?
                    } else {
                        None
                    }
                }
                Some(LinearProj::Standard(lin))
                    if lin.bias_ref().is_none() && lin.weight_ref().dtype()? == DType::BFloat16 =>
                {
                    let w = lin.weight_ref();
                    let out_cols = vocab.min(w.shape_at(0)? as usize);
                    if let Ok(cols_i32) = i32::try_from(out_cols) {
                        crate::kernels::inkling2::lm_head_softcap_cuda(
                            &lm_in, w, None, None, cols_i32, cap, out_mode,
                        )?
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(out) = fast {
                return Ok(out);
            }
        }

        // 3b. CUDA single-pass NVFP4 LM head + fused FP32 outer_scale + softcap /
        //     zero-DRAM greedy argmax (`hy4::lm_head_logits_scaled` /
        //     `hy4::lm_head_greedy_argmax_scaled`).
        if crate::accelerator::cuda_ops_available()
            && !has_bias
            && cap.is_finite()
            && cap >= 0.0
            && in_dtype == DType::BFloat16
            && (1..=32).contains(&m)
            && let Some(LinearProj::Quantized(ref ql)) = self.lm_head
            && ql.is_nvfp4()
            && ql.get_bias().is_none()
            && !ql.has_nvfp4_seg_scales()
            && ql.get_weight().shape_at(0)? as usize == vocab
        {
            let outer_f32_owned;
            let outer_ref = match ql.outer_scale() {
                Some(os) if os.dtype()? == DType::Float32 => Some(os),
                Some(os) => {
                    outer_f32_owned = os.astype(DType::Float32)?;
                    Some(&outer_f32_owned)
                }
                None => None,
            };
            if greedy_argmax {
                if let Some((ids, _vals)) = crate::kernels::hy4::lm_head_greedy_argmax_scaled(
                    &lm_in,
                    ql.get_weight(),
                    Some(ql.get_scales()),
                    outer_ref,
                    cap,
                    crate::kernels::hy4::LmHeadWeightMode::Nvfp4,
                )? {
                    return Ok(ids);
                }
            } else if let Some(logits) = crate::kernels::hy4::lm_head_logits_scaled(
                &lm_in,
                ql.get_weight(),
                Some(ql.get_scales()),
                outer_ref,
                cap,
                crate::kernels::hy4::LmHeadWeightMode::Nvfp4,
            )? {
                return Ok(logits);
            }
        }

        // 4. General path (fractional_q4 Tiled64, ModelOpt NVFP4, GGUF Q4_K/Q6_K, tied embed, M > 32).
        let mut raw_logits = match self.lm_head.as_ref() {
            Some(head) => head.forward_logits_keep_f32(&lm_in)?,
            None => self.embed_tokens.as_linear(&lm_in)?,
        };
        if apply_mult && has_bias {
            raw_logits = raw_logits.mul_scalar(mult as f64)?;
        }
        let out_cols = vocab.min(raw_logits.shape_at(1)? as usize);
        let gpu_softcap_ok = (crate::accelerator::host_has_metal()
            || crate::accelerator::cuda_ops_available())
            && matches!(raw_logits.dtype()?, DType::BFloat16 | DType::Float32);
        if greedy_argmax {
            if gpu_softcap_ok
                && let Ok(ids) = crate::models::inkling2::kernels::inkling2_lm_head_softcap_argmax(
                    &raw_logits,
                    None,
                    out_cols,
                    cap,
                    false,
                )
            {
                return Ok(ids);
            }
            let capped = if gpu_softcap_ok {
                crate::models::inkling2::kernels::inkling2_lm_head_softcap(
                    &raw_logits,
                    None,
                    out_cols,
                    cap,
                    false,
                )?
            } else {
                fwd::shape_logits(&raw_logits, None, Some(cap as f64))?
            };
            return capped.argmax(-1, Some(false))?.astype(DType::Int32);
        }

        if gpu_softcap_ok
            && let Ok(capped) = crate::models::inkling2::kernels::inkling2_lm_head_softcap(
                &raw_logits,
                None,
                out_cols,
                cap,
                false,
            )
        {
            return Ok(capped);
        }
        fwd::shape_logits(&raw_logits, None, Some(cap as f64))
    }

    /// Zero-DRAM fused `q4k@t64` (general or uniform `q4ku`, `1 <= M <= 32`)
    /// `lm_head` + softcap + optional `suppressed_open_token` mask + full-vocab
    /// online-softmax `Dflash2RowsMass` + top-K (`1 <= top_k <= 64`), returning
    /// `(top_ids [M, top_k] i32, top_vals [M, top_k] f32, masses [M, 3] u32,
    /// out_cols)` for direct consumption by `dflash2_rows_tree_select_sparse`.
    pub(crate) fn try_project_q4k_topk64_from_normed_2d(
        &self,
        normed_2d: &MxArray,
        top_k: usize,
        suppressed_open_token: Option<u32>,
    ) -> Result<Option<(MxArray, MxArray, MxArray, usize)>> {
        if !(1..=64).contains(&top_k) {
            return Ok(None);
        }
        let text = &self.config.text_config;
        let vocab = text.vocab_size;
        let cap = text.final_logit_softcapping;
        let has_bias = lm_head_has_bias(self.lm_head.as_ref());
        if has_bias || !cap.is_finite() || cap < 0.0 || vocab == 0 {
            return Ok(None);
        }
        let Some(head @ LinearProj::Quantized(ql)) = self.lm_head.as_ref() else {
            return Ok(None);
        };
        if normed_2d.ndim()? != 2 || normed_2d.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let m = normed_2d.shape_at(0)?;
        if !(1..=32).contains(&m) {
            return Ok(None);
        }
        let weight_rows = ql.get_weight().shape_at(0)? as usize;
        let out_cols = vocab.min(weight_rows);
        if out_cols == 0 {
            return Ok(None);
        }

        let mult = text.output_multiplier;
        let apply_mult = !self.output_multiplier_folded && (mult - 1.0).abs() > f32::EPSILON;
        let lm_in = if apply_mult {
            let scaled = normed_2d.mul_scalar(mult as f64)?;
            if scaled.dtype()? != DType::BFloat16 {
                scaled.astype(DType::BFloat16)?
            } else {
                scaled
            }
        } else {
            normed_2d.clone()
        };

        let Some((top_ids, top_vals, masses)) =
            head.try_q4k_head_topk64(&lm_in, out_cols, top_k, cap, suppressed_open_token)?
        else {
            return Ok(None);
        };
        Ok(Some((top_ids, top_vals, masses, out_cols)))
    }

    /// Project pre-normed `[B, T, H]` hidden rows into `[B, T, vocab]` softcapped logits.
    pub(crate) fn project_logits_from_normed(&self, normed_3d: &MxArray) -> Result<MxArray> {
        let shape = normed_3d.shape()?;
        if shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer project_logits_from_normed expects 3D [B,T,H], got {:?}",
                shape.as_ref()
            )));
        }
        let (b, t, h) = (shape[0], shape[1], shape[2]);
        let flat = normed_3d.reshape(&[b * t, h])?;
        let logits_2d = self.project_logits_from_normed_2d(&flat, false)?;
        let v = logits_2d.shape_at(1)?;
        logits_2d.reshape(&[b, t, v])
    }

    /// Project pre-normed `[B, T, H]` (or `[M, H]`) hidden rows directly to `[M]` Int32 argmax IDs.
    pub(crate) fn project_logits_greedy_argmax(&self, normed: &MxArray) -> Result<MxArray> {
        let flat = match normed.ndim()? {
            2 => normed.clone(),
            3 => {
                let s = normed.shape()?;
                normed.reshape(&[s[0] * s[1], s[2]])?
            }
            other => {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer project_logits_greedy_argmax expects 2D or 3D, got {other}D"
                )));
            }
        };
        self.project_logits_from_normed_2d(&flat, true)
    }

    #[allow(dead_code)]
    pub(crate) fn project_logits(&self, hidden: &MxArray, last_only: bool) -> Result<MxArray> {
        let hidden = if last_only {
            let seq_len = hidden.shape_at(1)?;
            hidden.slice_axis(1, seq_len - 1, seq_len)?
        } else {
            hidden.clone()
        };
        let normed = self.final_norm.forward(&hidden)?;
        self.project_logits_from_normed(&normed)
    }

    /// Flat-cache target forward using cross-layer fused sandwich norms across
    /// `0..N-1` and directly into `final_norm` on layer `N-1`, capturing exact
    /// post-layer residuals at `tap_layers` and optionally skipping `final_norm`
    /// + `lm_head` on non-final prefill chunks (`compute_logits == false`).
    pub(crate) fn forward_with_taps_inner(
        &mut self,
        input_ids: &MxArray,
        tap_layers: &[usize],
        last_only: bool,
        compute_logits: bool,
    ) -> Result<(Option<MxArray>, Vec<MxArray>)> {
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(input_ids)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let mut taps = Vec::with_capacity(tap_layers.len());
        let n_layers = self.layers.len();
        if n_layers == 0 {
            if !compute_logits {
                return Ok((None, taps));
            }
            let h = if last_only {
                let seq_len = hidden.shape_at(1)?;
                hidden.slice_axis(1, seq_len - 1, seq_len)?
            } else {
                hidden
            };
            let normed = self.final_norm.forward(&h)?;
            let logits = self.project_logits_from_normed(&normed)?;
            return Ok((Some(logits), taps));
        }

        if self.caches.len() != n_layers {
            self.caches = init_caches(&self.config);
        }
        let normed0 = self.layers[0].input_layernorm().forward(&hidden)?;
        let mut pending: MusePendingPostFfn =
            self.layers[0].forward_pre_normed_pending(&hidden, &normed0, &mut self.caches[0])?;

        for index in 1..n_layers {
            let (prev_out, next_normed) = self.layers[index - 1]
                .fuse_post_ffn_with_next_norm(&pending, self.layers[index].input_layernorm())?;
            if tap_layers.contains(&(index - 1)) {
                taps.push(prev_out.clone());
            }
            pending = self.layers[index].forward_pre_normed_pending(
                &prev_out,
                &next_normed,
                &mut self.caches[index],
            )?;
        }

        let last_idx = n_layers - 1;
        let wants_last_tap = tap_layers.contains(&last_idx);
        if !compute_logits {
            if wants_last_tap {
                taps.push(self.layers[last_idx].finish_post_ffn(&pending)?);
            }
            return Ok((None, taps));
        }

        let normed_final = if last_only && !wants_last_tap {
            let tail = pending.slice_last_token()?;
            let (_last_h, normed) =
                self.layers[last_idx].fuse_post_ffn_with_next_norm(&tail, &self.final_norm)?;
            normed
        } else {
            let (last_h, normed_full) =
                self.layers[last_idx].fuse_post_ffn_with_next_norm(&pending, &self.final_norm)?;
            if wants_last_tap {
                taps.push(last_h);
            }
            if last_only {
                let seq_len = normed_full.shape_at(1)?;
                normed_full.slice_axis(1, seq_len - 1, seq_len)?
            } else {
                normed_full
            }
        };
        let logits = self.project_logits_from_normed(&normed_final)?;
        Ok((Some(logits), taps))
    }

    /// Target forward with optional post-layer hidden taps for DFlash.
    pub(crate) fn forward_with_taps_mode(
        &mut self,
        input_ids: &MxArray,
        tap_layers: &[usize],
        last_only: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let (logits, taps) =
            self.forward_with_taps_inner(input_ids, tap_layers, last_only, true)?;
        let logits = logits.ok_or_else(|| {
            Error::from_reason("Muse-Glimmer forward_with_taps_mode produced no logits")
        })?;
        Ok((logits, taps))
    }

    pub(crate) fn forward_with_taps(
        &mut self,
        input_ids: &MxArray,
        tap_layers: &[usize],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        self.forward_with_taps_mode(input_ids, tap_layers, true)
    }

    pub(crate) fn forward(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        self.forward_with_taps_mode(input_ids, &[], true)
            .map(|(logits, _)| logits)
    }

    fn chunked_prefill(&mut self, prompt: &MxArray, stream: Stream) -> Result<MxArray> {
        let chunk_size = self.prefill_chunk_size();
        fwd::chunked_prefill(
            self,
            prompt,
            stream,
            chunk_size,
            false,
            |inner: &MuseGlimmerInner| inner.turn_cancel.as_deref(),
            |inner, chunk, is_final| {
                let (logits, _) = inner.forward_with_taps_inner(chunk, &[], true, is_final)?;
                match logits {
                    Some(l) => Ok(l),
                    None => MxArray::zeros(&[1, 1, 1], Some(DType::Float32)),
                }
            },
            |inner| fwd::eval_caches_and_clear(&inner.caches),
        )
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_active_paged_owner(&mut self, seq_id: SeqId) {
        self.set_active_paged_owner_inner(seq_id);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_active_paged_owner(&mut self, seq_id: SeqId) {
        self.set_active_paged_owner_inner(seq_id);
    }

    fn set_active_paged_owner_inner(&mut self, seq_id: SeqId) {
        self.active_paged_seq = seq_id;
        self.active_flat_session = false;
    }

    pub(crate) fn install_flat_owner_caches(&mut self, caches: Option<Vec<HybridLayerCache>>) {
        self.active_paged_seq = 0;
        self.active_flat_session = true;
        self.caches = caches.unwrap_or_else(|| init_caches(&self.config));
    }

    pub(crate) fn take_flat_owner_caches(&mut self) -> Vec<HybridLayerCache> {
        std::mem::replace(&mut self.caches, init_caches(&self.config))
    }

    pub(crate) fn select_ownerless_lane(&mut self, flat: bool) {
        self.active_paged_seq = 0;
        self.active_flat_session = flat;
    }

    fn single_row_grouped_stripes(
        &self,
        context: u32,
        hidden: &MxArray,
    ) -> Result<Option<(u32, u32)>> {
        let text = &self.config.text_config;
        let eligible = text.head_dim == 128
            && text.num_attention_heads == 32
            && matches!(text.num_key_value_heads, 2 | 4)
            && hidden.dtype()? == DType::BFloat16
            && crate::engine::persistence::compiled_forward_backend_available()
            && self
                .paged
                .as_ref()
                .is_some_and(|p| p.coordinator.adapter(0).is_ok_and(|a| a.block_size() == 16));
        if !eligible {
            return Ok(None);
        }
        let global_layers = text
            .layer_kinds
            .iter()
            .filter(|&&kind| kind == LayerKind::Full)
            .count() as u32;
        let max_stripes = unsafe {
            mlx_sys::mlx_paged_grouped_d128_max_stripes(
                context,
                global_layers,
                text.num_attention_heads as u32,
                text.num_key_value_heads as u32,
            )
        };
        let stripes = crate::engine::decode_tuning::grouped_partition_stripes(
            context,
            text.num_attention_heads as u32,
            crate::engine::decode_tuning::gpu_core_count(),
            max_stripes,
        );
        Ok(Some((stripes, max_stripes)))
    }

    /// Unified single-sequence paged forward with cross-layer fused sandwich norms:
    /// - P0 FIX #1: guards `maybe_eval_clear_for_paged_prefill_layer` with `if is_prefill`.
    /// - P0 FIX #2: fuses `post_feedforward_layernorm + residual + next input_layernorm` across
    ///   layers `0..N-1` and into `self.final_norm` on layer `N-1`, capturing exact post-layer
    ///   `prev_out` at `tap.layer_ids`.
    /// - P0 FIX #3: skips pre-`lm_head` GPU drain on decode when `settle_after == false`.
    /// - P1 FIX: skips `final_norm` + `lm_head` when `compute_normed_last_only == None`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_paged_layer_loop_normed(
        &mut self,
        ids: &MxArray,
        seq_len: u32,
        first_logical_position: u32,
        is_prefill: bool,
        settle: Option<MusePagedSettle>,
        mut tap: Option<&mut DsparkTap<'_>>,
        compute_normed_last_only: Option<bool>,
    ) -> Result<Option<MxArray>> {
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(ids)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let decode_stripes = if is_prefill {
            None
        } else {
            self.single_row_grouped_stripes(
                first_logical_position.saturating_add(seq_len),
                &hidden,
            )?
        };
        let _plan_scope = decode_stripes.map(|(stripes, max_stripes)| {
            crate::engine::decode_tuning::PlanScope::enter(super::decode_tuning::override_plan(
                crate::engine::decode_tuning::DecodePlan {
                    early_layers: 0,
                    grouped_stripes: Some(stripes),
                },
                max_stripes,
            ))
        });

        let n_layers = self.layers.len();
        let normed_out = if n_layers == 0 {
            if let Some(last_only) = compute_normed_last_only {
                let h = if last_only {
                    let s = hidden.shape_at(1)?;
                    hidden.slice_axis(1, s - 1, s)?
                } else {
                    hidden
                };
                Some(self.final_norm.forward(&h)?)
            } else {
                None
            }
        } else {
            // Helper closure to look up `(route, window)` cleanly without borrowing `self.layers`.
            let get_route_window = |paged: &MusePagedRuntime,
                                    index: usize|
             -> Result<(LayerKVCacheRoute, PagedWindowSlot)> {
                let route = paged.routes.get(index).ok_or_else(|| {
                    Error::from_reason(format!("Muse-Glimmer paged route missing layer {index}"))
                })?;
                let windows = if is_prefill {
                    &paged.prefill_windows
                } else {
                    &paged.decode_windows
                };
                let window = *windows.get(route.group_id).ok_or_else(|| {
                    Error::from_reason(format!(
                        "Muse-Glimmer paged window missing group {}",
                        route.group_id
                    ))
                })?;
                Ok((route.clone(), window))
            };

            let last_idx = n_layers - 1;
            let wants_last_tap = tap
                .as_deref()
                .is_some_and(|t| t.layer_ids.contains(&last_idx));
            let skip_last_post =
                is_prefill && compute_normed_last_only.is_none() && !wants_last_tap;
            let trim_last_row = is_prefill
                && compute_normed_last_only == Some(true)
                && !wants_last_tap
                && seq_len > 1;

            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let _prefill_chunk_scope = if is_prefill {
                let has_rope = self
                    .config
                    .text_config
                    .layer_kinds
                    .contains(&LayerKind::Sliding);
                Some(PrefillChunkScopeGuard::enter(
                    layer0.attention.build_prefill_chunk_cache(
                        first_logical_position,
                        seq_len as usize,
                        has_rope,
                    )?,
                ))
            } else {
                None
            };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending: Option<MusePendingPostFfn> = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime disappeared"))?;
                let (route, window) = get_route_window(paged, 0)?;
                let paged_idx = u32::try_from(route.physical_layer_ordinal).map_err(|_| {
                    Error::from_reason("Muse-Glimmer paged layer ordinal exceeds u32::MAX")
                })?;
                let adapter = paged
                    .coordinator
                    .adapter_mut(route.group_id)
                    .map_err(Error::from_reason)?;
                if last_idx == 0 && skip_last_post {
                    layer0.forward_paged_prefill_pre_normed_kv_only(
                        &normed0,
                        adapter,
                        paged_idx,
                        first_logical_position,
                    )?;
                    None
                } else if last_idx == 0 && trim_last_row {
                    Some(layer0.forward_paged_prefill_pre_normed_pending_last_only(
                        &hidden,
                        &normed0,
                        adapter,
                        paged_idx,
                        first_logical_position,
                        first_logical_position,
                        window,
                    )?)
                } else {
                    Some(layer0.forward_paged_pre_normed_pending(
                        &hidden,
                        &normed0,
                        adapter,
                        paged_idx,
                        first_logical_position,
                        first_logical_position,
                        is_prefill,
                        window,
                    )?)
                }
            };

            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let prev_pending = pending.as_ref().ok_or_else(|| {
                    Error::from_reason("Muse-Glimmer paged layer loop missing pending state")
                })?;
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(prev_pending, curr_layer.input_layernorm())?;
                if let Some(t) = tap.as_deref_mut()
                    && t.layer_ids.contains(&(index - 1))
                {
                    t.captured.push(prev_out.clone());
                }
                if is_prefill {
                    maybe_submit_muse_prefill_layer(
                        index - 1,
                        n_layers,
                        &[&prev_out, &next_normed],
                    )?;
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime disappeared"))?;
                let (route, window) = get_route_window(paged, index)?;
                let paged_idx = u32::try_from(route.physical_layer_ordinal).map_err(|_| {
                    Error::from_reason("Muse-Glimmer paged layer ordinal exceeds u32::MAX")
                })?;
                let adapter = paged
                    .coordinator
                    .adapter_mut(route.group_id)
                    .map_err(Error::from_reason)?;
                if index == last_idx && skip_last_post {
                    curr_layer.forward_paged_prefill_pre_normed_kv_only(
                        &next_normed,
                        adapter,
                        paged_idx,
                        first_logical_position,
                    )?;
                    pending = None;
                } else if index == last_idx && trim_last_row {
                    pending = Some(
                        curr_layer.forward_paged_prefill_pre_normed_pending_last_only(
                            &prev_out,
                            &next_normed,
                            adapter,
                            paged_idx,
                            first_logical_position,
                            first_logical_position,
                            window,
                        )?,
                    );
                } else {
                    pending = Some(curr_layer.forward_paged_pre_normed_pending(
                        &prev_out,
                        &next_normed,
                        adapter,
                        paged_idx,
                        first_logical_position,
                        first_logical_position,
                        is_prefill,
                        window,
                    )?);
                }
            }

            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };

            match compute_normed_last_only {
                None => {
                    if wants_last_tap {
                        let last_pending = pending.as_ref().ok_or_else(|| {
                            Error::from_reason(
                                "Muse-Glimmer paged layer loop missing final pending state",
                            )
                        })?;
                        let last_h = last_layer.finish_post_ffn(last_pending)?;
                        if let Some(t) = tap.as_deref_mut() {
                            t.captured.push(last_h);
                        }
                    }
                    None
                }
                Some(last_only) => {
                    let last_pending = pending.as_ref().ok_or_else(|| {
                        Error::from_reason(
                            "Muse-Glimmer paged layer loop missing final pending state",
                        )
                    })?;
                    if last_only && !wants_last_tap {
                        let tail = last_pending.slice_last_token()?;
                        let (_last_h, normed) =
                            last_layer.fuse_post_ffn_with_next_norm(&tail, &self.final_norm)?;
                        Some(normed)
                    } else {
                        let (last_h, normed_full) = last_layer
                            .fuse_post_ffn_with_next_norm(last_pending, &self.final_norm)?;
                        if wants_last_tap && let Some(t) = tap {
                            t.captured.push(last_h);
                        }
                        if last_only {
                            let s = normed_full.shape_at(1)?;
                            Some(normed_full.slice_axis(1, s - 1, s)?)
                        } else {
                            Some(normed_full)
                        }
                    }
                }
            }
        };

        if let Some(settle) = settle {
            self.settle_paged_kv_step(self.active_paged_seq, settle)?;
        }
        Ok(normed_out)
    }

    /// Legacy raw-hidden entry point preserved for `run_paged_layer_loop_for_test`
    /// and any caller that needs the pre-`final_norm` hidden state directly.
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub(crate) fn run_paged_layer_loop(
        &mut self,
        tokens: &[u32],
        first_logical_position: u32,
        is_prefill: bool,
        settle: MusePagedSettle,
        mut tap: Option<&mut DsparkTap<'_>>,
    ) -> Result<MxArray> {
        if tokens.is_empty() {
            return Err(Error::from_reason(
                "Muse-Glimmer paged forward requires at least one token",
            ));
        }
        validate_paged_tap_layer_ids(tap.as_deref(), self.layers.len())?;
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .record_tokens_all(self.active_paged_seq, tokens)
            .map_err(Error::from_reason)?;
        let ids = MxArray::from_uint32(tokens, &[1, tokens.len() as i64])?;
        let mut hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(&ids)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let decode_stripes = if is_prefill {
            None
        } else {
            self.single_row_grouped_stripes(
                first_logical_position.saturating_add(tokens.len() as u32),
                &hidden,
            )?
        };
        let _plan_scope = decode_stripes.map(|(stripes, max_stripes)| {
            crate::engine::decode_tuning::PlanScope::enter(super::decode_tuning::override_plan(
                crate::engine::decode_tuning::DecodePlan {
                    early_layers: 0,
                    grouped_stripes: Some(stripes),
                },
                max_stripes,
            ))
        });
        let n_layers = self.layers.len();
        if n_layers > 0 {
            let get_route_window = |paged: &MusePagedRuntime,
                                    index: usize|
             -> Result<(LayerKVCacheRoute, PagedWindowSlot)> {
                let route = paged.routes.get(index).ok_or_else(|| {
                    Error::from_reason(format!("Muse-Glimmer paged route missing layer {index}"))
                })?;
                let windows = if is_prefill {
                    &paged.prefill_windows
                } else {
                    &paged.decode_windows
                };
                let window = *windows.get(route.group_id).ok_or_else(|| {
                    Error::from_reason(format!(
                        "Muse-Glimmer paged window missing group {}",
                        route.group_id
                    ))
                })?;
                Ok((route.clone(), window))
            };
            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let _prefill_chunk_scope = if is_prefill {
                let has_rope = self
                    .config
                    .text_config
                    .layer_kinds
                    .contains(&LayerKind::Sliding);
                Some(PrefillChunkScopeGuard::enter(
                    layer0.attention.build_prefill_chunk_cache(
                        first_logical_position,
                        tokens.len(),
                        has_rope,
                    )?,
                ))
            } else {
                None
            };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime disappeared"))?;
                let (route, window) = get_route_window(paged, 0)?;
                let adapter = paged
                    .coordinator
                    .adapter_mut(route.group_id)
                    .map_err(Error::from_reason)?;
                layer0.forward_paged_pre_normed_pending(
                    &hidden,
                    &normed0,
                    adapter,
                    u32::try_from(route.physical_layer_ordinal).map_err(|_| {
                        Error::from_reason("Muse-Glimmer paged layer ordinal exceeds u32::MAX")
                    })?,
                    first_logical_position,
                    first_logical_position,
                    is_prefill,
                    window,
                )?
            };
            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(&pending, curr_layer.input_layernorm())?;
                if let Some(t) = tap.as_deref_mut()
                    && t.layer_ids.contains(&(index - 1))
                {
                    t.captured.push(prev_out.clone());
                }
                if is_prefill {
                    maybe_submit_muse_prefill_layer(
                        index - 1,
                        n_layers,
                        &[&prev_out, &next_normed],
                    )?;
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime disappeared"))?;
                let (route, window) = get_route_window(paged, index)?;
                let adapter = paged
                    .coordinator
                    .adapter_mut(route.group_id)
                    .map_err(Error::from_reason)?;
                pending = curr_layer.forward_paged_pre_normed_pending(
                    &prev_out,
                    &next_normed,
                    adapter,
                    u32::try_from(route.physical_layer_ordinal).map_err(|_| {
                        Error::from_reason("Muse-Glimmer paged layer ordinal exceeds u32::MAX")
                    })?,
                    first_logical_position,
                    first_logical_position,
                    is_prefill,
                    window,
                )?;
            }
            let last_idx = n_layers - 1;
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(last_idx) };
            hidden = last_layer.finish_post_ffn(&pending)?;
            if let Some(t) = tap
                && t.layer_ids.contains(&last_idx)
            {
                t.captured.push(hidden.clone());
            }
        }
        self.settle_paged_kv_step(self.active_paged_seq, settle)?;
        Ok(hidden)
    }

    /// Collect all dirty, not-yet-available native KV pool write arrays across
    /// every KV group without clearing their `dirty` marks, so callers can
    /// submit them asynchronously (or batch them with logits/draft-window evals)
    /// while preserving full synchronization safety for any later host readback,
    /// sliding-window prune, or pool resize.
    pub(crate) fn collect_pending_pool_write_arrays(&self) -> Vec<MxArray> {
        let Some(rt) = self.paged.as_ref() else {
            return Vec::new();
        };
        let mut arrays = Vec::new();
        for gid in 0..rt.coordinator.groups().len() {
            if let Ok(adapter) = rt.coordinator.adapter(gid) {
                arrays.extend(adapter.pending_pool_write_arrays_for_eval());
            }
        }
        arrays
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn collect_dirty_pending_pool_write_arrays_for_test(&self) -> Vec<MxArray> {
        let Some(rt) = self.paged.as_ref() else {
            return Vec::new();
        };
        let mut arrays = Vec::new();
        for gid in 0..rt.coordinator.groups().len() {
            if let Ok(adapter) = rt.coordinator.adapter(gid) {
                arrays.extend(adapter.dirty_pending_pool_write_arrays_for_test());
            }
        }
        arrays
    }

    /// Collect dirty, not-yet-available native KV pool write arrays for Group 0
    /// (Full attention) ONLY without clearing its `dirty` marks.
    pub(crate) fn collect_full_pending_pool_write_arrays(&self) -> Vec<MxArray> {
        let Some(rt) = self.paged.as_ref() else {
            return Vec::new();
        };
        rt.coordinator
            .full_adapter()
            .pending_pool_write_arrays_for_eval()
    }

    /// Collect dirty, not-yet-available native KV pool write arrays for Group 1
    /// (SWA) ONLY without clearing its `dirty` marks.
    pub(crate) fn collect_sliding_pending_pool_write_arrays(&self) -> Vec<MxArray> {
        let Some(rt) = self.paged.as_ref() else {
            return Vec::new();
        };
        rt.coordinator
            .sliding_adapter()
            .map_or_else(Vec::new, |swa| swa.pending_pool_write_arrays_for_eval())
    }

    /// Clear `dirty` marks across every KV group after a batched `eval_arrays`
    /// covering `collect_pending_pool_write_arrays()` has completed.
    pub(crate) fn mark_all_pending_pool_writes_submitted(&mut self) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        let num_groups = rt.coordinator.groups().len();
        for gid in 0..num_groups {
            if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                adapter.mark_pending_pool_writes_submitted();
            }
        }
    }

    /// Clear `dirty` marks on Group 1 (SWA) after an `eval_arrays` covering
    /// `collect_sliding_pending_pool_write_arrays()` has completed.
    pub(crate) fn mark_sliding_pending_pool_writes_submitted(&mut self) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        if let Some(swa) = rt.coordinator.sliding_adapter_mut() {
            swa.mark_pending_pool_writes_submitted();
        }
    }

    /// Submit pending KV pool writes asynchronously on Metal/CUDA (leaving
    /// `dirty = true` so any later host readback, prune, or pool grow waits
    /// until GPU completion if still in flight).
    pub(crate) fn submit_pending_pool_writes_async(&self, context: &str) -> Result<()> {
        let arrays = self.collect_pending_pool_write_arrays();
        if arrays.is_empty() {
            return Ok(());
        }
        let refs: Vec<&MxArray> = arrays.iter().collect();
        if crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available()
        {
            MxArray::async_eval_arrays_with_context(&refs, context)
        } else {
            MxArray::eval_arrays_with_context(&refs, context)
        }
    }

    /// Submit Group 0 (Full attention) pending KV pool writes asynchronously on
    /// Metal/CUDA (leaving `dirty = true` for host-readback / grow safety).
    pub(crate) fn submit_full_pending_pool_writes_async(&self, context: &str) -> Result<()> {
        let arrays = self.collect_full_pending_pool_write_arrays();
        if arrays.is_empty() {
            return Ok(());
        }
        let refs: Vec<&MxArray> = arrays.iter().collect();
        if crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available()
        {
            MxArray::async_eval_arrays_with_context(&refs, context)
        } else {
            MxArray::eval_arrays_with_context(&refs, context)
        }
    }

    /// Evaluate pending KV pool writes across ALL KV groups in ONE batched
    /// `eval_arrays_with_context` call (instead of serial per-group drains) and
    /// clear `dirty` marks across every group.
    pub(crate) fn eval_pending_pool_writes_batched_all(&mut self, context: &str) -> Result<()> {
        let arrays = self.collect_pending_pool_write_arrays();
        if !arrays.is_empty() {
            let refs: Vec<&MxArray> = arrays.iter().collect();
            MxArray::eval_arrays_with_context(&refs, context)?;
        }
        self.mark_all_pending_pool_writes_submitted();
        Ok(())
    }

    /// True when any mid-step/paused prefill run or open speculative verify wave
    /// is currently active and must not have KV extents shrunk underneath it.
    pub(crate) fn has_active_mid_step_state(&self) -> bool {
        !self.prefill_runs.is_empty()
            || self.open_multi_lane_tree.is_some()
            || self.scheduled_dflash_verify.is_some()
            || self
                .scheduled_dflash_states
                .values()
                .any(|s| s.has_open_verify())
    }

    /// Release any cached CUDA dense-prefill copies held by the decoder layers,
    /// `lm_head`, and optional draft model projections.
    pub(crate) fn clear_cuda_dense_prefill(&self) {
        for layer in &self.layers {
            layer.clear_cuda_dense_prefill();
        }
        if let Some(lm_head) = &self.lm_head {
            lm_head.clear_cuda_dense_prefill();
        }
        if let Some(dflash2) = &self.dflash2 {
            dflash2.clear_cuda_dense_prefill();
        }
        if let Some(dflash) = &self.dflash {
            dflash.clear_cuda_dense_prefill();
        }
    }

    /// Unmap completely free tail CUDA VMM extents above `runway_blocks` across
    /// every KV group (Group 0 Global + Group 1 SWA) without evicting warm cached
    /// prefixes (`evict_cached = false`).
    ///
    /// Raw helper NOT gated on `!exclusive_turn_active` so explicit
    /// `reset_caches(ResetScope::Command)` inside `execute_chat_barrier` can
    /// shrink both groups immediately after `release_all_and_purge()`.
    pub(crate) fn release_vmm_pool_extents_all_groups(&mut self) -> u64 {
        let Some(paged) = self.paged.as_mut() else {
            return 0;
        };
        let num_groups = paged.coordinator.groups().len();
        let mut total_freed = 0u64;
        for gid in 0..num_groups {
            let Ok(adapter) = paged.coordinator.adapter_mut(gid) else {
                continue;
            };
            if !adapter.layer_kv_pool().has_vmm_planes() {
                continue;
            }
            let want = adapter.pool_allocated_bytes().unwrap_or(0);
            if want == 0 {
                continue;
            }
            total_freed = total_freed.saturating_add(adapter.try_release_pool_extents(want, false));
        }
        if total_freed > 0 {
            tracing::debug!(
                target: "mlx_core::muse_glimmer::memory",
                released_pool_bytes = total_freed,
                "unmapped free tail CUDA VMM KV extents across Muse-Glimmer KV groups"
            );
        }
        total_freed
    }

    /// Pressure-gated idle CUDA reclaim: zero-overhead no-op whenever VRAM is
    /// plentiful (`!cuda_memory_pressure_is_tight_now()`), on Metal/CPU, or while
    /// any turn, active scheduled sequence, prefill run, or open verify wave is
    /// still in flight.
    ///
    /// When idle and tight, unmaps free tail CUDA VMM extents across both KV
    /// groups without evicting warm cached prefixes, clears prefill workspaces
    /// and cached CUDA dense-prefill copies, and trims MLX's idle CUDA buffer
    /// cache.
    pub(crate) fn maybe_trim_cuda_on_idle(&mut self) {
        if !crate::array::cuda_memory_pressure_is_tight_now() {
            return;
        }
        if self
            .paged
            .as_ref()
            .is_some_and(|rt| rt.exclusive_turn_active || !rt.active_scheduled_seqs.is_empty())
        {
            return;
        }
        if self.has_active_mid_step_state() {
            return;
        }
        self.release_vmm_pool_extents_all_groups();
        if let Some(rt) = self.paged.as_mut() {
            rt.coordinator.clear_prefill_workspaces_all();
        }
        self.clear_cuda_dense_prefill();
        let _ = crate::array::trim_cuda_cache_on_idle();
    }

    /// True when Group 1 (SWA) has at least one unpruned physical block strictly
    /// before `basis_tokens.saturating_sub(sliding_window)` eligible for pruning.
    ///
    /// Runs in O(1) without scanning the full block table: SWA blocks are never
    /// shared across slots except for the single adapter-owned `null_block`
    /// written monotonically into retired prefix slots `[0..first_live_block)`.
    pub(crate) fn has_prunable_sliding_blocks(&self, seq_id: SeqId, basis_tokens: u32) -> bool {
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        let Some(swa) = rt.coordinator.sliding_adapter() else {
            return false;
        };
        let sw = swa.sliding_window();
        let bs = swa.block_size().max(1);
        if sw == 0 || basis_tokens <= sw {
            return false;
        }
        let first_live_block = basis_tokens.saturating_sub(sw) / bs;
        if first_live_block == 0 {
            return false;
        }
        let Some(table) = swa.block_table_for(seq_id) else {
            return false;
        };
        let blocks = table.blocks();
        let replace_count = (first_live_block as usize).min(blocks.len());
        if replace_count == 0 {
            return false;
        }
        if replace_count >= 2 {
            // Two distinct logical slots in an SWA block table share a physical
            // `block_id` iff both hold `null_block`, and pruning retires a
            // contiguous prefix `[0..P)`.
            blocks[0].block_id != blocks[replace_count - 1].block_id
        } else {
            // `BlockAllocator::allocated` + `table[0]` = 2 strong refs for a live
            // unshared SWA block; `adapter.null_block` adds a 3rd ref for `null_block`.
            Arc::strong_count(&blocks[0]) <= 2
        }
    }

    /// True when Group 1 (SWA) currently has at least `needed_blocks` immediately
    /// free blocks without needing a prune or pool extent grow.
    pub(crate) fn swa_has_free_headroom(&self, needed_blocks: u32) -> bool {
        let Some(rt) = self.paged.as_ref() else {
            return false;
        };
        let Some(swa) = rt.coordinator.sliding_adapter() else {
            return true;
        };
        swa.block_telemetry()
            .ok()
            .is_some_and(|tel| tel.free_blocks >= needed_blocks)
    }

    /// Evaluate pending pool writes ONLY for Group 1 (SWA), capture any legacy
    /// sliding cold checkpoints, and prune expired Group 1 blocks — NEVER
    /// forcing a blocking GPU drain on Group 0 (Full attention), which never
    /// prunes SWA blocks.
    pub(crate) fn settle_sliding_kv_only(
        &mut self,
        seq_id: SeqId,
        settle: MusePagedSettle,
    ) -> Result<()> {
        {
            let coordinator = &mut self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
                .coordinator;
            if let Some(swa) = coordinator.sliding_adapter_mut() {
                swa.eval_pending_pool_writes().map_err(Error::from_reason)?;
            }
        }
        let committed_tokens = match settle {
            MusePagedSettle::Cursor => None,
            MusePagedSettle::Committed(tokens) => Some(tokens),
        };
        self.remember_sliding_cold_checkpoints_at_frontier(seq_id, committed_tokens)?;
        let coordinator = &mut self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator;
        match committed_tokens {
            None => coordinator.prune_sliding_all(seq_id),
            Some(committed) => coordinator.prune_sliding_all_committed(seq_id, committed),
        }
        .map(|_| ())
        .map_err(Error::from_reason)
    }

    /// Verify-commit KV settle for 1D speculative verify (`MuseSpecPagedCache::settle_committed`).
    ///
    /// When async GPU overlap is available (Metal / CUDA):
    /// - NEVER synchronously drains Group 0 (Full attention) here; pending pool
    ///   writes submit asynchronously in the single end-of-commit `async_eval`.
    /// - Only settles Group 1 (SWA) via [`Self::settle_sliding_kv_only`] when
    ///   legacy cold sidecar rungs are active OR Group 1 has prunable expired
    ///   blocks without sufficient free headroom across all active sequences.
    pub(crate) fn settle_paged_kv_step_for_verify_commit(
        &mut self,
        seq_id: SeqId,
        committed: u32,
    ) -> Result<()> {
        if !(crate::accelerator::supports_async_overlap()
            || crate::accelerator::cuda_ops_available())
        {
            return self.settle_paged_kv_step(seq_id, MusePagedSettle::Committed(committed));
        }
        let (uses_state_disk, bs, active_seqs) =
            self.paged.as_ref().map_or((false, 16u32, 0usize), |rt| {
                (
                    rt.uses_state_disk(),
                    rt.coordinator.full_adapter().block_size().max(1),
                    rt.active_scheduled_seqs.len(),
                )
            });
        let max_verify_rows = if crate::accelerator::cuda_ops_available() {
            32u32
        } else {
            crate::models::qwen3_5::verify_tree::MAX_TREE_NODES as u32
        };
        let per_seq_headroom = max_verify_rows.div_ceil(bs.max(1)).saturating_add(2);
        let needed_headroom = per_seq_headroom.saturating_mul(active_seqs.max(1) as u32);
        let needs_legacy_cold = !uses_state_disk && !self.cold_anchor_rungs().is_empty();
        let needs_swa_prune = needs_legacy_cold
            || (self.has_prunable_sliding_blocks(seq_id, committed)
                && !self.swa_has_free_headroom(needed_headroom));
        if needs_swa_prune {
            self.settle_sliding_kv_only(seq_id, MusePagedSettle::Committed(committed))?;
        }
        Ok(())
    }

    /// Evaluate pending pool writes (in ONE batched GPU eval across all KV groups),
    /// capture cold checkpoints / rungs, and prune sliding groups.
    pub(crate) fn settle_paged_kv_step(
        &mut self,
        seq_id: SeqId,
        settle: MusePagedSettle,
    ) -> Result<()> {
        if self.paged.is_none() {
            return Err(Error::from_reason(
                "Muse-Glimmer paged runtime is unavailable",
            ));
        }
        self.eval_pending_pool_writes_batched_all("muse_settle_paged_kv_step")?;
        let committed_tokens = match settle {
            MusePagedSettle::Cursor => None,
            MusePagedSettle::Committed(tokens) => Some(tokens),
        };
        self.remember_sliding_cold_checkpoints_at_frontier(seq_id, committed_tokens)?;
        let coordinator = &mut self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator;
        match committed_tokens {
            None => coordinator.prune_sliding_all(seq_id),
            Some(committed) => coordinator.prune_sliding_all_committed(seq_id, committed),
        }
        .map(|_| ())
        .map_err(Error::from_reason)
    }

    /// Prefill one paged slice, skipping `final_norm` + `lm_head` whenever `!compute_logits`.
    pub(crate) fn run_paged_prefill_slice_opt(
        &mut self,
        tokens: &[u32],
        first_logical_position: u32,
        compute_logits: bool,
        tap: Option<&mut DsparkTap<'_>>,
    ) -> Result<Option<MxArray>> {
        if tokens.is_empty() {
            return Err(Error::from_reason(
                "Muse-Glimmer paged prefill slice requires at least one token",
            ));
        }
        validate_paged_tap_layer_ids(tap.as_deref(), self.layers.len())?;
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .record_tokens_all(self.active_paged_seq, tokens)
            .map_err(Error::from_reason)?;
        let ids = MxArray::from_uint32(tokens, &[1, tokens.len() as i64])?;
        let end_pos = first_logical_position.saturating_add(tokens.len() as u32);
        let async_gpu = crate::accelerator::supports_async_overlap()
            || crate::accelerator::cuda_ops_available();
        let (uses_state_disk, bs, active_seqs, chunk_tokens) = self.paged.as_ref().map_or(
            (
                false,
                16u32,
                0usize,
                super::memory::default_prefill_chunk_rows(),
            ),
            |rt| {
                (
                    rt.uses_state_disk(),
                    rt.coordinator.full_adapter().block_size().max(1),
                    rt.active_scheduled_seqs.len(),
                    u32::try_from(rt.prefill_chunk_size)
                        .unwrap_or(u32::MAX)
                        .max(1),
                )
            },
        );
        let async_non_final = !compute_logits && uses_state_disk && async_gpu;
        let next_chunk_blocks = chunk_tokens.max(tokens.len() as u32).div_ceil(bs);
        let needed_headroom = next_chunk_blocks.saturating_mul(active_seqs.max(1) as u32);
        let need_prune = self.has_prunable_sliding_blocks(self.active_paged_seq, end_pos)
            && !self.swa_has_free_headroom(needed_headroom);
        let normed = self.run_paged_layer_loop_normed(
            &ids,
            tokens.len() as u32,
            first_logical_position,
            true,
            (!async_non_final).then_some(MusePagedSettle::Cursor),
            tap,
            compute_logits.then_some(true),
        )?;
        if async_non_final {
            if !need_prune {
                self.submit_pending_pool_writes_async("muse_paged_prefill_slice_async")?;
            } else {
                // Only settle Group 1 (SWA) before pruning expired SWA blocks,
                // keeping Group 0 (Full INT8) writes completely async.
                if let Some(rt) = self.paged.as_mut()
                    && let Some(swa) = rt.coordinator.sliding_adapter_mut()
                {
                    swa.eval_pending_pool_writes().map_err(Error::from_reason)?;
                }
                self.submit_full_pending_pool_writes_async("muse_paged_prefill_slice_full_async")?;
                self.settle_sliding_kv_only(self.active_paged_seq, MusePagedSettle::Cursor)?;
            }
        }
        match normed {
            Some(n) => self
                .project_logits_from_normed(&n)?
                .squeeze(Some(&[0, 1]))
                .map(Some),
            None => Ok(None),
        }
    }

    /// Single-token paged decode step: does NOT drain the GPU pipeline before `lm_head`!
    fn run_paged_decode_step_for(&mut self, seq_id: SeqId, token: u32) -> Result<MxArray> {
        self.set_active_paged_owner(seq_id);
        let position = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .request_token_count_all(seq_id)
            .map_err(Error::from_reason)?;
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .record_tokens_all(seq_id, &[token])
            .map_err(Error::from_reason)?;
        let ids = MxArray::from_uint32(&[token], &[1, 1])?;
        let normed = self
            .run_paged_layer_loop_normed(&ids, 1, position, false, None, None, Some(false))?
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged decode produced no hidden"))?;
        self.project_logits_from_normed(&normed)
    }

    /// Single-token pure-greedy paged decode step returning `[1]` Int32 argmax ID directly!
    fn run_paged_decode_step_greedy_for(&mut self, seq_id: SeqId, token: u32) -> Result<MxArray> {
        self.set_active_paged_owner(seq_id);
        let position = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .request_token_count_all(seq_id)
            .map_err(Error::from_reason)?;
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .record_tokens_all(seq_id, &[token])
            .map_err(Error::from_reason)?;
        let ids = MxArray::from_uint32(&[token], &[1, 1])?;
        let normed = self
            .run_paged_layer_loop_normed(&ids, 1, position, false, None, None, Some(false))?
            .ok_or_else(|| {
                Error::from_reason("Muse-Glimmer paged greedy decode produced no hidden")
            })?;
        self.project_logits_greedy_argmax(&normed)
    }

    /// Submit-ahead lazy-token paged decode step (`PIPELINED = true`): records placeholder
    /// `u32::MAX` (rolled back automatically on error), builds the forward from the lazy
    /// `[1, 1]` `input_ids` without draining the GPU before `lm_head`.
    fn run_paged_decode_step_lazy_for(
        &mut self,
        seq_id: SeqId,
        input_ids: &MxArray,
    ) -> Result<MxArray> {
        self.set_active_paged_owner(seq_id);
        let position = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .request_token_count_all(seq_id)
            .map_err(Error::from_reason)?;
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .record_tokens_all(seq_id, &[u32::MAX])
            .map_err(Error::from_reason)?;
        let res = (|| -> Result<MxArray> {
            let normed = self
                .run_paged_layer_loop_normed(
                    input_ids,
                    1,
                    position,
                    false,
                    None,
                    None,
                    Some(false),
                )?
                .ok_or_else(|| {
                    Error::from_reason("Muse-Glimmer lazy paged decode produced no hidden")
                })?;
            self.project_logits_from_normed(&normed)
        })();
        if res.is_err()
            && let Some(paged) = self.paged.as_mut()
        {
            let _ = paged.coordinator.rollback_last_tokens_all(seq_id, 1);
        }
        res
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn run_paged_decode_step_batched(
        &mut self,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        self.run_paged_decode_step_batched_impl(rows, false)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.run_paged_decode_step_batched_impl(rows, false)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn run_paged_decode_step_batched_greedy(
        &mut self,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        self.run_paged_decode_step_batched_impl(rows, true)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn run_paged_decode_step_batched_greedy(
        &mut self,
        rows: &[(SeqId, u32)],
    ) -> Result<MxArray> {
        self.run_paged_decode_step_batched_impl(rows, true)
    }

    fn run_paged_decode_step_batched_impl(
        &mut self,
        rows: &[(SeqId, u32)],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        if rows.is_empty() {
            return Err(Error::from_reason(
                "Muse-Glimmer batched decode requires at least one row",
            ));
        }
        let planned = {
            let paged = self
                .paged
                .as_ref()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?;
            let planned = rows
                .iter()
                .map(|&(seq_id, _)| {
                    paged
                        .coordinator
                        .request_token_count_all(seq_id)
                        .map(|position| (seq_id, position))
                        .map_err(Error::from_reason)
                })
                .collect::<Result<Vec<_>>>()?;
            let wave: Vec<(SeqId, u32)> = rows.iter().map(|&(seq_id, _)| (seq_id, 1)).collect();
            paged
                .coordinator
                .check_wave_fits_all(&wave)
                .map_err(|error| {
                    Error::from_reason(format!("Muse-Glimmer batched token record: {error}"))
                })?;
            planned
        };
        let mut recorded = Vec::new();
        for &(seq_id, token) in rows {
            let result = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("checked Muse paged runtime"))?
                .coordinator
                .record_tokens_all(seq_id, &[token]);
            if let Err(error) = result {
                for recorded_seq in recorded.into_iter().rev() {
                    let _ = self
                        .paged
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("checked Muse paged runtime"))?
                        .coordinator
                        .rollback_last_tokens_all(recorded_seq, 1);
                }
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer batched token record failed for sequence {seq_id}: {error}"
                )));
            }
            recorded.push(seq_id);
        }
        self.decode_timing = None;
        let ids = rows.iter().map(|&(_, token)| token).collect::<Vec<_>>();
        let input = MxArray::from_uint32(&ids, &[rows.len() as i64, 1])?;
        let hidden = rms_norm_unscaled(
            &self.embed_tokens.forward(&input)?,
            self.config.text_config.rms_norm_eps,
        )?;
        let mut plan = crate::engine::decode_tuning::DecodePlan::default();
        let context = planned[0].1.saturating_add(1);
        if rows.len() == 1
            && let Some((stripes, max_stripes)) =
                self.single_row_grouped_stripes(context, &hidden)?
        {
            plan = self.decode_tuning.begin(context, self.layers.len(), true);
            plan.grouped_stripes = Some(stripes);
            self.decode_timing = Some(Instant::now());
            let overridden = super::decode_tuning::override_plan(plan, max_stripes);
            if overridden != plan {
                self.decode_timing = None;
            }
            plan = overridden;
        }
        let _plan_scope = crate::engine::decode_tuning::PlanScope::enter(plan);

        let n_layers = self.layers.len();
        let normed_final = if n_layers == 0 {
            self.final_norm.forward(&hidden)?
        } else {
            let layer0: &MuseGlimmerDecoderLayer = unsafe { &*self.layers.as_ptr() };
            let normed0 = layer0.input_layernorm().forward(&hidden)?;
            let mut pending = {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("checked Muse paged runtime"))?;
                let route = paged.routes[0].clone();
                let window = paged.decode_windows[route.group_id];
                let adapter = paged
                    .coordinator
                    .adapter_mut(route.group_id)
                    .map_err(Error::from_reason)?;
                layer0.forward_paged_batched_pre_normed_pending(
                    &hidden,
                    &normed0,
                    adapter,
                    u32::try_from(route.physical_layer_ordinal).map_err(|_| {
                        Error::from_reason("Muse-Glimmer paged layer ordinal exceeds u32::MAX")
                    })?,
                    &planned,
                    window,
                    self.row_exact_decode_projections,
                )?
            };
            for index in 1..n_layers {
                let prev_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index - 1) };
                let curr_layer: &MuseGlimmerDecoderLayer =
                    unsafe { &*self.layers.as_ptr().add(index) };
                let (prev_out, next_normed) = prev_layer
                    .fuse_post_ffn_with_next_norm(&pending, curr_layer.input_layernorm())?;
                if (index - 1) < plan.early_layers {
                    MxArray::async_eval_arrays(&[&prev_out, &next_normed]);
                }
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("checked Muse paged runtime"))?;
                let route = paged.routes[index].clone();
                let window = paged.decode_windows[route.group_id];
                let adapter = paged
                    .coordinator
                    .adapter_mut(route.group_id)
                    .map_err(Error::from_reason)?;
                pending = curr_layer.forward_paged_batched_pre_normed_pending(
                    &prev_out,
                    &next_normed,
                    adapter,
                    u32::try_from(route.physical_layer_ordinal).map_err(|_| {
                        Error::from_reason("Muse-Glimmer paged layer ordinal exceeds u32::MAX")
                    })?,
                    &planned,
                    window,
                    self.row_exact_decode_projections,
                )?;
            }
            let last_layer: &MuseGlimmerDecoderLayer =
                unsafe { &*self.layers.as_ptr().add(n_layers - 1) };
            let (_last_h, normed) =
                last_layer.fuse_post_ffn_with_next_norm(&pending, &self.final_norm)?;
            normed
        };

        let out = if greedy_argmax {
            if self.row_exact_decode_projections && rows.len() > 1 {
                super::row_exact::forward_rows_independently(&normed_final, |row| {
                    self.project_logits_greedy_argmax(row)
                })
            } else {
                self.project_logits_greedy_argmax(&normed_final)
            }
        } else if self.row_exact_decode_projections && rows.len() > 1 {
            super::row_exact::forward_rows_independently(&normed_final, |row| {
                self.project_logits_from_normed(row)
            })
        } else {
            self.project_logits_from_normed(&normed_final)
        }?;
        if plan.early_layers > 0 {
            MxArray::async_eval_arrays(&[&out]);
        }
        Ok(out)
    }
}

/// Effective Muse-Glimmer uncontended paged-prefill flush cadence:
/// honors `MLX_PAGED_PREFILL_EVAL_INTERVAL` when explicitly set, defaults to
/// `13` on CUDA (`52 / 13 = 4` flushes instead of 7), and preserves
/// `paged_prefill_eval_interval()` (`8`) off CUDA.
#[inline]
fn muse_paged_prefill_eval_interval() -> i32 {
    static ENV_OVERRIDE: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    let explicit = *ENV_OVERRIDE.get_or_init(|| {
        std::env::var("MLX_PAGED_PREFILL_EVAL_INTERVAL")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&n| n > 0)
    });
    if let Some(n) = explicit {
        return n;
    }
    if crate::accelerator::cuda_ops_available() {
        13
    } else {
        crate::array::paged_prefill_eval_interval()
    }
}

/// Non-blocking periodic layer flush for paged prefill on Metal and CUDA
/// (eliminates blocking GPU drains + allocator trims mid-chunk), keeping the
/// synchronous fallback only off-Metal/off-CUDA.
#[inline]
pub(crate) fn maybe_submit_muse_prefill_layer(
    layer_idx: usize,
    num_layers: usize,
    arrays: &[&MxArray],
) -> Result<()> {
    if layer_idx + 1 >= num_layers {
        return Ok(());
    }
    let interval = muse_paged_prefill_eval_interval();
    if interval <= 0 || !(layer_idx + 1).is_multiple_of(interval as usize) {
        return Ok(());
    }
    if crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available() {
        MxArray::async_eval_arrays_with_context(arrays, "muse_paged_prefill_layer_flush")?;
    } else {
        MxArray::eval_arrays_with_context(arrays, "muse_paged_prefill_layer_flush")?;
        crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
    }
    Ok(())
}

pub(crate) fn validate_paged_tap_layer_ids(
    tap: Option<&DsparkTap<'_>>,
    num_layers: usize,
) -> Result<()> {
    let Some(t) = tap else {
        return Ok(());
    };
    let mut previous: Option<usize> = None;
    for &id in t.layer_ids {
        if id >= num_layers || previous.is_some_and(|prev| id <= prev) {
            return Err(Error::from_reason(format!(
                "Muse-Glimmer paged layer loop: tap layer_ids {:?} must be strictly ascending \
                 decoder indices below {num_layers}",
                t.layer_ids
            )));
        }
        previous = Some(id);
    }
    Ok(())
}

impl PagedStepModel for MusePagedDecode<'_> {
    const EVAL: EvalPolicy = EvalPolicy::AsyncTokenAndLogits;
    const PIPELINED: bool = true;
    const FINAL_TOKEN_POLICY: FinalTokenPolicy = FinalTokenPolicy::KeepAllOnLength;

    fn paged_step(&mut self, token_id: u32) -> Result<MxArray> {
        self.in_flight_lazy_step = false;
        self.inner
            .run_paged_decode_step_for(self.inner.active_paged_seq, token_id)
    }

    fn supports_greedy_step(&self) -> bool {
        self.inner.paged.is_some()
    }

    fn paged_step_greedy(&mut self, token_id: u32) -> Result<MxArray> {
        self.in_flight_lazy_step = false;
        self.inner
            .run_paged_decode_step_greedy_for(self.inner.active_paged_seq, token_id)
    }

    fn paged_step_lazy(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        let logits = self
            .inner
            .run_paged_decode_step_lazy_for(self.inner.active_paged_seq, input_ids)?;
        self.in_flight_lazy_step = true;
        Ok(logits)
    }

    fn commit_placeholder(&mut self, token_id: u32) -> Result<()> {
        let seq_id = self.inner.active_paged_seq;
        self.inner
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("commit_placeholder: Muse paged runtime missing"))?
            .coordinator
            .patch_last_recorded_tokens_all(seq_id, &[token_id])
            .map_err(Error::from_reason)
    }

    fn rollback_placeholder(&mut self) -> Result<()> {
        self.in_flight_lazy_step = false;
        let seq_id = self.inner.active_paged_seq;
        self.inner
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("rollback_placeholder: Muse paged runtime missing"))?
            .coordinator
            .rollback_last_tokens_all(seq_id, 1)
            .map_err(Error::from_reason)
    }

    fn maintain_cache(&mut self, step: i32) {
        let seq_id = self.inner.active_paged_seq;
        if self.pending_cache_error.is_none() {
            if self.in_flight_lazy_step {
                // Step `t+1` is currently executing on GPU while step `t` just drained:
                // prune ONLY sliding blocks strictly older than step `t`'s window without
                // synchronizing the in-flight speculative step!
                self.in_flight_lazy_step = false;
                if let Some(paged) = self.inner.paged.as_mut()
                    && let Ok(count) = paged.coordinator.request_token_count_all(seq_id)
                {
                    let safe_committed = count.saturating_sub(2);
                    if safe_committed > 0
                        && let Err(e) = paged
                            .coordinator
                            .prune_sliding_all_committed(seq_id, safe_committed)
                    {
                        self.pending_cache_error = Some(e);
                    }
                }
            } else if let Err(e) = self
                .inner
                .settle_paged_kv_step(seq_id, MusePagedSettle::Cursor)
            {
                self.pending_cache_error = Some(e.reason);
            }
        }
        if (step + 1) % 256 == 0 {
            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Decode);
        }
    }

    fn end_decode(&mut self) -> Result<()> {
        self.in_flight_lazy_step = false;
        let seq_id = self.inner.active_paged_seq;
        if self.pending_cache_error.is_none()
            && let Err(e) = self
                .inner
                .settle_paged_kv_step(seq_id, MusePagedSettle::Cursor)
        {
            self.pending_cache_error = Some(e.reason);
        }
        self.pending_cache_error
            .take()
            .map_or(Ok(()), |e| Err(Error::from_reason(e)))
    }

    fn materialize_final_token(&mut self, token_id: u32) -> Result<()> {
        self.in_flight_lazy_step = false;
        let seq_id = self.inner.active_paged_seq;
        let logits = self.inner.run_paged_decode_step_for(seq_id, token_id)?;
        logits.eval();
        self.inner
            .settle_paged_kv_step(seq_id, MusePagedSettle::Cursor)?;
        Ok(())
    }
}

impl DecodeStep for MuseGlimmerDecode<'_> {
    fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
        Ok((self.inner.forward(input_ids)?, true))
    }

    fn eval_step(&mut self, next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {
        MxArray::async_eval_arrays(&[next_token]);
    }
}

struct MuseGlimmerEmitter {
    guard: StreamGuard,
}

struct MuseGlimmerTurnObserver {
    tokenizer: Arc<mlx_tokenizer::Tokenizer>,
    guard: StreamGuard,
    observed_tokens: Vec<u32>,
    reasoning_tokens: u32,
}

impl MuseGlimmerTurnObserver {
    fn new(tokenizer: Arc<mlx_tokenizer::Tokenizer>) -> Self {
        Self {
            guard: StreamGuard::new(tokenizer.clone(), 1024, usize::MAX, 4096),
            tokenizer,
            observed_tokens: Vec::new(),
            reasoning_tokens: 0,
        }
    }
}

impl MuseGlimmerEmitter {
    fn emit(text: String, sink: &dyn ChunkSink) {
        if text.is_empty() {
            return;
        }
        sink.send(Ok(ChatStreamChunk {
            text,
            done: false,
            finish_reason: None,
            tool_calls: None,
            thinking: None,
            thinking_enabled: None,
            num_tokens: None,
            prompt_tokens: None,
            reasoning_tokens: None,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            raw_text: None,
            public_raw_text: None,
            text_authoritative: None,
            cached_tokens: None,
            performance: None,
            is_reasoning: Some(false),
            prompt_parts: None,
        }));
    }
}

impl TurnTokenObserver for MuseGlimmerTurnObserver {
    fn observe_token_id(&mut self, token_id: u32) -> bool {
        self.observed_tokens.push(token_id);
        let ended = matches!(self.guard.push_id(token_id), GuardOutcome::EndTurn);
        self.reasoning_tokens = self.guard.reasoning_tokens();
        ended
    }

    fn rollback_last_token(&mut self) {
        let _ = self.observed_tokens.pop();
        self.guard = StreamGuard::new(self.tokenizer.clone(), 1024, usize::MAX, 4096);
        let _ = self.guard.push_ids(&self.observed_tokens);
        self.reasoning_tokens = self.guard.reasoning_tokens();
    }
}

impl StreamEmitter for MuseGlimmerEmitter {
    fn on_token_id(
        &mut self,
        token_id: u32,
        _token_text: &str,
        _is_reasoning: bool,
        _include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        let text = match self.guard.push_id(token_id) {
            GuardOutcome::Emit(text) => Some(text),
            GuardOutcome::Hold | GuardOutcome::EndTurn => None,
        };
        if let Some(text) = text {
            Self::emit(text, sink);
        }
    }

    fn on_token_text(
        &mut self,
        _token_text: &str,
        _is_reasoning: bool,
        _include_reasoning: bool,
        _sink: &dyn ChunkSink,
    ) {
    }

    fn on_residual(
        &mut self,
        _residual: &str,
        _is_reasoning: bool,
        _include_reasoning: bool,
        _sink: &dyn ChunkSink,
    ) {
    }

    fn finish(&mut self, result: &ChatResult, sink: &dyn ChunkSink) {
        Self::emit(self.guard.flush(), sink);
        sink.send(Ok(ChatStreamChunk {
            text: String::new(),
            done: true,
            finish_reason: Some(result.finish_reason.clone()),
            tool_calls: Some(result.tool_calls.clone()),
            thinking: result.thinking.clone(),
            thinking_enabled: Some(result.thinking_enabled),
            num_tokens: Some(result.num_tokens),
            prompt_tokens: Some(result.prompt_tokens),
            reasoning_tokens: Some(result.reasoning_tokens),
            reasoning_close: result.reasoning_close.clone(),
            reasoning_cut_at: result.reasoning_cut_at,
            reasoning_cycle_period: result.reasoning_cycle_period,
            reasoning_stray_closes: result.reasoning_stray_closes,
            raw_text: Some(result.raw_text.clone()),
            public_raw_text: result.public_raw_text.clone(),
            text_authoritative: Some(false),
            cached_tokens: Some(result.cached_tokens),
            performance: result.performance.clone(),
            is_reasoning: None,
            prompt_parts: None,
        }));
    }
}

impl PagedBackend for MuseGlimmerInner {
    type PagedDecode<'a>
        = PagedStepper<MusePagedDecode<'a>>
    where
        Self: 'a;
    type PrefixState = MusePrefixState;

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        reuse_cache: bool,
        _block_size: usize,
        _extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        let seq_id = self.active_paged_seq;
        if self
            .paged
            .as_ref()
            .is_some_and(MusePagedRuntime::uses_state_disk)
        {
            return self.prepare_prefix_sync(seq_id, plan, reuse_cache, cache_salt, false);
        }
        let cached = self.prepare_paged_text_request(seq_id, plan, cache_salt, reuse_cache)?;
        let cached = if cached < plan.len() as u32 {
            cached
        } else {
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("checked Muse paged runtime"))?
                .coordinator
                .reset_scheduled_request(seq_id)
                .map_err(Error::from_reason)?;
            0
        };
        Ok(MusePrefixState {
            effective_cached_prefix_len: cached as usize,
            suffix_len: plan.len().saturating_sub(cached as usize),
            cache_salt,
            reuse_cache,
            match_source: if cached > 0 { "warm_live" } else { "none" },
        })
    }

    fn paged_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        _stream: Stream,
    ) -> Result<MxArray> {
        let cached = prefix.effective_cached_prefix_len as u32;
        let chunk_size = self.prefill_chunk_size();
        if cached == 0 && suffix_tokens.len() > chunk_size.max(1) as usize {
            self.maybe_pregrow_swa_for_async_prefill(self.active_paged_seq, suffix_tokens.len());
        }
        fwd::chunked_prefill_ranges(
            self,
            suffix_tokens.len() as i64,
            chunk_size,
            true,
            |inner: &MuseGlimmerInner| inner.turn_cancel.as_deref(),
            |inner, start, end, is_final| {
                let slice = &suffix_tokens[start as usize..end as usize];
                let logits = inner.run_paged_prefill_slice_opt(
                    slice,
                    cached + start as u32,
                    is_final,
                    None,
                )?;
                match logits {
                    Some(l) => Ok(l),
                    None => MxArray::zeros(&[1], Some(DType::Float32)),
                }
            },
            |_| Ok(fwd::ChunkBarrier::Finished),
        )
    }

    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        Ok(PagedStepper(MusePagedDecode {
            inner: self,
            in_flight_lazy_step: false,
            pending_cache_error: None,
        }))
    }

    fn admit_paged_speculative_decode(&mut self, _params: &ChatParams) -> Result<bool> {
        if self.dflash2.is_some() {
            // DFlash2 runs on the scheduled multi-lane path; if an ownerless or
            // forced-barrier turn ever reaches `run_paged_turn`, degrade cleanly
            // to paged autoregressive decode instead of failing with
            // `paged_speculative_core_missing()`.
            return Ok(false);
        }
        crate::engine::backend::paged_speculative_core_missing()
    }

    fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64) {
        let seq_id = self.active_paged_seq;
        let Some(uses_state_disk) = self.paged.as_ref().map(MusePagedRuntime::uses_state_disk)
        else {
            return;
        };
        if uses_state_disk {
            let now = self.governor_now();
            let result = (|| -> std::result::Result<(Vec<u32>, u32), String> {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "checked Muse paged runtime".to_string())?;
                paged.coordinator.activate_request_all(seq_id)?;
                paged.coordinator.eval_pending_pool_writes_all()?;
                let full = paged.coordinator.full_adapter();
                let tokens = full.request_tokens().to_vec();
                let bs = full.block_size().max(1);
                let boundary = ((tokens.len() as u32) / bs) * bs;
                let extra = crate::engine::build_paged_extra_keys(tokens.len(), bs, &[]);
                if reuse_cache {
                    paged
                        .coordinator
                        .finalize_keep_live_all(seq_id, &extra, cache_salt)?;
                }
                Ok((tokens, boundary))
            })();
            match result {
                Ok((tokens, boundary)) => {
                    if reuse_cache && boundary > 0 {
                        self.maybe_capture_state_boundary_best_effort(
                            seq_id,
                            &tokens,
                            boundary,
                            cache_salt,
                            crate::disk_tier::store::StateClass::Ordinary,
                            CaptureOptions {
                                keep_prev_checkpoint: true,
                                enqueue_write_behind: true,
                                is_head: false,
                                now,
                            },
                        );
                    } else if !reuse_cache && let Err(error) = self.release_paged_request(seq_id) {
                        tracing::warn!("Muse-Glimmer paged release failed: {error}");
                    }
                    if let Some(paged) = self.paged.as_mut() {
                        paged.seq_extra_capture_boundaries.remove(&seq_id);
                        paged.state_store.end_seq_use(seq_id);
                        paged.state_store.clear_seq_checkpoint(seq_id);
                    }
                }
                Err(error) => {
                    tracing::warn!("Muse-Glimmer paged finalize failed: {error}");
                    let _ = self.release_paged_request(seq_id);
                    self.cached_token_history.clear();
                }
            }
        } else {
            // Legacy `cold_sidecar` path for unit tests without Gen-2 StateDisk.
            let result = (|| -> std::result::Result<Vec<Vec<u64>>, String> {
                let paged = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| "checked Muse paged runtime".to_string())?;
                paged.coordinator.activate_request_all(seq_id)?;
                paged.coordinator.eval_pending_pool_writes_all()?;
                let full = paged.coordinator.full_adapter();
                let extra = crate::engine::build_paged_extra_keys(
                    full.request_tokens().len(),
                    full.block_size(),
                    &[],
                );
                if reuse_cache {
                    paged
                        .coordinator
                        .finalize_keep_live_all(seq_id, &extra, cache_salt)?;
                } else {
                    paged
                        .coordinator
                        .register_full_for_cold_capture(seq_id, &extra, cache_salt)?;
                }
                Ok(extra)
            })();
            if let Ok(extra) = result.as_ref() {
                self.capture_sliding_cold_sidecar(seq_id, extra, cache_salt);
                if !reuse_cache && let Err(error) = self.release_paged_request(seq_id) {
                    tracing::warn!("Muse-Glimmer paged release after cold capture failed: {error}");
                }
                if let Some(paged) = self.paged.as_mut() {
                    paged.seq_extra_capture_boundaries.remove(&seq_id);
                }
            }
            if let Err(error) = result {
                tracing::warn!("Muse-Glimmer paged finalize failed: {error}");
                let _ = self.release_paged_request(seq_id);
                self.cached_token_history.clear();
            }
        }
        self.maybe_trim_cuda_on_idle();
    }

    fn abort_paged_turn(&mut self) {
        let _ = self.release_paged_request(self.active_paged_seq);
        self.cached_token_history.clear();
        self.maybe_trim_cuda_on_idle();
    }

    fn save_paged_history(
        &mut self,
        save_tokens: &[u32],
        generated: &[u32],
        keep_all: bool,
        reuse_cache: bool,
    ) -> Result<()> {
        save_paged_token_history(
            save_tokens,
            generated,
            keep_all,
            reuse_cache,
            FinalTokenPolicy::KeepAllOnLength,
            &mut self.cached_token_history,
        );
        Ok(())
    }

    fn reconcile_paged_request_tokens(
        &mut self,
        prompt_len: usize,
        generated: &[u32],
        keep_all: bool,
    ) -> bool {
        let Some(paged) = self.paged.as_mut() else {
            return false;
        };
        let Ok(current) = paged
            .coordinator
            .request_token_count_all(self.active_paged_seq)
        else {
            return false;
        };
        let seq_id = self.active_paged_seq;
        reconcile_paged_surplus(
            current as usize,
            prompt_len,
            generated.len(),
            keep_all,
            FinalTokenPolicy::KeepAllOnLength,
            |n| paged.coordinator.rollback_last_tokens_all(seq_id, n),
        )
        .is_ok()
    }
}

impl ChatBackend for MuseGlimmerInner {
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        self.tokenizer
            .clone()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer tokenizer not loaded"))
    }

    fn family_name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn render_prompt_with_breakpoints(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[crate::tokenizer::ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        tok.apply_chat_template_with_breakpoints(messages, true, config, preserve_thinking)
    }

    fn render_prompt_counted(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[crate::tokenizer::ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        tok.apply_chat_template_with_breakpoints_counted(messages, config, preserve_thinking)
    }

    fn prompt_prerenderer(&self) -> Option<crate::engine::prerender::PromptPrerenderer> {
        let tok = self.tokenizer().ok()?;
        Some(crate::engine::prerender::PromptPrerenderer::new(
            tok,
            crate::engine::prerender::PromptDialect::JinjaBreakpointsCounted,
            self.uses_jinja_continuation(),
            Self::REASONING_CLOSE_TAG,
        ))
    }

    fn set_pending_prefix_breakpoints(&mut self, prompt_tokens: u32, breakpoints: &[u32]) {
        let seq_id = self.active_paged_seq;
        self.set_seq_prefix_breakpoints_inner(seq_id, prompt_tokens, breakpoints);
    }

    fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.turn_cancel = flag;
    }

    fn wired_limit_bytes(&self) -> Option<usize> {
        if self.wired.is_some() {
            // `WiredResidency` owns the wired memory lease for the model's life.
            None
        } else {
            let max_ws = crate::stream::WiredLimitContext::get_max_working_set_size();
            (max_ws > 0).then_some(max_ws)
        }
    }

    fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32> {
        tok.token_to_id("<|eot|>".to_string()).ok_or_else(|| {
            Error::from_reason("Muse-Glimmer tokenizer is missing the <|eot|> stop token")
        })
    }

    fn policy(&self) -> ThinkingPolicy {
        ThinkingPolicy::AlwaysOnBudgetFromEffort
    }

    fn resolve_params(&self, config: &ChatConfig) -> ChatParams {
        let mut merged = config.clone();
        crate::engine::params::apply_generation_defaults(&mut merged, &self.gen_defaults);
        let mut params = crate::engine::extract_chat_params(&merged);
        if let Some(block_size) = self.active_draft_block_size() {
            let (depth, adaptive) =
                resolve_dflash_schedule(config.mtp_depth, config.mtp_adaptive_depth, block_size);
            params.mtp_depth = depth;
            params.mtp_adaptive_depth = adaptive;
        }
        params
    }

    fn generation_defaults(&self) -> Option<&crate::engine::ModelGenerationDefaults> {
        Some(&self.gen_defaults)
    }

    fn extra_eos_ids(&self) -> Vec<u32> {
        self.gen_defaults.eos_token_ids.clone()
    }

    fn cached_token_history(&self) -> &[u32] {
        &self.cached_token_history
    }

    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        if scope == ResetScope::Command {
            let active_runs: Vec<SeqId> = self.prefill_runs.keys().copied().collect();
            for seq_id in active_runs {
                let _ = self.abort_prefill_run(seq_id);
            }
            self.clear_scheduled_dflash()?;
            self.sliding_cold_checkpoints.clear();
            self.dflash2_turn_contexts.clear();
        } else {
            let _ = self.abort_prefill_run(self.active_paged_seq);
            self.abort_scheduled_solo_verify_tree_dflash2(self.active_paged_seq);
            self.abort_scheduled_multi_lane_verify_tree_dflash2(&[self.active_paged_seq]);
            self.clear_prefetched_multi_lane_tree_for(self.active_paged_seq);
            self.scheduled_dflash_states.remove(&self.active_paged_seq);
            self.sliding_cold_checkpoints.remove(&self.active_paged_seq);
            self.dflash2_turn_contexts.remove(&self.active_paged_seq);
        }
        self.caches = init_caches(&self.config);
        self.cached_token_history.clear();
        self.dflash_turn_state = None;
        self.dflash_context = None;
        if scope == ResetScope::Command && self.paged.is_some() {
            let mut drain_err: Option<Error> = None;
            if let Err(err) = self.eval_pending_pool_writes_batched_all("muse_reset_caches") {
                tracing::warn!(
                    target: "mlx_core::muse_glimmer",
                    error = %err,
                    "Muse-Glimmer reset_caches: pending paged KV write drain failed before full cache reset; discarding"
                );
                if let Some(paged) = self.paged.as_mut() {
                    for gid in 0..paged.coordinator.groups().len() {
                        if let Ok(adapter) = paged.coordinator.adapter_mut(gid) {
                            adapter.discard_pending_pool_writes();
                        }
                    }
                }
                drain_err = Some(err);
            }
            if let Err(err) =
                crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(
                    "muse_reset_caches",
                )
            {
                tracing::warn!(
                    target: "mlx_core::muse_glimmer",
                    error = %err,
                    "Muse-Glimmer reset_caches: GPU stream synchronize failed before full cache reset"
                );
                crate::transformer::paged_kv_cache_adapter::drain_gpu_streams_best_effort(
                    "muse_reset_caches",
                );
                drain_err.get_or_insert(err);
            }
            if let Some(err) = drain_err {
                if let Some(paged) = self.paged.as_mut() {
                    for gid in 0..paged.coordinator.groups().len() {
                        if let Ok(adapter) = paged.coordinator.adapter_mut(gid) {
                            adapter.mark_gpu_sync_faulted();
                        }
                    }
                }
                return Err(err);
            }
        }
        if let Some(paged) = self.paged.as_mut() {
            if scope == ResetScope::Command {
                paged.draft_windows.clear();
                paged.block_boundary_draft_window.clear();
                paged.restored_draft_windows.clear();
                paged.seq_reuse_cache.clear();
                paged.seq_cache_salt.clear();
                paged.seq_extra_capture_boundaries.clear();
                paged.active_scheduled_seqs.clear();
                paged.state_store.clear_ram_and_checkpoints();
                paged.state_store.sync_marks(&paged.coordinator);
                paged.coordinator.clear_prefill_workspaces_all();
                paged
                    .coordinator
                    .release_all_and_purge()
                    .map_err(Error::from_reason)?;
            } else {
                paged
                    .seq_extra_capture_boundaries
                    .remove(&self.active_paged_seq);
                paged.invalidate_draft_window(self.active_paged_seq);
            }
        }
        if scope == ResetScope::Command {
            self.release_vmm_pool_extents_all_groups();
            self.clear_cuda_dense_prefill();
            if !crate::accelerator::host_has_metal() && crate::accelerator::cuda_ops_available() {
                unsafe {
                    mlx_sys::mlx_cuda_release_static_workspaces();
                }
                let _ = crate::array::trim_cuda_cache_on_reset();
            }
        }
        Ok(())
    }

    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        if reuse_cache
            && !self.cached_token_history.is_empty()
            && tokens.len() > self.cached_token_history.len()
            && tokens.starts_with(&self.cached_token_history)
        {
            self.cached_token_history.len()
        } else {
            0
        }
    }

    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        if !fwd::save_flat_token_history(
            args.save_tokens,
            args.generated_tokens,
            false,
            args.is_delta || args.reuse_cache,
            FinalTokenPolicy::AlwaysDrop,
            &mut self.cached_token_history,
        ) {
            self.caches = init_caches(&self.config);
        }
    }

    fn eval_caches(&self) -> Result<()> {
        fwd::eval_layer_caches(&self.caches)
    }

    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        let tokens: Vec<i32> = prompt_tokens.iter().map(|&id| id as i32).collect();
        let prompt = MxArray::from_int32(&tokens, &[1, tokens.len() as i64])?;
        let logits = self.chunked_prefill(&prompt, stream)?;
        let _stream_ctx = crate::stream::StreamContext::new(stream);
        logits.squeeze(Some(&[1]))
    }

    type Decode<'a>
        = MuseGlimmerDecode<'a>
    where
        Self: 'a;

    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        Ok(MuseGlimmerDecode { inner: self })
    }

    fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
        let mut guard = StreamGuard::new(
            args.tokenizer.inner_arc(),
            1024,
            args.generated_tokens.len().max(1),
            4096,
        );
        let _ = guard.push_ids(args.generated_tokens);
        let _ = guard.flush();
        let parsed = self.response_template.parse(guard.generated_turn());
        let raw_text = guard.raw_turn().0.to_string();
        let tool_calls: Vec<ToolCallResult> = parsed
            .tool_calls
            .into_iter()
            .map(ParsedToolCall::into_tool_call_result)
            .collect();
        let finish_reason_override = (!tool_calls.is_empty()).then_some("tool_calls");
        let thinking = args.include_reasoning.then_some(parsed.reasoning).flatten();
        let reasoning_tokens = guard.reasoning_tokens();
        let mut result = crate::engine::finalize::assemble_parsed_chat_result(
            args,
            parsed.content.unwrap_or_default(),
            tool_calls,
            thinking,
            finish_reason_override,
            raw_text,
            None,
        );
        result.reasoning_tokens = reasoning_tokens;
        Ok(result)
    }

    fn stream_skip_special_tokens(&self) -> bool {
        false
    }

    fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
        let Some(tokenizer) = self.tokenizer.as_ref().map(|t| t.inner_arc()) else {
            return Box::new(DefaultStreamEmitter);
        };
        Box::new(MuseGlimmerEmitter {
            guard: StreamGuard::new(tokenizer, 1024, usize::MAX, 4096),
        })
    }

    fn turn_token_observer(&self) -> Option<Box<dyn TurnTokenObserver>> {
        self.tokenizer
            .as_ref()
            .map(|t| t.inner_arc())
            .map(|tokenizer| {
                Box::new(MuseGlimmerTurnObserver::new(tokenizer)) as Box<dyn TurnTokenObserver>
            })
    }

    fn eos_before_emit(&self) -> bool {
        true
    }

    fn execution_plan(&self) -> ExecutionPlan {
        let paged_available = self.paged.is_some() && !self.active_flat_session;
        let speculative_available =
            (self.dflash2.is_some() && self.paged.is_some()) || self.dflash.is_some();
        ExecutionPlan {
            media: MediaPlan::NONE,
            paged_attention: paged_available.then_some(PagedAttentionPlan {
                supports_delta: true,
            }),
            speculative: speculative_available.then_some(SpeculativePlan {
                kind: SpeculativeKind::DraftModel,
                supported_input_media: crate::engine::plan::MediaCapabilities::NONE,
                supported_context_media: crate::engine::plan::MediaCapabilities::NONE,
                supports_paged_attention: self.paged.is_some(),
                supports_streaming: true,
            }),
        }
    }

    fn run_speculative_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if self.dflash2.is_some() && self.paged.is_some() {
            return crate::engine::paged_turn::run_paged_turn(self, args);
        }
        self.dflash_chat_turn(args)
    }

    fn run_paged_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        crate::engine::paged_turn::run_paged_turn(self, args)
    }

    fn has_live_session(&self) -> bool {
        if self.cached_token_history.is_empty() {
            return false;
        }
        if self.active_flat_session {
            return self.caches.iter().any(|cache| cache.get_offset() > 0);
        }
        self.paged
            .as_ref()
            .is_some_and(|paged| paged.coordinator.is_live_all(self.active_paged_seq))
    }
}

#[napi]
pub struct MuseGlimmerModel {
    pub(crate) thread: ModelThread<MuseGlimmerCmd>,
    pub(crate) model_assets_path: String,
    pub(crate) has_dflash: bool,
    pub(crate) paged_active: bool,
    pub(crate) max_concurrent_sequences: u32,
    pub(crate) context_limits: MuseGlimmerContextLimits,
    pub(crate) state_tier: TierHandle,
    pub(crate) warmup: Option<crate::engine::warmup::WarmupReport>,
    pub(crate) cache_limit_guards: Mutex<Option<(CacheLimitGuard, Option<PoolCacheLimitGuard>)>>,
}

#[napi]
impl MuseGlimmerModel {
    #[napi]
    pub async fn load(model_path: String, options: Option<MuseGlimmerLoadOptions>) -> Result<Self> {
        let progress = crate::engine::load_progress::begin(&model_path);
        super::persistence::load_with_thread_and_options(
            &model_path,
            options.unwrap_or_default(),
            progress.cell(),
        )
        .await
    }

    /// What the load's warm-up did; `null` for a load with no paged pool.
    #[napi(getter)]
    pub fn warmup(&self) -> Option<crate::engine::warmup::WarmupReport> {
        self.warmup.clone()
    }

    /// Resolved tokenizer/config directory, including the native cache after a GGUF load.
    #[napi]
    pub fn model_assets_path(&self) -> String {
        self.model_assets_path.clone()
    }

    /// Active persistent StateDisk namespace directory name, or `null` for temp/off/closed caches.
    #[napi]
    pub fn state_tier_namespace(&self) -> Option<String> {
        self.state_tier.namespace()
    }

    /// Stored states' SSD cache mode: `'persistent'`, `'temp'`, or `'off'`.
    #[napi(ts_return_type = "'persistent' | 'temp' | 'off'")]
    pub fn state_tier_mode(&self) -> String {
        self.state_tier.mode().to_string()
    }

    /// Snapshot the SSD StateDisk / cold-tier counters (`ColdCacheStats`).
    #[napi]
    pub fn cold_cache_stats(&self) -> crate::cold_tier::ColdCacheStatsJs {
        self.state_tier.cold_cache_stats()
    }

    #[napi]
    pub fn has_mtp_weights(&self) -> bool {
        self.has_dflash
    }

    #[napi]
    pub fn has_block_paged_cache(&self) -> bool {
        self.paged_active
    }

    #[napi]
    pub fn max_concurrent_sequences(&self) -> u32 {
        if self.paged_active && !MuseSchedulerState::force_serial() {
            self.max_concurrent_sequences.max(1)
        } else {
            1
        }
    }

    /// Model-wide context snapshot used by higher layers for compaction.
    #[napi]
    pub fn context_limits(&self) -> MuseGlimmerContextLimits {
        self.context_limits.clone()
    }

    /// Flush waiting ordinary states (if persistent) and close the SSD StateDisk cache by
    /// `deadline_ms` (Unix epoch ms, defaults to 5s from now).
    #[napi]
    pub async fn close_cache(&self, deadline_ms: Option<f64>) -> Result<bool> {
        let default_deadline = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64() * 1000.0)
            + 5000.0;
        let target = deadline_ms.unwrap_or(default_deadline);
        crate::model_thread::send_and_await(&self.thread, |reply| {
            MuseGlimmerCmd::Family(MuseFamilyCommand::CloseCache {
                deadline_ms: target,
                reply,
            })
        })
        .await
    }

    /// Frees weights, KV pools, and scheduler state now: the model thread drops them and
    /// exits before this promise resolves; every later call fails.
    #[napi]
    pub async fn dispose(&self) -> Result<()> {
        self.thread.dispose().await?;
        self.cache_limit_guards
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        Ok(())
    }
}

crate::models::chat_napi::chat_napi_surface! {
    class: MuseGlimmerModel,
    thread_cmd: crate::models::muse_glimmer::model::MuseGlimmerCmd,
    thread: direct,
    image_guard: text_only,
    ts_stream_start: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue_tool: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
impl MuseGlimmerInner {
    pub fn has_dflash(&self) -> bool {
        self.has_any_draft()
    }

    pub fn captured_sliding_cold_rungs(&self, seq_id: SeqId) -> Vec<(u32, Vec<u32>)> {
        self.sliding_cold_checkpoints
            .get(&seq_id)
            .map(|checkpoints| {
                checkpoints
                    .iter()
                    .map(|checkpoint| (checkpoint.boundary, checkpoint.tokens.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn run_paged_layer_loop_for_test(
        &mut self,
        tokens: &[u32],
        first_position: u32,
        is_prefill: bool,
        settle: MusePagedSettle,
        tap_layers: Option<&[usize]>,
    ) -> Result<MxArray> {
        let mut tap = tap_layers.map(DsparkTap::new);
        self.run_paged_layer_loop(tokens, first_position, is_prefill, settle, tap.as_mut())
    }

    pub fn set_gen_defaults_for_test(&mut self, defaults: crate::engine::ModelGenerationDefaults) {
        self.gen_defaults = defaults;
    }

    pub fn attach_dflash2_for_test(&mut self, draft: DFlash2Model) {
        self.dflash2_identity = draft.context_fusion_fingerprint().ok();
        self.dflash2 = Some(draft);
    }

    pub fn set_wired_for_test(&mut self, wired: Option<Arc<WiredResidency>>) {
        self.wired = wired;
    }

    pub fn seed_draft_window_maps_for_test(&mut self, seq_id: SeqId, boundary: u32) -> Result<()> {
        let width = (self.config.text_config.hidden_size as u32)
            .max(64)
            .next_multiple_of(64);
        let slots = self.config.text_config.sliding_window as u32;
        let mut win = DraftContextWindow::new(width, slots)?;
        win.restart(0);
        let snap = win.detach_snapshot()?;
        if let Some(rt) = self.paged.as_mut() {
            rt.draft_windows.insert(seq_id, win);
            rt.block_boundary_draft_window.insert(
                seq_id,
                (boundary, BoundaryDraftWindow::from_device(boundary, snap)),
            );
            rt.seq_reuse_cache.insert(seq_id, true);
            rt.seq_cache_salt.insert(seq_id, 42);
            let mut win2 = DraftContextWindow::new(width, slots)?;
            win2.restart(0);
            let packed = PackedDraftWindow::from_window(&win2)?;
            rt.restored_draft_windows.insert(
                seq_id,
                RestoredDraftContext {
                    depth: boundary,
                    window: Some(packed),
                    suffix_len: 0,
                },
            );
        }
        Ok(())
    }

    pub fn seed_restored_draft_window_for_test(
        &mut self,
        seq_id: SeqId,
        boundary: u32,
        suffix_len: u32,
    ) -> Result<()> {
        let width = (self.config.text_config.hidden_size as u32)
            .max(64)
            .next_multiple_of(64);
        let slots = self.config.text_config.sliding_window as u32;
        let mut win = DraftContextWindow::new(width, slots)?;
        win.restart(0);
        if boundary > 0 {
            let rows = MxArray::zeros(&[1, boundary as i64, width as i64], Some(DType::BFloat16))?;
            win.store_rows(&rows, 0)?;
        }
        let packed = PackedDraftWindow::from_window(&win)?;
        if let Some(rt) = self.paged.as_mut() {
            rt.restored_draft_windows.insert(
                seq_id,
                RestoredDraftContext {
                    depth: boundary,
                    window: Some(packed),
                    suffix_len: suffix_len as usize,
                },
            );
        }
        Ok(())
    }

    pub fn draft_window_counts_for_test(&self) -> (usize, usize, usize, usize, usize) {
        let Some(rt) = self.paged.as_ref() else {
            return (0, 0, 0, 0, 0);
        };
        (
            rt.draft_windows.len(),
            rt.block_boundary_draft_window.len(),
            rt.restored_draft_windows.len(),
            rt.seq_reuse_cache.len(),
            rt.seq_cache_salt.len(),
        )
    }

    pub fn run_paged_prefill_slice_opt_for_test(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        first_position: u32,
        is_final: bool,
    ) -> Result<Option<MxArray>> {
        self.set_active_paged_owner(seq_id);
        self.run_paged_prefill_slice_opt(tokens, first_position, is_final, None)
    }

    pub fn forward_fused_flat_for_test(&mut self, tokens: &[u32]) -> Result<MxArray> {
        let ids = MxArray::from_uint32(tokens, &[1, tokens.len() as i64])?;
        self.forward_with_taps_inner(&ids, &[], false, true)?
            .0
            .ok_or_else(|| Error::from_reason("expected logits from compute_logits=true"))
    }

    pub fn paged_decode_step_for_test(&mut self, seq_id: SeqId, token_id: u32) -> Result<MxArray> {
        self.run_paged_decode_step_for(seq_id, token_id)
    }

    pub fn paged_decode_greedy_for_test(
        &mut self,
        seq_id: SeqId,
        token_id: u32,
    ) -> Result<MxArray> {
        self.run_paged_decode_step_greedy_for(seq_id, token_id)
    }

    pub fn attach_persistent_state_disk_for_test(
        &mut self,
        cache_dir: &Path,
        model_dir: &Path,
    ) -> Result<u64> {
        let int8_query_from = self.paged.as_ref().and_then(|rt| {
            super::state_disk::resolved_int8_query_from(&rt.coordinator, self.activations)
        });
        self.attach_persistent_state_disk_with_query_from_for_test(
            cache_dir,
            model_dir,
            int8_query_from,
        )
    }

    pub fn attach_persistent_state_disk_with_query_from_for_test(
        &mut self,
        cache_dir: &Path,
        model_dir: &Path,
        int8_query_from: Option<u32>,
    ) -> Result<u64> {
        let arith_ver = super::state_disk::resolved_forward_arith_version();
        self.attach_persistent_state_disk_with_arith_for_test(
            cache_dir,
            model_dir,
            int8_query_from,
            &arith_ver,
        )
    }

    pub fn attach_persistent_state_disk_with_arith_for_test(
        &mut self,
        cache_dir: &Path,
        model_dir: &Path,
        int8_query_from: Option<u32>,
        arith_ver: &str,
    ) -> Result<u64> {
        let model_id = self.model_id;
        let dflash2_cfg = self.dflash2.as_ref().map(|d| &d.config);
        let dflash2_id = self.dflash2_identity.as_deref();
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
        let geom = super::state_disk::MuseStateGeometry::from_coordinator_and_draft(
            &self.config,
            &rt.coordinator,
            dflash2_cfg,
        )?;
        rt.state_store.set_geometry(geom.clone());
        let identity = super::state_disk::compute_path_identity_with_arith(
            model_dir,
            b"muse-test-config",
            &rt.coordinator,
            &geom,
            int8_query_from,
            arith_ver,
            dflash2_id,
        );
        let opts = DiskTierOptions::from_load(
            Some("auto"),
            true,
            Some(cache_dir.to_string_lossy().into_owned()),
        )
        .map_err(Error::from_reason)?;
        let Some((cold_ctx, disk)) = super::state_disk::open_muse_state_disk_with_lazy_identity(
            &opts,
            move || identity,
            geom,
            model_id,
        )?
        else {
            return Err(Error::from_reason("StateDisk did not open for test"));
        };
        rt.coordinator.full_adapter_mut().set_cold_tier(cold_ctx);
        rt.state_store.attach_disk(disk);
        let adopted = rt
            .state_store
            .adopt_all_with_tokenizer(self.tokenizer.as_deref());
        rt.state_store.sync_marks(&rt.coordinator);
        Ok(adopted)
    }

    pub fn resolved_int8_query_from_for_test(&self, activations: Activations) -> Option<u32> {
        self.paged.as_ref().and_then(|rt| {
            super::state_disk::resolved_int8_query_from(&rt.coordinator, activations)
        })
    }

    pub fn set_activations_for_test(&mut self, activations: Activations) {
        self.activations = activations;
        if let Some(rt) = self.paged.as_mut() {
            for gid in 0..rt.coordinator.groups().len() {
                if let Ok(adapter) = rt.coordinator.adapter_mut(gid) {
                    adapter.set_activations(activations);
                }
            }
        }
    }

    pub fn state_disk_counters_for_test(&self) -> super::state_disk::MuseDiskCounters {
        self.paged
            .as_ref()
            .map_or_else(Default::default, |rt| rt.state_store.disk_counters())
    }

    pub fn last_async_blob_read_thread_id_for_test(&self) -> Option<std::thread::ThreadId> {
        self.paged
            .as_ref()
            .and_then(|rt| rt.state_store.disk.as_ref())
            .and_then(super::state_disk::MuseStateDisk::last_async_blob_read_thread_id)
    }

    pub fn set_next_async_blob_read_gate_for_test(&mut self, barrier: Arc<std::sync::Barrier>) {
        if let Some(rt) = self.paged.as_mut()
            && let Some(disk) = rt.state_store.disk.as_mut()
        {
            disk.set_next_async_blob_read_gate(barrier);
        }
    }

    pub fn state_disk_staging_free_for_test(&self) -> bool {
        self.paged
            .as_ref()
            .and_then(|rt| rt.state_store.disk.as_ref())
            .is_some_and(|d| d.staging_free())
    }

    pub fn completed_async_blob_read_count_for_test(&self) -> usize {
        self.paged
            .as_ref()
            .and_then(|rt| rt.state_store.disk.as_ref())
            .map_or(
                0,
                super::state_disk::MuseStateDisk::completed_blob_read_count,
            )
    }

    pub fn poll_state_disk_offload_for_test(&mut self) -> bool {
        self.paged
            .as_mut()
            .is_some_and(|rt| rt.state_store.poll_offload(&rt.coordinator))
    }

    pub fn flush_state_disk_for_test(&mut self, deadline: Instant) -> bool {
        self.paged
            .as_mut()
            .is_some_and(|rt| rt.state_store.flush_to_disk(&rt.coordinator, deadline))
    }

    pub fn drop_state_store_ram_copies_for_test(&mut self) -> usize {
        let Some(rt) = self.paged.as_mut() else {
            return 0;
        };
        let ids: Vec<_> = rt
            .state_store
            .store
            .entries()
            .filter(|e| e.ram().is_some() && e.disk().is_some_and(|c| c.landed))
            .map(|e| e.id())
            .collect();
        let mut dropped = 0usize;
        for id in ids {
            if rt.state_store.store.drop_ram(id).is_some() {
                dropped += 1;
            }
        }
        rt.state_store.sync_marks(&rt.coordinator);
        rt.state_store.sync_host_budget();
        dropped
    }

    pub fn swa_block_telemetry_for_test(
        &self,
    ) -> Option<crate::transformer::paged_kv_cache_adapter::PagedBlockTelemetry> {
        self.paged
            .as_ref()
            .and_then(|rt| rt.coordinator.sliding_adapter())
            .and_then(|swa| swa.block_telemetry().ok())
    }

    pub fn full_block_telemetry_for_test(
        &self,
    ) -> Option<crate::transformer::paged_kv_cache_adapter::PagedBlockTelemetry> {
        self.paged
            .as_ref()
            .and_then(|rt| rt.coordinator.full_adapter().block_telemetry().ok())
    }

    pub fn request_token_counts_for_test(&self, seq_id: SeqId) -> (u32, u32) {
        let Some(rt) = self.paged.as_ref() else {
            return (0, 0);
        };
        let full = rt
            .coordinator
            .full_adapter()
            .request_tokens_for(seq_id)
            .map_or(0, |t| t.len() as u32);
        let swa = rt
            .coordinator
            .sliding_adapter()
            .and_then(|a| a.request_tokens_for(seq_id))
            .map_or(0, |t| t.len() as u32);
        (full, swa)
    }

    pub fn reserve_swa_blocks_for_peer_for_test(
        &mut self,
        peer_seq: SeqId,
        tokens: &[u32],
    ) -> Result<()> {
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
        rt.active_scheduled_seqs.insert(peer_seq);
        rt.coordinator
            .reset_scheduled_request(peer_seq)
            .map_err(Error::from_reason)?;
        rt.coordinator
            .record_tokens_all(peer_seq, tokens)
            .map_err(Error::from_reason)?;
        Ok(())
    }

    pub fn close_state_disk_for_test(&mut self, deadline: Instant) -> bool {
        self.close_state_disk(deadline)
    }

    pub fn write_behind_waiting_for_test(&self) -> u32 {
        self.paged
            .as_ref()
            .and_then(|rt| rt.state_store.disk.as_ref())
            .map_or(0, |d| d.write_behind.snapshot().waiting)
    }

    pub fn last_active_disk_tick_for_test(&self) -> Option<Instant> {
        self.paged.as_ref().and_then(|rt| rt.last_active_disk_tick)
    }

    pub fn set_last_active_disk_tick_for_test(&mut self, ts: Option<Instant>) {
        if let Some(rt) = self.paged.as_mut() {
            rt.last_active_disk_tick = ts;
        }
    }

    pub fn detach_state_disk_for_test(&mut self) {
        if let Some(rt) = self.paged.as_mut() {
            let _ = rt.state_store.take_disk();
        }
    }

    pub fn capture_ordinary_anchor_for_test(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        boundary: u32,
        is_head: bool,
    ) -> Result<(crate::disk_tier::store::EntryId, u64)> {
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime missing"))?;
        rt.coordinator
            .reset_scheduled_request(seq_id)
            .map_err(Error::from_reason)?;
        rt.coordinator
            .reserve_rows_all(seq_id, tokens.len() as u32)
            .map_err(Error::from_reason)?;
        rt.coordinator
            .record_tokens_all(seq_id, tokens)
            .map_err(Error::from_reason)?;
        rt.seq_reuse_cache.insert(seq_id, true);
        let id = rt
            .state_store
            .capture_boundary(
                &mut rt.coordinator,
                seq_id,
                tokens,
                boundary,
                0,
                crate::disk_tier::store::StateClass::Ordinary,
                None,
                CaptureOptions {
                    keep_prev_checkpoint: true,
                    enqueue_write_behind: false,
                    is_head,
                    now: 0.0,
                },
            )?
            .ok_or_else(|| Error::from_reason("capture_boundary returned None"))?;
        let bytes = rt
            .state_store
            .store
            .get(id)
            .and_then(|e| e.ram())
            .map_or(0, crate::disk_tier::store::StateBytes::state_bytes);
        Ok((id, bytes))
    }

    pub fn trim_state_store_ram_cap_for_test(&mut self, cap_bytes: u64) {
        if let Some(rt) = self.paged.as_mut() {
            rt.state_store.set_ram_cap(cap_bytes);
            rt.state_store.trim_ram_to_cap(&rt.coordinator, None);
        }
    }

    pub fn state_store_contains_for_test(&self, id: crate::disk_tier::store::EntryId) -> bool {
        self.paged
            .as_ref()
            .is_some_and(|rt| rt.state_store.store.get(id).is_some())
    }

    /// Summary of entries currently in `MuseStateStore`: `(depth, is_checkpoint, is_head)`
    /// sorted ascending by `depth`.
    pub fn state_store_entry_summary_for_test(&self) -> Vec<(usize, bool, bool)> {
        let Some(rt) = self.paged.as_ref() else {
            return Vec::new();
        };
        let mut out: Vec<(usize, bool, bool)> = rt
            .state_store
            .store
            .entries()
            .map(|e| {
                (
                    e.depth(),
                    e.checkpoint(),
                    rt.state_store.is_prompt_head(e.id()),
                )
            })
            .collect();
        out.sort_unstable();
        out
    }

    pub fn seq_prefix_breakpoints_for_test(&self, seq_id: SeqId) -> Vec<u32> {
        self.paged
            .as_ref()
            .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id))
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default()
    }

    pub fn seq_extra_capture_boundaries_for_test(&self, seq_id: SeqId) -> (Vec<u32>, Vec<u32>) {
        self.paged
            .as_ref()
            .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id))
            .map(|set| {
                (
                    set.structural.iter().copied().collect(),
                    set.shared.iter().copied().collect(),
                )
            })
            .unwrap_or_default()
    }

    pub fn has_active_prefill_run_for_test(&self, seq_id: SeqId) -> bool {
        self.prefill_runs.contains_key(&seq_id)
    }

    pub fn set_prefill_run_unsettled_async_from_for_test(
        &mut self,
        seq_id: SeqId,
        unsettled_from: Option<usize>,
    ) -> bool {
        let Some(run) = self.prefill_runs.get_mut(&seq_id) else {
            return false;
        };
        run.unsettled_async_from = unsettled_from;
        true
    }

    pub fn state_tier_cold_cache_stats_for_test(&self) -> crate::cold_tier::ColdCacheStatsJs {
        let tier = self
            .paged
            .as_ref()
            .and_then(|rt| rt.state_store.disk.as_ref())
            .map(|disk| &disk.tier);
        crate::disk_tier::TierHandle::of(tier).cold_cache_stats()
    }

    pub fn draft_window_bounds_for_test(&self, seq_id: SeqId) -> Option<(u32, u32)> {
        let logical_slots = self
            .dflash2
            .as_ref()
            .and_then(|d| u32::try_from(d.config.sliding_window).ok());
        self.paged
            .as_ref()
            .and_then(|rt| rt.draft_windows.get(&seq_id))
            .map(|w| {
                let begin = match logical_slots {
                    Some(s) => w.begin().max(w.end().saturating_sub(s)),
                    None => w.begin(),
                };
                (begin, w.end())
            })
    }

    pub fn block_boundary_draft_window_bounds_for_test(
        &self,
        seq_id: SeqId,
    ) -> Option<(u32, u32, u32)> {
        let logical_slots = self
            .dflash2
            .as_ref()
            .and_then(|d| u32::try_from(d.config.sliding_window).ok());
        self.paged
            .as_ref()
            .and_then(|rt| rt.block_boundary_draft_window.get(&seq_id))
            .map(|(b, w)| {
                let (begin, end) = match &w.payload {
                    super::state_disk::DraftWindowPayload::Device(dw) => {
                        let begin = match logical_slots {
                            Some(s) => dw.begin().max(dw.end().saturating_sub(s)),
                            None => dw.begin(),
                        };
                        (begin, dw.end())
                    }
                    super::state_disk::DraftWindowPayload::Packed(dw) => (dw.begin, dw.end),
                };
                (*b, begin, end)
            })
    }

    pub fn state_store_entry_has_draft_window_for_test(&self, depth: usize) -> Option<bool> {
        self.paged.as_ref().and_then(|rt| {
            rt.state_store
                .store
                .entries()
                .find(|e| e.depth() == depth)
                .map(|e| e.ram().is_some_and(|a| a.draft_window.is_some()))
        })
    }

    pub fn fold_output_multiplier_for_test(&mut self) -> Result<bool> {
        self.fold_output_multiplier_into_final_norm()
    }

    pub fn output_multiplier_folded_for_test(&self) -> bool {
        self.output_multiplier_folded
    }

    pub fn set_output_multiplier_for_test(&mut self, mult: f32) {
        self.config.text_config.output_multiplier = mult;
    }

    pub fn final_norm_weight_dtype_for_test(&self) -> Result<DType> {
        self.final_norm.weight().dtype()
    }

    pub fn set_prefill_chunk_size_for_test(&mut self, chunk_size: usize) {
        if let Some(rt) = self.paged.as_mut() {
            rt.prefill_chunk_size = chunk_size.max(1);
        }
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn validate_paged_tap_layer_ids_for_test(
    tap_layers: Option<&[usize]>,
    num_layers: usize,
) -> Result<()> {
    let tap = tap_layers.map(DsparkTap::new);
    validate_paged_tap_layer_ids(tap.as_ref(), num_layers)
}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(not(test), allow(dead_code, clippy::unwrap_used, clippy::expect_used))]
#[cfg_attr(test, allow(dead_code))]
mod spec_paged_settle_tests_inner {
    //! Fixture builders shared by the settle tests and `scheduled_dflash::tests::seeded_inner`.

    use std::collections::HashMap;
    use std::sync::Arc;

    use super::super::kv_cache::{compute_layer_kv_cache_groups, compute_layer_kv_cache_specs};
    use super::super::output_parser::SPEC_JSON;
    use super::*;
    use crate::transformer::AttentionKind;
    use crate::transformer::KVCacheDType;
    use crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;

    pub const BLOCK_SIZE: u32 = 8;

    fn tiny_paged_config_hidden(hidden_size: usize, intermediate_size: usize) -> MuseGlimmerConfig {
        let json = format!(
            r#"{{"model_type":"muse_glimmer","image_token_id":60,
                "video_token_id":61,"out_hidden_size":{hidden_size},
                "projector_hidden_size":{hidden_size},"projector_hidden_act":"gelu",
                "text_config":{{
                  "model_type":"muse_glimmer_text",
                  "hidden_size":{hidden_size},"intermediate_size":{intermediate_size},
                  "num_hidden_layers":4,
                  "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,
                  "vocab_size":64,"sliding_window":16,
                  "max_position_embeddings":256,
                  "rms_norm_eps":1e-5,"post_norm_eps":1e-8,
                  "qk_scale_factor":1.0,"output_multiplier":1.0,
                  "final_logit_softcapping":20.0,
                  "tie_word_embeddings":true,
                  "layer_types":["sliding_attention","full_attention",
                                 "sliding_attention","full_attention"],
                  "layer_rope_theta":[500000.0,0,500000.0,0]}},
                "vision_config":{{"model_type":"muse_glimmer_vision",
                  "hidden_size":1536,"num_hidden_layers":50,
                  "intermediate_size":8960,"num_attention_heads":16,
                  "patch_size":14,"merge_size":2,"patch_temporal":2,
                  "pos_emb_height":32,"pos_emb_width":32,
                  "layer_norm_eps":1e-5}}}}"#
        );
        MuseGlimmerConfig::from_json_str(&json)
            .expect("tiny paged Muse-Glimmer config must validate")
    }

    fn tiny_paged_config() -> MuseGlimmerConfig {
        tiny_paged_config_hidden(8, 16)
    }

    fn maybe_test_pool(num_blocks: u32) -> Option<Arc<mlx_paged_attn::LayerKVPool>> {
        let cfg = mlx_paged_attn::PagedAttentionConfig {
            block_size: BLOCK_SIZE,
            num_kv_heads: 1,
            head_size: 32,
            num_layers: 2,
            ..mlx_paged_attn::PagedAttentionConfig::default()
        };
        match mlx_paged_attn::LayerKVPool::new_for_test(
            cfg,
            num_blocks,
            2,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Some(Arc::new(pool)),
            Err(error) if error.contains("No Metal device found") => None,
            Err(error) => panic!("unexpected new_for_test failure: {error}"),
        }
    }

    fn maybe_paged_runtime_sized(
        config: &MuseGlimmerConfig,
        full_blocks: u32,
    ) -> Option<MusePagedRuntime> {
        let specs = compute_layer_kv_cache_specs(config, BLOCK_SIZE, KVCacheDType::BFloat16)
            .expect("tiny specs must build");
        let groups = compute_layer_kv_cache_groups(config, BLOCK_SIZE, KVCacheDType::BFloat16, 512)
            .expect("tiny groups must build");
        let mut adapters = Vec::with_capacity(groups.len());
        for group in &groups {
            let blocks = match group.attention_kind {
                AttentionKind::Full => full_blocks,
                AttentionKind::SlidingWindow { .. } => 64,
            };
            let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
                blocks, blocks, BLOCK_SIZE,
            )));
            let pool = maybe_test_pool(blocks)?;
            let adapter = match group.attention_kind {
                AttentionKind::Full => PagedKVCacheAdapter::new(allocator, pool, BLOCK_SIZE),
                AttentionKind::SlidingWindow { sliding_window } => {
                    PagedKVCacheAdapter::new_sliding(
                        allocator,
                        pool,
                        BLOCK_SIZE,
                        sliding_window,
                        256,
                    )
                }
            }
            .expect("tiny adapter must construct");
            adapters.push(adapter);
        }
        let coordinator = HybridKVCacheCoordinator::new(&specs, groups, adapters, 4)
            .expect("tiny coordinator must construct");
        Some(MusePagedRuntime::from_coordinator(
            coordinator,
            Vec::new(),
            Vec::new(),
            PREFILL_STEP_SIZE as usize,
            Arc::new(CacheRecency::new()),
        ))
    }

    pub fn maybe_tiny_inner() -> Option<MuseGlimmerInner> {
        maybe_tiny_inner_sized(64)
    }

    pub fn maybe_tiny_inner_sized(full_blocks: u32) -> Option<MuseGlimmerInner> {
        maybe_tiny_inner_with_shape(full_blocks, 8, 16)
    }

    pub fn maybe_tiny_inner_with_shape(
        full_blocks: u32,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Option<MuseGlimmerInner> {
        if !crate::engine::persistence::paged_kv_backend_available() {
            return None;
        }
        let config = tiny_paged_config_hidden(hidden_size, intermediate_size);
        let paged = maybe_paged_runtime_sized(&config, full_blocks)?;
        Some(MuseGlimmerInner {
            model_id: next_muse_model_id(),
            embed_tokens: Embedding::new(
                config.text_config.vocab_size as u32,
                config.text_config.hidden_size as u32,
            )
            .expect("tiny embedding"),
            final_norm: RMSNorm::new(
                config.text_config.hidden_size as u32,
                Some(config.text_config.rms_norm_eps as f64),
            )
            .expect("tiny final norm"),
            config,
            layers: Vec::new(),
            lm_head: None,
            caches: Vec::new(),
            tokenizer: None,
            response_template: Arc::new(
                ResponseTemplate::from_tokenizer_config_str(SPEC_JSON)
                    .expect("spec template must compile"),
            ),
            cached_token_history: Vec::new(),
            turn_cancel: None,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
            dflash: None,
            dflash_turn_state: None,
            dflash_context: None,
            dflash2: None,
            dflash2_identity: None,
            dflash2_turn_contexts: HashMap::new(),
            scheduled_dflash_states: HashMap::new(),
            scheduled_dflash_verify: None,
            open_multi_lane_tree: None,
            prefetched_multi_lane_tree: None,
            cache_recency: Arc::new(CacheRecency::new()),
            paged: Some(paged),
            pool_guards: Vec::new(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            decode_share: DEFAULT_DECODE_SHARE,
            max_context: None,
            activations: Activations::Auto,
            kv_format: KvFormat::Bf16,
            disk_options: DiskTierOptions::default(),
            weight_bytes_cached: 0,
            row_exact_decode_projections: false,
            output_multiplier_folded: false,
            decode_tuning: crate::engine::decode_tuning::DecodeTuning::default(),
            decode_timing: None,
            active_paged_seq: 0,
            active_flat_session: false,
            sliding_cold_checkpoints: HashMap::new(),
            commit_flushed_dflash_seqs: HashSet::new(),
            prefill_runs: HashMap::new(),
            last_contended_prefill_window: None,
        })
    }
}

#[cfg(all(test, not(feature = "test-hooks")))]
pub(crate) mod spec_paged_settle_tests {
    #[allow(unused_imports)]
    pub(crate) use super::spec_paged_settle_tests_inner::{
        BLOCK_SIZE, maybe_tiny_inner, maybe_tiny_inner_sized, maybe_tiny_inner_with_shape,
    };
}
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod spec_paged_settle_tests {
    pub use super::spec_paged_settle_tests_inner::{
        BLOCK_SIZE, maybe_tiny_inner, maybe_tiny_inner_sized, maybe_tiny_inner_with_shape,
    };
}

#[cfg(test)]
mod draft_window_off_boundary_tests {
    use super::super::kv_cache::{compute_layer_kv_cache_groups, compute_layer_kv_cache_specs};
    use super::super::output_parser::SPEC_JSON;
    use super::super::state_disk::{CaptureOptions, MuseStateGeometry};
    use super::*;
    use crate::disk_tier::store::StateClass;
    use crate::models::muse_glimmer::dflash2::load_muse_dflash2_from_dir;
    use crate::models::qwen3_5::dflash2::write_test_checkpoint;
    use crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
    use crate::transformer::{AttentionKind, KVCacheDType};
    use std::sync::atomic::Ordering;

    #[test]
    fn off_boundary_decode_turn_end_captures_complete_2048_slot_packed_draft_window() {
        if !crate::engine::persistence::paged_kv_backend_available() {
            return;
        }
        const TEST_BS: u32 = 16;
        const SLIDING_WINDOW: u32 = 2048;
        const WIDTH: usize = 256;
        let json = format!(
            r#"{{"model_type":"muse_glimmer","image_token_id":60,
                "video_token_id":61,"out_hidden_size":{WIDTH},
                "projector_hidden_size":{WIDTH},"projector_hidden_act":"gelu",
                "text_config":{{
                  "model_type":"muse_glimmer_text",
                  "hidden_size":{WIDTH},"intermediate_size":{WIDTH},
                  "num_hidden_layers":4,
                  "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,
                  "vocab_size":64,"sliding_window":16,
                  "max_position_embeddings":4096,
                  "rms_norm_eps":1e-5,"post_norm_eps":1e-8,
                  "qk_scale_factor":1.0,"output_multiplier":1.0,
                  "final_logit_softcapping":20.0,
                  "tie_word_embeddings":true,
                  "layer_types":["sliding_attention","full_attention",
                                 "sliding_attention","full_attention"],
                  "layer_rope_theta":[500000.0,0,500000.0,0]}},
                "vision_config":{{"model_type":"muse_glimmer_vision",
                  "hidden_size":1536,"num_hidden_layers":50,
                  "intermediate_size":8960,"num_attention_heads":16,
                  "patch_size":14,"merge_size":2,"patch_temporal":2,
                  "pos_emb_height":32,"pos_emb_width":32,
                  "layer_norm_eps":1e-5}}}}"#
        );
        let config = MuseGlimmerConfig::from_json_str(&json).unwrap();
        let specs = compute_layer_kv_cache_specs(&config, TEST_BS, KVCacheDType::BFloat16).unwrap();
        let groups =
            compute_layer_kv_cache_groups(&config, TEST_BS, KVCacheDType::BFloat16, 4096).unwrap();
        let mut adapters = Vec::with_capacity(groups.len());
        for group in &groups {
            let blocks = match group.attention_kind {
                AttentionKind::Full => 512u32,
                AttentionKind::SlidingWindow { .. } => 512u32,
            };
            let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
                blocks, blocks, TEST_BS,
            )));
            let pool_cfg = mlx_paged_attn::PagedAttentionConfig {
                block_size: TEST_BS,
                num_kv_heads: 1,
                head_size: 32,
                num_layers: 2,
                ..mlx_paged_attn::PagedAttentionConfig::default()
            };
            let pool = match mlx_paged_attn::LayerKVPool::new_for_test(
                pool_cfg,
                blocks,
                2,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ) {
                Ok(p) => Arc::new(p),
                Err(err) if err.contains("No Metal device found") => return,
                Err(err) => panic!("LayerKVPool::new_for_test failed: {err}"),
            };
            let adapter = match group.attention_kind {
                AttentionKind::Full => PagedKVCacheAdapter::new(allocator, pool, TEST_BS),
                AttentionKind::SlidingWindow { sliding_window } => {
                    PagedKVCacheAdapter::new_sliding(allocator, pool, TEST_BS, sliding_window, 4096)
                }
            }
            .unwrap();
            adapters.push(adapter);
        }
        let coordinator = HybridKVCacheCoordinator::new(&specs, groups, adapters, 4).unwrap();
        let paged = MusePagedRuntime::from_coordinator(
            coordinator,
            Vec::new(),
            Vec::new(),
            PREFILL_STEP_SIZE as usize,
            Arc::new(CacheRecency::new()),
        );
        let mut inner = MuseGlimmerInner {
            model_id: next_muse_model_id(),
            embed_tokens: Embedding::new(64, WIDTH as u32).unwrap(),
            final_norm: RMSNorm::new(WIDTH as u32, Some(1e-5)).unwrap(),
            config,
            layers: Vec::new(),
            lm_head: None,
            caches: Vec::new(),
            tokenizer: None,
            response_template: Arc::new(
                ResponseTemplate::from_tokenizer_config_str(SPEC_JSON).unwrap(),
            ),
            cached_token_history: Vec::new(),
            turn_cancel: None,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
            dflash: None,
            dflash_turn_state: None,
            dflash_context: None,
            dflash2: None,
            dflash2_identity: None,
            dflash2_turn_contexts: HashMap::new(),
            scheduled_dflash_states: HashMap::new(),
            scheduled_dflash_verify: None,
            open_multi_lane_tree: None,
            prefetched_multi_lane_tree: None,
            cache_recency: Arc::new(CacheRecency::new()),
            paged: Some(paged),
            pool_guards: Vec::new(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            decode_share: DEFAULT_DECODE_SHARE,
            max_context: None,
            activations: Activations::Auto,
            kv_format: KvFormat::Bf16,
            disk_options: DiskTierOptions::default(),
            weight_bytes_cached: 0,
            row_exact_decode_projections: false,
            output_multiplier_folded: false,
            decode_tuning: crate::engine::decode_tuning::DecodeTuning::default(),
            decode_timing: None,
            active_paged_seq: 0,
            active_flat_session: false,
            sliding_cold_checkpoints: HashMap::new(),
            commit_flushed_dflash_seqs: HashSet::new(),
            prefill_runs: HashMap::new(),
            last_contended_prefill_window: None,
        };

        let work = std::env::temp_dir().join(format!(
            "muse_dw_off_boundary_{}_{}",
            std::process::id(),
            inner.model_id
        ));
        let draft_dir = work.join("draft");
        std::fs::create_dir_all(&draft_dir).unwrap();
        let draft_json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 64,
                "selector_top_k": 4,
                "target_layer_ids": [0, 2]
            },
            "head_dim": 64,
            "hidden_size": WIDTH,
            "intermediate_size": WIDTH,
            "is_causal": false,
            "layer_types": ["sliding_attention"],
            "max_position_embeddings": 4096,
            "num_attention_heads": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "num_target_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": SLIDING_WINDOW,
            "vocab_size": 64
        });
        write_test_checkpoint(&draft_dir, &draft_json).unwrap();
        let (draft, _) = load_muse_dflash2_from_dir(&draft_dir, &inner.config).unwrap();
        inner.dflash2_identity = draft.context_fusion_fingerprint().ok();
        inner.dflash2 = Some(draft);
        {
            let dflash2_cfg = inner.dflash2.as_ref().map(|d| &d.config);
            let rt = inner.paged.as_mut().unwrap();
            let geom = MuseStateGeometry::from_coordinator_and_draft(
                &inner.config,
                &rt.coordinator,
                dflash2_cfg,
            )
            .unwrap();
            rt.state_store.set_geometry(geom);
        }

        // Turn 1: record 2048 + 23 = 2071 rows via decode path (off 16-token boundary 2064).
        let seq1 = 101u32;
        let end_pos1 = SLIDING_WINDOW + 23; // 2071
        let boundary1 = (end_pos1 / TEST_BS) * TEST_BS; // 2064
        let tokens1: Vec<u32> = (0..end_pos1).map(|i| (i % 50) + 1).collect();
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(seq1).unwrap();
            rt.coordinator.reserve_rows_all(seq1, end_pos1).unwrap();
            rt.coordinator.record_tokens_all(seq1, &tokens1).unwrap();
            rt.seq_reuse_cache.insert(seq1, true);
        }
        let fused1 =
            MxArray::zeros(&[1, end_pos1 as i64, WIDTH as i64], Some(DType::BFloat16)).unwrap();
        inner.record_fused_to_draft_window_decode_best_effort(seq1, 0, &fused1);
        inner.maybe_capture_state_boundary_best_effort(
            seq1,
            &tokens1,
            boundary1,
            0,
            StateClass::Ordinary,
            CaptureOptions::default(),
        );
        let packed1 = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .store
            .entries()
            .find(|e| e.depth() == boundary1 as usize)
            .and_then(|e| e.ram())
            .and_then(|a| a.draft_window.clone())
            .expect("turn-1 off-boundary capture must publish a PackedDraftWindow");
        assert_eq!(packed1.slots, SLIDING_WINDOW);
        assert_eq!(packed1.begin, boundary1 - SLIDING_WINDOW); // 16
        assert_eq!(packed1.end, boundary1); // 2064
        assert!(packed1.is_complete_for(boundary1));

        // Turn 2: simulate ram_state restore (`packed1.to_window()` has 2048 slots)
        // followed by 23 more decoded rows (`end_pos2 = 2087`, off boundary `2080`).
        let seq2 = 102u32;
        let end_pos2 = boundary1 + 23; // 2087
        let boundary2 = (end_pos2 / TEST_BS) * TEST_BS; // 2080
        let tokens2: Vec<u32> = (0..end_pos2).map(|i| (i % 50) + 1).collect();
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(seq2).unwrap();
            rt.coordinator.reserve_rows_all(seq2, end_pos2).unwrap();
            rt.coordinator.record_tokens_all(seq2, &tokens2).unwrap();
            rt.seq_reuse_cache.insert(seq2, true);
            rt.draft_windows.insert(seq2, packed1.to_window().unwrap());
        }
        let fused2 = MxArray::zeros(&[1, 23, WIDTH as i64], Some(DType::BFloat16)).unwrap();
        inner.record_fused_to_draft_window_decode_best_effort(seq2, boundary1, &fused2);
        inner.maybe_capture_state_boundary_best_effort(
            seq2,
            &tokens2,
            boundary2,
            0,
            StateClass::Ordinary,
            CaptureOptions::default(),
        );
        let packed2 = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .store
            .entries()
            .find(|e| e.depth() == boundary2 as usize)
            .and_then(|e| e.ram())
            .and_then(|a| a.draft_window.clone())
            .expect("turn-2 post-restore off-boundary capture must publish a PackedDraftWindow");
        assert_eq!(packed2.slots, SLIDING_WINDOW);
        assert_eq!(packed2.begin, boundary2 - SLIDING_WINDOW); // 32
        assert_eq!(packed2.end, boundary2); // 2080
        assert!(packed2.is_complete_for(boundary2));

        // Second capture of the same complete boundary (both via guard-slotted live
        // device window and via guard-slotted `block_boundary_draft_window::Device`)
        // must reuse the existing entry without performing any device readback/repack.
        let seq3 = 103u32;
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(seq3).unwrap();
            rt.coordinator.reserve_rows_all(seq3, end_pos2).unwrap();
            rt.coordinator.record_tokens_all(seq3, &tokens2).unwrap();
            rt.seq_reuse_cache.insert(seq3, true);
        }
        let fused3 =
            MxArray::zeros(&[1, end_pos2 as i64, WIDTH as i64], Some(DType::BFloat16)).unwrap();
        inner.record_fused_to_draft_window_decode_best_effort(seq3, 0, &fused3);
        let before_reuse =
            super::super::state_disk::DEVICE_DRAFT_WINDOW_READBACK_COUNT.load(Ordering::Relaxed);
        inner.maybe_capture_state_boundary_best_effort(
            seq3,
            &tokens2,
            boundary2,
            0,
            StateClass::Ordinary,
            CaptureOptions::default(),
        );
        let after_live_reuse =
            super::super::state_disk::DEVICE_DRAFT_WINDOW_READBACK_COUNT.load(Ordering::Relaxed);
        assert_eq!(
            after_live_reuse, before_reuse,
            "second capture of complete entry via live guard-slotted device window must skip readback"
        );
        {
            let rt = inner.paged.as_mut().unwrap();
            let snap = rt
                .draft_windows
                .get_mut(&seq3)
                .unwrap()
                .detach_snapshot()
                .unwrap();
            rt.block_boundary_draft_window.insert(
                seq3,
                (boundary2, BoundaryDraftWindow::from_device(boundary2, snap)),
            );
        }
        inner.maybe_capture_state_boundary_best_effort(
            seq3,
            &tokens2,
            boundary2,
            0,
            StateClass::Ordinary,
            CaptureOptions::default(),
        );
        let after_boundary_reuse =
            super::super::state_disk::DEVICE_DRAFT_WINDOW_READBACK_COUNT.load(Ordering::Relaxed);
        assert_eq!(
            after_boundary_reuse, before_reuse,
            "second capture of complete entry via BoundaryDraftWindow::Device must skip readback"
        );
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .block_boundary_draft_window
                .get(&seq3)
                .and_then(|(_, bdw)| bdw.as_device())
                .is_some(),
            "reuse fast-path must leave the device boundary snapshot untouched"
        );

        // Restoring a full 2048-slot window, upgrading to 2048+bs guard slots,
        // and appending fewer than one block (5 tokens) must still satisfy the
        // shared logical coverage check used by both draft restore and governor
        // immediate-reclaim (`FreeNow`) classification.
        let seq4 = 104u32;
        let fused4 = MxArray::zeros(&[1, 5, WIDTH as i64], Some(DType::BFloat16)).unwrap();
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.draft_windows.insert(seq4, packed1.to_window().unwrap());
        }
        inner.record_fused_to_draft_window_decode_best_effort(seq4, boundary1, &fused4);
        let frontier4 = boundary1 + 5;
        let win4 = inner
            .paged
            .as_ref()
            .unwrap()
            .draft_windows
            .get(&seq4)
            .expect("guard-upgraded window must exist");
        assert_eq!(win4.slots(), SLIDING_WINDOW + TEST_BS);
        assert_eq!(win4.end(), frontier4);
        assert!(
            win4.begin() > frontier4.saturating_sub(win4.slots()),
            "guard-slot upgrade starts later than frontier - physical_slots"
        );
        assert!(
            inner.draft_window_covers_position(win4, frontier4),
            "restored + sub-block-appended guard-slotted window must remain immediately reclaimable"
        );

        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn cuda_and_default_state_disk_forward_arith_epochs_are_distinct() {
        use super::super::state_disk::{
            MUSE_CUDA_FORWARD_ARITH_VERSION, MUSE_FORWARD_ARITH_VERSION,
            cuda_forward_arith_version_with_modes, cuda_forward_arith_version_with_nvfp4_mode,
            cuda_nvfp4_math_mode_tag, resolved_cuda_nvfp4_math_mode_tag,
            resolved_cuda_q4ku_mode_tag, resolved_forward_arith_version,
        };
        use crate::kernels::hy4::Nvfp4PrefillMode;

        assert_eq!(MUSE_CUDA_FORWARD_ARITH_VERSION, "v4");
        assert_ne!(MUSE_CUDA_FORWARD_ARITH_VERSION, MUSE_FORWARD_ARITH_VERSION);
        assert_ne!(
            cuda_forward_arith_version_with_modes("auto-fp4act", "on"),
            cuda_forward_arith_version_with_modes("auto-fp4act", "off"),
        );
        let resolved = resolved_forward_arith_version();
        if crate::accelerator::cuda_ops_available() {
            let expected = cuda_forward_arith_version_with_modes(
                resolved_cuda_nvfp4_math_mode_tag(),
                resolved_cuda_q4ku_mode_tag(),
            );
            assert_eq!(resolved, expected);
            assert_eq!(
                resolved,
                cuda_forward_arith_version_with_nvfp4_mode(resolved_cuda_nvfp4_math_mode_tag())
            );
            assert!(
                resolved.starts_with("v4:nvfp4=") && resolved.contains(":q4ku="),
                "unexpected CUDA arith epoch: {resolved}"
            );
        } else {
            assert_eq!(resolved, MUSE_FORWARD_ARITH_VERSION);
        }

        // Blackwell (cc >= 12) distinguishes Auto+FP4act, Auto+BF16act, CublasFp4+FP4act,
        // CublasFp4+BF16act, and Bf16Tc (where FP4_ACT env has no effect).
        assert_eq!(
            cuda_nvfp4_math_mode_tag(12, Nvfp4PrefillMode::Auto, true),
            "auto-fp4act"
        );
        assert_eq!(
            cuda_nvfp4_math_mode_tag(12, Nvfp4PrefillMode::Auto, false),
            "auto-bf16act"
        );
        assert_eq!(
            cuda_nvfp4_math_mode_tag(12, Nvfp4PrefillMode::CublasFp4, true),
            "cublas-fp4act"
        );
        assert_eq!(
            cuda_nvfp4_math_mode_tag(12, Nvfp4PrefillMode::CublasFp4, false),
            "cublas-bf16act"
        );
        assert_eq!(
            cuda_nvfp4_math_mode_tag(12, Nvfp4PrefillMode::Bf16Tc, true),
            "bf16tc"
        );
        assert_eq!(
            cuda_nvfp4_math_mode_tag(12, Nvfp4PrefillMode::Bf16Tc, false),
            "bf16tc"
        );

        // Pre-Blackwell cc=10 never enables FP4 activation quantization (`fp4_act == false`).
        assert_eq!(
            cuda_nvfp4_math_mode_tag(10, Nvfp4PrefillMode::Auto, true),
            "auto-bf16act"
        );
        assert_eq!(
            cuda_nvfp4_math_mode_tag(10, Nvfp4PrefillMode::CublasFp4, true),
            "cublas-bf16act"
        );

        // Pre-cc10 (e.g. Ada sm_89) always runs BF16 TC MMA regardless of env toggles.
        assert_eq!(
            cuda_nvfp4_math_mode_tag(8, Nvfp4PrefillMode::Auto, true),
            "bf16tc"
        );
        assert_eq!(
            cuda_nvfp4_math_mode_tag(8, Nvfp4PrefillMode::CublasFp4, true),
            "bf16tc"
        );

        // Distinct NVFP4 math modes produce distinct CUDA arith version strings.
        assert_ne!(
            cuda_forward_arith_version_with_nvfp4_mode("auto-fp4act"),
            cuda_forward_arith_version_with_nvfp4_mode("bf16tc")
        );
        assert_ne!(
            cuda_forward_arith_version_with_nvfp4_mode("auto-fp4act"),
            cuda_forward_arith_version_with_nvfp4_mode("auto-bf16act")
        );
    }

    #[test]
    fn cuda_nvfp4_lm_head_logits_and_greedy_argmax_match_unfused() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        use crate::models::quantized_linear::{
            NVFP4_BITS, NVFP4_GROUP_SIZE, NVFP4_MODE, QuantizedLinear,
        };
        let vocab = 1024usize;
        let hidden = 256usize;
        let softcap = 20.0f32;
        let outer_val = 2.5f32;

        let json = format!(
            r#"{{"model_type":"muse_glimmer","image_token_id":60,
                "video_token_id":61,"out_hidden_size":{hidden},
                "projector_hidden_size":{hidden},"projector_hidden_act":"gelu",
                "text_config":{{
                  "model_type":"muse_glimmer_text",
                  "hidden_size":{hidden},"intermediate_size":{hidden},
                  "num_hidden_layers":1,
                  "num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,
                  "vocab_size":{vocab},"sliding_window":16,
                  "max_position_embeddings":4096,
                  "rms_norm_eps":1e-5,"post_norm_eps":1e-8,
                  "qk_scale_factor":1.0,"output_multiplier":1.0,
                  "final_logit_softcapping":{softcap},
                  "tie_word_embeddings":false,
                  "layer_types":["full_attention"],"layer_rope_theta":[0]}},
                "vision_config":{{"model_type":"muse_glimmer_vision",
                  "hidden_size":1536,"num_hidden_layers":1,
                  "intermediate_size":8960,"num_attention_heads":16,
                  "patch_size":14,"merge_size":2,"patch_temporal":2,
                  "pos_emb_height":32,"pos_emb_width":32,
                  "layer_norm_eps":1e-5}}}}"#
        );
        let cfg = MuseGlimmerConfig::from_json_str(&json).unwrap();

        let mut rng = 7777u64;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 40) as u32) as f32 / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        let w_vals: Vec<f32> = (0..vocab * hidden)
            .map(|_| next_f32() * (4.0 / (hidden as f32).sqrt()))
            .collect();
        let w_f32 = MxArray::from_float32(&w_vals, &[vocab as i64, hidden as i64]).unwrap();
        let mut q = std::ptr::null_mut();
        let mut s = std::ptr::null_mut();
        let mut b = std::ptr::null_mut();
        assert!(unsafe {
            mlx_sys::mlx_quantize(
                w_f32.as_raw_ptr(),
                NVFP4_GROUP_SIZE,
                NVFP4_BITS,
                c"nvfp4".as_ptr(),
                &mut q,
                &mut s,
                &mut b,
            )
        });
        let w_q = MxArray::from_handle(q, "muse_lm_nvfp4_w").unwrap();
        let s_q = MxArray::from_handle(s, "muse_lm_nvfp4_s").unwrap();
        let mut ql = QuantizedLinear::new(
            w_q.clone(),
            s_q.clone(),
            None,
            None,
            NVFP4_GROUP_SIZE,
            NVFP4_BITS,
            NVFP4_MODE.to_string(),
        )
        .with_outer_scale(MxArray::from_float32(&[outer_val], &[1]).unwrap());
        ql.eval_packed_arrays("muse_lm_nvfp4").unwrap();
        let _ = ql.ensure_cuda_device();
        let w_deq_t = ql
            .dequantized_weight()
            .unwrap()
            .transpose(Some(&[1, 0]))
            .unwrap();

        let embed = Embedding::new_uninitialized(vocab as u32, hidden as u32).unwrap();
        let norm_w = MxArray::ones(&[hidden as i64], Some(DType::BFloat16)).unwrap();
        let final_norm = RMSNorm::from_weight(&norm_w, Some(1e-6)).unwrap();
        let inner = MuseGlimmerInner {
            model_id: next_muse_model_id(),
            embed_tokens: embed,
            final_norm,
            config: cfg,
            layers: Vec::new(),
            lm_head: Some(LinearProj::Quantized(ql)),
            caches: Vec::new(),
            tokenizer: None,
            response_template: Arc::new(
                ResponseTemplate::from_tokenizer_config_str(SPEC_JSON).unwrap(),
            ),
            cached_token_history: Vec::new(),
            turn_cancel: None,
            gen_defaults: crate::engine::ModelGenerationDefaults::default(),
            dflash: None,
            dflash_turn_state: None,
            dflash_context: None,
            dflash2: None,
            dflash2_identity: None,
            dflash2_turn_contexts: HashMap::new(),
            scheduled_dflash_states: HashMap::new(),
            scheduled_dflash_verify: None,
            open_multi_lane_tree: None,
            prefetched_multi_lane_tree: None,
            cache_recency: Arc::new(CacheRecency::new()),
            paged: None,
            pool_guards: Vec::new(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            decode_share: DEFAULT_DECODE_SHARE,
            max_context: None,
            activations: Activations::Auto,
            kv_format: KvFormat::Bf16,
            disk_options: DiskTierOptions::default(),
            weight_bytes_cached: 0,
            row_exact_decode_projections: false,
            output_multiplier_folded: false,
            decode_tuning: crate::engine::decode_tuning::DecodeTuning::default(),
            decode_timing: None,
            active_paged_seq: 0,
            active_flat_session: false,
            sliding_cold_checkpoints: HashMap::new(),
            commit_flushed_dflash_seqs: HashSet::new(),
            prefill_runs: HashMap::new(),
            last_contended_prefill_window: None,
        };

        for &m in &[1usize, 4, 8, 28, 32] {
            let x_vals: Vec<f32> = (0..m * hidden).map(|_| next_f32()).collect();
            let x = MxArray::from_float32(&x_vals, &[m as i64, hidden as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let logits = inner.project_logits_from_normed_2d(&x, false).unwrap();
            assert_eq!(logits.dtype().unwrap(), DType::Float32);
            let ids = inner.project_logits_from_normed_2d(&x, true).unwrap();
            assert_eq!(ids.dtype().unwrap(), DType::Int32);
            let raw_ref = x.astype(DType::Float32).unwrap().matmul(&w_deq_t).unwrap();
            MxArray::eval_arrays_with_context(&[&logits, &ids, &raw_ref], "muse_nvfp4_lm_eval")
                .unwrap();
            let got_logits = logits.to_float32().unwrap();
            let got_ids = ids.to_int32().unwrap();
            let ref_raw = raw_ref.to_float32().unwrap();
            let want_logits: Vec<f32> = ref_raw
                .iter()
                .map(|&v| softcap * (v / softcap).tanh())
                .collect();

            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&g, &w) in got_logits.iter().zip(want_logits.iter()) {
                let d = f64::from(g) - f64::from(w);
                num += d * d;
                den += f64::from(w) * f64::from(w);
            }
            let rel = (num.sqrt() / den.sqrt().max(1e-12)) as f32;
            assert!(rel < 1.5e-2, "Muse NVFP4 lm_head M={m}: rel_l2={rel:.4e}");

            for r in 0..m {
                let row = &got_logits[r * vocab..(r + 1) * vocab];
                let (best_i, _) = row.iter().enumerate().fold(
                    (0usize, f32::NEG_INFINITY),
                    |(bi, bv), (i, &val)| {
                        if val > bv { (i, val) } else { (bi, bv) }
                    },
                );
                assert_eq!(
                    got_ids[r], best_i as i32,
                    "Muse NVFP4 lm_head argmax mismatch at M={m} row={r}"
                );
            }
        }
    }
}
