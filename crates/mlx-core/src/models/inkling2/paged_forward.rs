//! Paged forward path, fused Metal kernel wiring, and [`PagedBackend`] / [`ChatBackend`]
//! integration for [`Inkling2Model`].
//!
//! Wires all Phase 3A fused Metal primitives into Inkling-2-Mini's 48-visit looped forward:
//! - `inkling2_loop_blend_rms_norm` (FP32 no-FMA cross-pass blend + sublayer RMSNorm)
//! - `inkling2_sconv_k4` (static SWA + dynamic Global causal `k=4` ShortConv)
//! - `inkling2_situ` (fused SiTU activation with optional per-expert `outer_scale`)
//! - `inkling2_gate_sink` (`O * sigmoid(gate) * sigmoid(lse - sink)`)
//! - `inkling2_paged_prefill_attention` (in-place G=3 D=128 MPP prefill/verify with SWA page skip
//!   and zero-bias `q8q` fast path)
//! - `inkling2_paged_attention` (varlen decode/verify over INT8 32-token KTM and BF16 pools)
//!
//! Supports:
//! - Chunked in-place prefill (up to 2048 rows/chunk, pruning expired SWA blocks after each chunk)
//! - Single-sequence and batched `[N, 1]` decode
//! - Multi-row varlen verify (`[N * K]` rows, for Phase 5 DSpark)

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mlx_paged_attn::CacheRecency;
use mlx_paged_attn::prefill_plan::{self, Pass};
use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};
use crate::engine::backend::{
    ChatBackend, ChunkSink, DecodeStep, FinalizeArgs, PagedBackend, PagedPrefix, ResetScope,
    SaveStateArgs, StreamEmitter, TurnOutput, TurnSetup, WholeTurnArgs,
};
use crate::engine::hybrid_scheduler::ScheduledPrefillPass;
use crate::engine::paged_epilogue::{FinalTokenPolicy, reconcile_paged_surplus};
use crate::engine::paged_stepper::{EvalPolicy, PagedStepModel, PagedStepper};
use crate::engine::paged_turn::run_paged_turn;
use crate::engine::plan::{
    ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan, SpeculativeKind,
    SpeculativePlan,
};
use crate::engine::types::{ChatConfig, ChatResult, ChatStreamChunk, PrefixBreakpointHint};
use crate::models::qwen3_5::dflash2_state::store::StateClass;
use crate::models::qwen3_5::draft_context::DraftContextWindow;
use crate::stream::{Stream, StreamContext};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};
use crate::tools::inkling::{
    CONTENT_MODEL_END_SAMPLING_ID, CONTENT_THINKING_ID, END_MESSAGE_ID, IMAGE_PAD_ID,
    Inkling2RenderOptions, InklingOutputMarkerIds, InklingParserState, InklingStreamParser,
    InklingToolSpec, count_inkling2_reasoning_tokens_with_ids, output_marker_for_token_id,
    parse_inkling2_tokens, parse_reasoning_effort, render_inkling2_chat_messages_to_ids,
    render_inkling2_chat_messages_to_ids_with_boundaries_and_hints,
};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, PagedRaggedRow, SeqId};

use super::attention::global_log_scale_tau_for_positions;
use super::attn_res::{ATTN_RES_EPS, apply_sublayer_rms_norm};
use super::config::Inkling2Config;
use super::dflash2::Inkling2DraftContext;
use super::dspark::Inkling2DsparkContext;
#[cfg(target_os = "macos")]
use super::kernels::inkling2_oproj_sconv_k4_ragged_attn_res_tree;
use super::kernels::{
    Inkling2KvDtype, inkling2_block_attn_res, inkling2_lm_head_softcap,
    inkling2_lm_head_softcap_argmax, inkling2_oproj_sconv_k4_ragged_tree,
    inkling2_paged_attention_ex_tree_validated, inkling2_paged_prefill_attention_ex_tree_validated,
    inkling2_paged_prefill_mpp_supported, inkling2_qr_clip,
    inkling2_qr_clip_sconv_k4_kv_prep_paged_tree,
};
use super::kv_cache::{
    Inkling2KVCacheCoordinator, Inkling2PagedConfig, default_inkling2_paged_prefill_max_chunk,
};
use super::model::{AttnInputNorm, Inkling2Inner, Inkling2PhysicalLayer, overwrite_image_pad_rows};
use super::short_conv::{
    Inkling2ShortConvState, Inkling2ShortConvTape, LazyTapeSlot, StreamShortConvTape, TapeTargets,
    VisitShortConvState, VisitShortConvTape, fused_short_conv_kv_prep_taped_tree_targets,
    fused_short_conv_ragged_residual_taped_tree_targets,
};
use super::state_disk::{
    BoundaryDraftWindow, CaptureOptions, Inkling2StateStore, PackedDraftWindow,
    planned_rolling_checkpoints,
};
use super::vision::{expand_image_tokens, expand_image_tokens_with_spans, probe_image_grid_bytes};

/// Maximum token count for single-dispatch batched cross-pass `BlockAttnRes` (`[48, T, D]`).
///
/// Decode and speculative verify waves (`T <= 32`) benefit from amortizing all 12 core layers'
/// cross-pass reads into one `Q = 48` dispatch while bounding the transient buffer to at most
/// `13.5 MiB` FP32 / `6.75 MiB` BF16 (`48 * 32 * 2304`). Larger prefill chunks (`T > 32`) use
/// per-layer 4-query `BlockAttnRes`, which already saturates the GPU (`4 * T >= 132..8192` TGs)
/// without allocating an `864 MiB` transient buffer at `T = 2048`.
const MAX_BATCHED_CROSS_PASS_TOKENS: usize = 32;

/// Per-run performance summary returned by [`Inkling2Model::generate_greedy_paged`].
#[derive(Debug, Clone, Copy)]
pub struct Inkling2PagedPerf {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub swa_blocks_pruned: u32,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Test-only hook: force `record_fused_draft_window` to return an error for one `SeqId`
    /// so unit tests can verify best-effort AR draft-window isolation without touching target logits.
    pub static FAIL_DRAFT_WINDOW_CAPTURE_SEQ: std::cell::Cell<Option<SeqId>> =
        const { std::cell::Cell::new(None) };

    /// Test-only hook: force `stage_prefill_unit_subs` to return an error on scheduled draft
    /// append at `(seq_id, first_pos)` so unit tests can verify failed multi-sub-slice prefill
    /// commits leave `StateStore` checkpoints and block marks untouched.
    pub static FAIL_PREFILL_DRAFT_APPEND_AT: std::cell::Cell<Option<(SeqId, u32)>> =
        const { std::cell::Cell::new(None) };
}

/// Restored 4-bit DFlash2 context window handed from `install_state_hit_sync` to either
/// `prime_dspark_prefix_state` (exclusive lane) or `begin_scheduled_dspark` (scheduled lane).
#[derive(Clone, Debug)]
pub struct RestoredDraftContext {
    pub depth: u32,
    pub suffix_len: usize,
    pub window: Option<PackedDraftWindow>,
}

/// One prefill sub-slice staged after all fallible draft appends succeed, awaiting publication
/// into `block_boundary_conv`, `block_boundary_draft_window`, and `StateStore`.
struct StagedPrefillBoundary {
    end: usize,
    conv_after: Inkling2ShortConvState,
    draft_window: Option<(u32, BoundaryDraftWindow)>,
    draft_window_invalidated: bool,
}

/// Complete staged boundary bundle for an atomic prefill unit `[unit_start..unit_end)`.
struct StagedPrefillUnit {
    prior_boundary_draft_window: Option<(u32, BoundaryDraftWindow)>,
    boundaries: Vec<StagedPrefillBoundary>,
}

/// Two-slot history of block-aligned ShortConv snapshots for a single sequence.
///
/// Keeps the deepest recorded boundary in `current` and the immediately preceding
/// deeper-replaced boundary in `previous`, so rolling back a trailing stop token
/// across a `block_size` (32-token) boundary rewinds cleanly instead of leaving a
/// stale `boundary > recorded` snapshot that skips capture or corrupts the next turn.
#[derive(Clone)]
pub struct BoundaryConvHistory {
    pub current: (u32, Inkling2ShortConvState),
    pub previous: Option<(u32, Inkling2ShortConvState)>,
}

/// Per-sequence normalized block-aligned extra capture boundaries, separated by provenance so
/// dynamic shared-prefix coalescing boundaries can be unregistered without touching static
/// structural breakpoints while enforcing [`super::scheduler::MAX_EXTRA_CAPTURE_BOUNDARIES_PER_SEQ`]
/// on the union of distinct boundaries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeqCaptureBoundaries {
    pub structural: BTreeSet<u32>,
    pub shared: BTreeSet<u32>,
}

impl SeqCaptureBoundaries {
    pub fn is_empty(&self) -> bool {
        self.structural.is_empty() && self.shared.is_empty()
    }

    pub fn contains(&self, boundary: &u32) -> bool {
        self.structural.contains(boundary) || self.shared.contains(boundary)
    }

    pub fn union_len(&self) -> usize {
        self.structural.union(&self.shared).count()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn len(&self) -> usize {
        self.union_len()
    }

    pub fn iter(&self) -> std::collections::btree_set::Union<'_, u32> {
        self.structural.union(&self.shared)
    }
}

impl<'a> IntoIterator for &'a SeqCaptureBoundaries {
    type Item = &'a u32;
    type IntoIter = std::collections::btree_set::Union<'a, u32>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Runtime state owned by [`Inkling2Inner`] for block-paged hybrid inference.
pub struct Inkling2PagedRuntime {
    pub coordinator: Inkling2KVCacheCoordinator,
    /// Per-sequence 48-visit ShortConv rolling states (`k`, `v`, `attn_post`, `mlp_post`).
    pub conv_states: HashMap<SeqId, Inkling2ShortConvState>,
    /// Pre-step ShortConv snapshot for decode steps so `reconcile_paged_request_tokens`
    /// can roll back one trailing stop token without desynchronizing ShortConv state.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) prev_conv_snapshots: HashMap<SeqId, (u32, Inkling2ShortConvState)>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub prev_conv_snapshots: HashMap<SeqId, (u32, Inkling2ShortConvState)>,
    /// Two-slot history of exact ShortConv snapshots at complete `block_size` boundaries
    /// reached by `seq_id`, so `StateClass::Ordinary` / preemption capture pairs exact SWA
    /// blocks with exact ShortConv even after a rollback across a block boundary.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) block_boundary_conv: HashMap<SeqId, BoundaryConvHistory>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub block_boundary_conv: HashMap<SeqId, BoundaryConvHistory>,
    /// Live per-sequence 4-bit quantized DFlash2 fused context ring buffer.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) draft_windows: HashMap<SeqId, DraftContextWindow>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub draft_windows: HashMap<SeqId, DraftContextWindow>,
    /// Exact 4-bit DFlash2 context window snapshotted at the deepest complete `block_size`
    /// boundary reached by `seq_id`, paired with `block_boundary_conv` on state capture.
    /// Live prefill/decode stores a detached device-side [`DraftContextWindow`] and defers
    /// host serialization to `capture_boundary_with_window`; restored turns store the already-packed
    /// [`PackedDraftWindow`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) block_boundary_draft_window: HashMap<SeqId, (u32, BoundaryDraftWindow)>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub block_boundary_draft_window: HashMap<SeqId, (u32, BoundaryDraftWindow)>,
    /// Restored DFlash2 context window metadata staged by `install_state_hit_sync` for the
    /// speculative draft lane to consume when initializing at `depth > 0`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) restored_draft_windows: HashMap<SeqId, RestoredDraftContext>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub restored_draft_windows: HashMap<SeqId, RestoredDraftContext>,
    /// Per-sequence cache publication policy (`reuse_cache`) recorded when preparing a turn so
    /// preemption never publishes checkpoints or prefix blocks for opted-out (`false`) turns.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) seq_reuse_cache: HashMap<SeqId, bool>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub seq_reuse_cache: HashMap<SeqId, bool>,
    /// Per-sequence `cache_salt` recorded when preparing a turn so periodic decode rolling
    /// checkpoints publish under the exact same cache namespace as prefill and turn-end capture.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) seq_cache_salt: HashMap<SeqId, u64>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub seq_cache_salt: HashMap<SeqId, u64>,
    /// Qwen 3.8-style hybrid prefix state store (RAM + optional StateDisk SSD cache).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) state_store: Inkling2StateStore,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub state_store: Inkling2StateStore,
    pub active_seq: SeqId,
    pub prefill_chunk_size: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) paged_finalize_error: Option<String>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub paged_finalize_error: Option<String>,
    /// True only while executing an exclusive barrier turn (`execute_chat_barrier`), enabling
    /// on-demand idle-owner and `StateStore` KV reclaim on allocation pressure.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) exclusive_turn_active: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub exclusive_turn_active: bool,
    /// Active scheduled sequence IDs (`Waiting`, `Running`, `WaitingForSsd`) synced from
    /// `HybridSchedulerState` so scheduled Group 1 SWA reclaim never evicts a live lane.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) active_scheduled_seqs: HashSet<SeqId>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub active_scheduled_seqs: HashSet<SeqId>,
    /// Expanded `(token_position, digest_word)` image identity positions for the currently
    /// installed owner's paged session (used by `build_paged_extra_keys` on both multimodal
    /// turns and live text continuations so Group 0 `PrefixRegistry` is never poisoned).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) cached_paged_image_token_positions: Vec<(u32, u64)>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub cached_paged_image_token_positions: Vec<(u32, u64)>,
    /// Per-sequence image lineage `(image_key, token_positions)` so concurrent scheduled lanes
    /// (e.g. `preempt_scheduled_cache` / `maybe_capture_rolling_checkpoint`) always know whether
    /// `seq_id` carries image KV even when another owner is currently installed on `self`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) seq_image_lineage: HashMap<SeqId, (u64, Vec<(u32, u64)>)>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub seq_image_lineage: HashMap<SeqId, (u64, Vec<(u32, u64)>)>,
    /// Per-sequence normalized block-aligned extra capture boundaries (from structural static-prefix
    /// breakpoints or shared-prefix coalescing), captured as durable `StateClass::Ordinary` prompt
    /// heads (`is_head = true`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) seq_extra_capture_boundaries: HashMap<SeqId, SeqCaptureBoundaries>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub seq_extra_capture_boundaries: HashMap<SeqId, SeqCaptureBoundaries>,
    /// Persistent per-lane FP32 MPP attention workspaces reused across steady-state verify waves
    /// (up to `16 MiB` per lane slot, reused only once `ws.is_available()` confirms the prior wave
    /// finished and detached its MLX graph node).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) persistent_mpp_workspaces: Vec<Option<MxArray>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub persistent_mpp_workspaces: Vec<Option<MxArray>>,
    /// Turn-scoped multimodal payload metadata staged by `run_paged_multimodal_turn`, read by
    /// `prime_prefix_state` (for `extra_keys` prefix lookup) and consumed by `paged_prefill*`
    /// (for reusing upfront-encoded suffix embeddings or skipping ViT on cached images).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) pending_multimodal: Option<PendingMultimodalTurn>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub pending_multimodal: Option<PendingMultimodalTurn>,
    /// Sequences whose `prime_dspark_prefix_state` preserved an image-covering target prefix
    /// without a restorable draft context and must run AR fallback during `paged_prefill_with_draft_state`
    /// and `begin_dspark_decode` instead of discarding the target prefix and re-running ViT.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) dspark_ar_fallback_seqs: HashSet<SeqId>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub dspark_ar_fallback_seqs: HashSet<SeqId>,
    /// Lazily concatenated `[total_q, D]` FP32 cross-pass `msg_queries` across all physical core
    /// layers (`layers[core_start..core_end]`) plus each physical layer's starting stream offset
    /// (`Some(offset)` iff `layers[phys_idx].loop_ctrl.is_some()`). Built once on first Pass-1
    /// entry so Pass 1 and Pass 2 run ONE batched `BlockAttnRes` dispatch instead of 24!
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) batched_cross_pass_queries: Option<(MxArray, Vec<Option<usize>>)>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub batched_cross_pass_queries: Option<(MxArray, Vec<Option<usize>>)>,
    /// Last wall-clock timestamp at which an active CUDA turn ran a `Tick::Full` StateDisk pass,
    /// bounding mid-turn SSD progress to at most once per
    /// [`super::scheduler::CUDA_ACTIVE_FULL_TICK_INTERVAL`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) last_cuda_active_disk_tick: Option<Instant>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub last_cuda_active_disk_tick: Option<Instant>,
}

/// One image staged for a paged multimodal turn before prefix lookup decides whether its ViT
/// encoding can be skipped.
pub struct PendingMultimodalImage {
    pub bytes: Vec<u8>,
    /// First `IMAGE_PAD_ID` token index belonging to this image in `expanded_tokens`.
    pub pad_start: usize,
    /// One-past-the-last `IMAGE_PAD_ID` token index belonging to this image in `expanded_tokens`.
    pub pad_end: usize,
    /// Full `[pad_end - pad_start, D]` ViT embeddings pre-encoded before `prime_prefix_state`
    /// mutates `seq_id` when the read-only prefix probe shows this image is uncached.
    pub pre_encoded: Option<MxArray>,
}

/// Turn-scoped multimodal metadata staged across `prime_prefix_state` -> `paged_prefill*`.
pub struct PendingMultimodalTurn {
    pub image_key: u64,
    pub image_token_positions: Vec<(u32, u64)>,
    pub extra_keys: Vec<Vec<u64>>,
    pub images: Vec<PendingMultimodalImage>,
}

impl Inkling2PagedRuntime {
    pub fn new(config: &Inkling2Config, paged_cfg: Inkling2PagedConfig) -> Result<Self> {
        Self::new_with_recency(config, paged_cfg, Arc::new(CacheRecency::new()))
    }

    pub(crate) fn new_with_recency(
        config: &Inkling2Config,
        paged_cfg: Inkling2PagedConfig,
        recency: Arc<CacheRecency>,
    ) -> Result<Self> {
        let prefill_chunk_size = (paged_cfg.max_chunk as usize)
            .clamp(1, default_inkling2_paged_prefill_max_chunk() as usize);
        let coordinator = Inkling2KVCacheCoordinator::new_for_config_with_recency(
            config,
            paged_cfg,
            Arc::clone(&recency),
        )?;
        let block_size = coordinator.block_size();
        let mut state_store = Inkling2StateStore::new(block_size, recency);
        if let Ok(geom) =
            super::state_disk::Inkling2StateGeometry::from_coordinator(config, &coordinator)
        {
            state_store.set_geometry(geom);
        }
        Ok(Self {
            coordinator,
            conv_states: HashMap::new(),
            prev_conv_snapshots: HashMap::new(),
            block_boundary_conv: HashMap::new(),
            draft_windows: HashMap::new(),
            block_boundary_draft_window: HashMap::new(),
            restored_draft_windows: HashMap::new(),
            seq_reuse_cache: HashMap::new(),
            seq_cache_salt: HashMap::new(),
            state_store,
            active_seq: 0,
            prefill_chunk_size,
            paged_finalize_error: None,
            exclusive_turn_active: false,
            active_scheduled_seqs: HashSet::new(),
            cached_paged_image_token_positions: Vec::new(),
            seq_image_lineage: HashMap::new(),
            seq_extra_capture_boundaries: HashMap::new(),
            persistent_mpp_workspaces: Vec::new(),
            pending_multimodal: None,
            dspark_ar_fallback_seqs: HashSet::new(),
            batched_cross_pass_queries: None,
            last_cuda_active_disk_tick: None,
        })
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn from_coordinator(
        coordinator: Inkling2KVCacheCoordinator,
        max_chunk: u32,
        recency: Arc<CacheRecency>,
    ) -> Self {
        Self::from_coordinator_inner(coordinator, max_chunk, recency)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_coordinator(
        coordinator: Inkling2KVCacheCoordinator,
        max_chunk: u32,
        recency: Arc<CacheRecency>,
    ) -> Self {
        Self::from_coordinator_inner(coordinator, max_chunk, recency)
    }

    fn from_coordinator_inner(
        coordinator: Inkling2KVCacheCoordinator,
        max_chunk: u32,
        recency: Arc<CacheRecency>,
    ) -> Self {
        let block_size = coordinator.block_size();
        let prefill_chunk_size =
            (max_chunk as usize).clamp(1, default_inkling2_paged_prefill_max_chunk() as usize);
        Self {
            coordinator,
            conv_states: HashMap::new(),
            prev_conv_snapshots: HashMap::new(),
            block_boundary_conv: HashMap::new(),
            draft_windows: HashMap::new(),
            block_boundary_draft_window: HashMap::new(),
            restored_draft_windows: HashMap::new(),
            seq_reuse_cache: HashMap::new(),
            seq_cache_salt: HashMap::new(),
            state_store: Inkling2StateStore::new(block_size, recency),
            active_seq: 0,
            prefill_chunk_size,
            paged_finalize_error: None,
            exclusive_turn_active: false,
            active_scheduled_seqs: HashSet::new(),
            cached_paged_image_token_positions: Vec::new(),
            seq_image_lineage: HashMap::new(),
            seq_extra_capture_boundaries: HashMap::new(),
            persistent_mpp_workspaces: Vec::new(),
            pending_multimodal: None,
            dspark_ar_fallback_seqs: HashSet::new(),
            batched_cross_pass_queries: None,
            last_cuda_active_disk_tick: None,
        }
    }

    /// Lazily concatenate all core layers' `[4, D]` FP32 `msg_queries` into one `[total_q, D]`
    /// FP32 tensor (with per-physical-layer starting stream offsets) for single-dispatch batched
    /// cross-pass `BlockAttnRes` at Pass 1 and Pass 2 entry on Metal and CUDA.
    pub(crate) fn ensure_batched_cross_pass_queries(
        &mut self,
        layers: &[Inkling2PhysicalLayer],
        core_start: usize,
        core_end: usize,
    ) -> Result<Option<(&MxArray, &[Option<usize>])>> {
        if self.batched_cross_pass_queries.is_none() {
            let mut offsets = vec![None; layers.len()];
            let mut parts: Vec<&MxArray> = Vec::new();
            let mut next_off = 0usize;
            for (phys_idx, layer) in layers.iter().enumerate().take(core_end).skip(core_start) {
                if let Some(ref ctrl) = layer.loop_ctrl {
                    let q_cnt = ctrl.msg_queries.shape_at(0)? as usize;
                    offsets[phys_idx] = Some(next_off);
                    parts.push(&ctrl.msg_queries);
                    next_off += q_cnt;
                }
            }
            if parts.is_empty() {
                return Ok(None);
            }
            let stacked = if parts.len() == 1 {
                parts[0].clone()
            } else {
                MxArray::concatenate_many(parts, Some(0))?
            };
            self.batched_cross_pass_queries = Some((stacked, offsets));
        }
        Ok(self
            .batched_cross_pass_queries
            .as_ref()
            .map(|(q, offs)| (q, offs.as_slice())))
    }

    /// Whether live sequence `seq_id` is bound to `cache_salt` across both Group 0's
    /// adapter-bound `request_cache_salt` and `seq_cache_salt`. Fails closed when neither
    /// salt is recorded or when either disagrees with `cache_salt`.
    pub(crate) fn live_seq_matches_cache_salt(&self, seq_id: SeqId, cache_salt: u64) -> bool {
        let adapter_salt = self
            .coordinator
            .full_adapter()
            .request_cache_salt_for(seq_id);
        let runtime_salt = self.seq_cache_salt.get(&seq_id).copied();
        match (adapter_salt, runtime_salt) {
            (Some(a), Some(r)) => a == cache_salt && r == cache_salt,
            (Some(a), None) => a == cache_salt,
            (None, Some(r)) => r == cache_salt,
            (None, None) => false,
        }
    }

    /// Resolve expanded image placeholder `(token_pos, digest_word)` positions for `seq_id`,
    /// preferring per-sequence `seq_image_lineage` over the active owner's cached slice.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn seq_image_lineage_positions(&self, seq_id: SeqId) -> &[(u32, u64)] {
        self.seq_image_lineage_positions_inner(seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn seq_image_lineage_positions(&self, seq_id: SeqId) -> &[(u32, u64)] {
        self.seq_image_lineage_positions_inner(seq_id)
    }

    fn seq_image_lineage_positions_inner(&self, seq_id: SeqId) -> &[(u32, u64)] {
        if let Some((_, positions)) = self.seq_image_lineage.get(&seq_id) {
            positions.as_slice()
        } else if self.active_seq == seq_id {
            self.cached_paged_image_token_positions.as_slice()
        } else {
            &[]
        }
    }

    /// Build per-block `extra_keys` for `seq_id` over `total_tokens` (empty for text turns;
    /// `build_paged_extra_keys(total_tokens, block_size, positions)` for image-lineage turns).
    pub(crate) fn seq_extra_keys(&self, seq_id: SeqId, total_tokens: usize) -> Vec<Vec<u64>> {
        let positions = self.seq_image_lineage_positions(seq_id);
        if positions.is_empty() {
            Vec::new()
        } else {
            crate::engine::build_paged_extra_keys(
                total_tokens,
                self.coordinator.block_size(),
                positions,
            )
        }
    }

    fn push_block_boundary_conv(
        &mut self,
        seq_id: SeqId,
        boundary: u32,
        conv: Inkling2ShortConvState,
    ) {
        match self.block_boundary_conv.get_mut(&seq_id) {
            Some(hist) if boundary > hist.current.0 => {
                let prev = std::mem::replace(&mut hist.current, (boundary, conv));
                hist.previous = Some(prev);
            }
            Some(hist) if boundary == hist.current.0 => {
                hist.current = (boundary, conv);
            }
            Some(hist) => {
                hist.current = (boundary, conv);
                hist.previous = None;
            }
            None => {
                self.block_boundary_conv.insert(
                    seq_id,
                    BoundaryConvHistory {
                        current: (boundary, conv),
                        previous: None,
                    },
                );
            }
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn current_block_boundary_conv(
        &self,
        seq_id: SeqId,
    ) -> Option<(u32, Inkling2ShortConvState)> {
        self.block_boundary_conv
            .get(&seq_id)
            .map(|hist| hist.current.clone())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn current_block_boundary_conv(
        &self,
        seq_id: SeqId,
    ) -> Option<(u32, Inkling2ShortConvState)> {
        self.block_boundary_conv
            .get(&seq_id)
            .map(|hist| hist.current.clone())
    }

    /// Rewind `block_boundary_conv[seq_id]` (and any future draft-window state) so no snapshot
    /// deeper than `target_len` survives a rollback across a `block_size` boundary. Promotes
    /// `previous` if `previous.0 <= target_len`, otherwise removes the entry cleanly.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn rewind_block_boundary_conv(&mut self, seq_id: SeqId, target_len: u32) {
        self.rewind_block_boundary_conv_inner(seq_id, target_len);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn rewind_block_boundary_conv(&mut self, seq_id: SeqId, target_len: u32) {
        self.rewind_block_boundary_conv_inner(seq_id, target_len);
    }

    fn rewind_block_boundary_conv_inner(&mut self, seq_id: SeqId, target_len: u32) {
        let remove = match self.block_boundary_conv.get_mut(&seq_id) {
            None => false,
            Some(hist) if hist.current.0 <= target_len => false,
            Some(hist) => match hist.previous.take() {
                Some(prev) if prev.0 <= target_len => {
                    hist.current = prev;
                    false
                }
                _ => true,
            },
        };
        if remove {
            self.block_boundary_conv.remove(&seq_id);
        }
        if self
            .block_boundary_draft_window
            .get(&seq_id)
            .is_some_and(|(depth, _)| *depth > target_len)
        {
            self.block_boundary_draft_window.remove(&seq_id);
        }
        if self
            .draft_windows
            .get(&seq_id)
            .is_some_and(|w| w.end() > target_len)
        {
            self.draft_windows.remove(&seq_id);
        }
    }

    /// Total bytes held by live per-sequence 4-bit [`DraftContextWindow`] rings and
    /// block-boundary [`BoundaryDraftWindow`] snapshots that are not already accounted for
    /// inside `state_store` (deduplicating shared `PackedDraftWindow` `Arc<[u8]>` allocations
    /// by pointer).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn draft_windows_bytes(&self) -> u64 {
        self.draft_windows_bytes_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn draft_windows_bytes(&self) -> u64 {
        self.draft_windows_bytes_inner()
    }

    fn draft_windows_bytes_inner(&self) -> u64 {
        let live = self
            .draft_windows
            .values()
            .fold(0u64, |sum, w| sum.saturating_add(w.nbytes()));
        let mut seen_ptrs: HashSet<*const u8> = self
            .state_store
            .store
            .entries()
            .filter_map(crate::disk_tier::store::Entry::ram)
            .filter_map(|anchor| anchor.draft_window.as_ref())
            .map(PackedDraftWindow::ptr_id)
            .collect();
        let boundary =
            self.block_boundary_draft_window
                .values()
                .fold(0u64, |sum, (_, w)| match w {
                    BoundaryDraftWindow::Device(win) => sum.saturating_add(win.nbytes()),
                    BoundaryDraftWindow::Packed(packed) => {
                        if seen_ptrs.insert(packed.ptr_id()) {
                            sum.saturating_add(packed.bytes.len() as u64)
                        } else {
                            sum
                        }
                    }
                });
        live.saturating_add(boundary)
    }

    /// Whether `seq_id` is allowed to publish shared prefix-cache / draft-window snapshots.
    /// Defaults to `true` when no explicit opt-out has been recorded.
    pub(crate) fn seq_reuse_cache(&self, seq_id: SeqId) -> bool {
        self.seq_reuse_cache.get(&seq_id).copied().unwrap_or(true)
    }

    /// Invalidate `seq_id`'s optional DFlash2 draft context windows so a best-effort AR capture
    /// failure can never leave stale or gapped window state behind for a later DFlash2 restore.
    pub(crate) fn invalidate_draft_window(&mut self, seq_id: SeqId) {
        self.draft_windows.remove(&seq_id);
        self.block_boundary_draft_window.remove(&seq_id);
    }

    /// Append `fused_kept` (`[keep, width]` or `[1, keep, width]`) starting at logical position
    /// `first_pos` into `seq_id`'s live 4-bit [`DraftContextWindow`] ring, detaching a device-side
    /// [`DraftContextWindow`] snapshot into `block_boundary_draft_window` (with zero CPU/GPU wait
    /// or host copy) whenever the write reaches or crosses a `block_size` boundary with a complete
    /// trailing window.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn record_fused_draft_window(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused_kept: &MxArray,
        width: u32,
        slots: u32,
    ) -> Result<()> {
        self.record_fused_draft_window_inner(seq_id, first_pos, fused_kept, width, slots)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_fused_draft_window(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused_kept: &MxArray,
        width: u32,
        slots: u32,
    ) -> Result<()> {
        self.record_fused_draft_window_inner(seq_id, first_pos, fused_kept, width, slots)
    }

    fn record_fused_draft_window_inner(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused_kept: &MxArray,
        width: u32,
        slots: u32,
    ) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        if FAIL_DRAFT_WINDOW_CAPTURE_SEQ.with(std::cell::Cell::get) == Some(seq_id) {
            return Err(Error::from_reason(format!(
                "injected draft-window capture failure for seq {seq_id}"
            )));
        }
        let ndim = fused_kept.ndim()?;
        let (fused, keep) = match ndim {
            2 => {
                let k = fused_kept.shape_at(0)? as usize;
                if k == 0 {
                    return Ok(());
                }
                (fused_kept.expand_dims(0)?, k)
            }
            3 => {
                let k = fused_kept.shape_at(1)? as usize;
                if k == 0 {
                    return Ok(());
                }
                (fused_kept.clone(), k)
            }
            _ => {
                return Err(Error::from_reason(format!(
                    "Inkling2 record_fused_draft_window expects 2D or 3D fused context, got {ndim}D"
                )));
            }
        };
        let keep_u32 = u32::try_from(keep).map_err(|_| {
            Error::from_reason("Inkling2 record_fused_draft_window keep overflows u32")
        })?;
        let pos_after = first_pos.checked_add(keep_u32).ok_or_else(|| {
            Error::from_reason("Inkling2 record_fused_draft_window position overflows u32")
        })?;

        let bs = self.coordinator.block_size().max(1);
        let boundary = (pos_after / bs) * bs;
        let window = match self.draft_windows.entry(seq_id) {
            Entry::Occupied(entry)
                if entry.get().width() == width && entry.get().slots() == slots =>
            {
                entry.into_mut()
            }
            Entry::Occupied(mut entry) => {
                let mut win = DraftContextWindow::new(width, slots)?;
                win.restart(first_pos);
                entry.insert(win);
                entry.into_mut()
            }
            Entry::Vacant(entry) => {
                let mut win = DraftContextWindow::new(width, slots)?;
                win.restart(first_pos);
                entry.insert(win)
            }
        };
        if window.end() != first_pos {
            window.restart(first_pos);
        }

        if boundary == 0 || boundary <= first_pos {
            window.store_rows(&fused, first_pos)?;
        } else if boundary == pos_after {
            window.store_rows(&fused, first_pos)?;
            if window.end() == boundary && window.begin() == boundary.saturating_sub(slots) {
                let snap = window.detach_snapshot()?;
                self.block_boundary_draft_window
                    .insert(seq_id, (boundary, BoundaryDraftWindow::Device(snap)));
            }
        } else {
            // `first_pos < boundary && boundary < pos_after`: store head up to `boundary`,
            // detach a device-side snapshot at `boundary` BEFORE tail overwrites ring slots,
            // then store tail into the newly detached live buffer.
            let offset = i64::from(boundary - first_pos);
            let head = fused.slice_axis(1, 0, offset)?;
            window.store_rows(&head, first_pos)?;
            if window.end() == boundary && window.begin() == boundary.saturating_sub(slots) {
                let snap = window.detach_snapshot()?;
                self.block_boundary_draft_window
                    .insert(seq_id, (boundary, BoundaryDraftWindow::Device(snap)));
            }
            let tail = fused.slice_axis(1, offset, keep as i64)?;
            window.store_rows(&tail, boundary)?;
        }
        Ok(())
    }

    /// Record `seq_id`'s current ShortConv state if `pos_after` is an exact block boundary.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn record_block_boundary_conv(&mut self, seq_id: SeqId, pos_after: u32) {
        self.record_block_boundary_conv_inner(seq_id, pos_after);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_block_boundary_conv(&mut self, seq_id: SeqId, pos_after: u32) {
        self.record_block_boundary_conv_inner(seq_id, pos_after);
    }

    fn record_block_boundary_conv_inner(&mut self, seq_id: SeqId, pos_after: u32) {
        let bs = self.coordinator.block_size().max(1);
        if pos_after > 0
            && pos_after.is_multiple_of(bs)
            && let Some(conv) = self.conv_states.get(&seq_id).cloned()
        {
            self.push_block_boundary_conv(seq_id, pos_after, conv);
        }
    }

    /// Record the deepest `block_size` boundary crossed during a multi-token commit `[pos_after - keep .. pos_after]`
    /// using the cycle's [`Inkling2ShortConvTape`] so speculative multi-token commits that jump over a
    /// `block_size` multiple still snapshot an exact boundary state before SWA blocks prune past it.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn record_block_boundary_conv_from_tape(
        &mut self,
        seq_id: SeqId,
        pos_after: u32,
        keep: usize,
        tape: &Inkling2ShortConvTape,
    ) -> Result<()> {
        self.record_block_boundary_conv_from_tape_inner(seq_id, pos_after, keep, tape)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_block_boundary_conv_from_tape(
        &mut self,
        seq_id: SeqId,
        pos_after: u32,
        keep: usize,
        tape: &Inkling2ShortConvTape,
    ) -> Result<()> {
        self.record_block_boundary_conv_from_tape_inner(seq_id, pos_after, keep, tape)
    }

    fn record_block_boundary_conv_from_tape_inner(
        &mut self,
        seq_id: SeqId,
        pos_after: u32,
        keep: usize,
        tape: &Inkling2ShortConvTape,
    ) -> Result<()> {
        let bs = self.coordinator.block_size().max(1);
        if pos_after == 0 || keep == 0 {
            return Ok(());
        }
        let prev = pos_after.saturating_sub(u32::try_from(keep).unwrap_or(u32::MAX));
        let boundary = (pos_after / bs) * bs;
        if boundary == 0 || boundary <= prev {
            return Ok(());
        }
        if boundary == pos_after {
            self.record_block_boundary_conv(seq_id, pos_after);
            return Ok(());
        }
        let offset = (boundary - prev) as usize;
        if let Some(mut snap) = self.conv_states.get(&seq_id).cloned() {
            tape.commit_prefix(offset, &mut snap)?;
            self.push_block_boundary_conv(seq_id, boundary, snap);
        }
        Ok(())
    }

    /// Tree-path variant of [`Self::record_block_boundary_conv_from_tape`]: snapshots the exact
    /// ShortConv state along `accepted_rows[..offset]` when a speculative tree commit crosses a
    /// `block_size` boundary.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn record_block_boundary_conv_from_tape_path(
        &mut self,
        seq_id: SeqId,
        pos_after: u32,
        accepted_rows: &[usize],
        tape: &Inkling2ShortConvTape,
    ) -> Result<()> {
        self.record_block_boundary_conv_from_tape_path_inner(seq_id, pos_after, accepted_rows, tape)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_block_boundary_conv_from_tape_path(
        &mut self,
        seq_id: SeqId,
        pos_after: u32,
        accepted_rows: &[usize],
        tape: &Inkling2ShortConvTape,
    ) -> Result<()> {
        self.record_block_boundary_conv_from_tape_path_inner(seq_id, pos_after, accepted_rows, tape)
    }

    fn record_block_boundary_conv_from_tape_path_inner(
        &mut self,
        seq_id: SeqId,
        pos_after: u32,
        accepted_rows: &[usize],
        tape: &Inkling2ShortConvTape,
    ) -> Result<()> {
        let bs = self.coordinator.block_size().max(1);
        let keep = accepted_rows.len();
        if pos_after == 0 || keep == 0 {
            return Ok(());
        }
        let prev = pos_after.saturating_sub(u32::try_from(keep).unwrap_or(u32::MAX));
        let boundary = (pos_after / bs) * bs;
        if boundary == 0 || boundary <= prev {
            return Ok(());
        }
        if boundary == pos_after {
            self.record_block_boundary_conv(seq_id, pos_after);
            return Ok(());
        }
        let offset = (boundary - prev) as usize;
        if let Some(mut snap) = self.conv_states.get(&seq_id).cloned() {
            tape.commit_path(&accepted_rows[..offset], &mut snap)?;
            self.push_block_boundary_conv(seq_id, boundary, snap);
        }
        Ok(())
    }

    pub fn ensure_conv_state(
        &mut self,
        seq_id: SeqId,
        config: &Inkling2Config,
    ) -> Result<&mut Inkling2ShortConvState> {
        match self.conv_states.entry(seq_id) {
            Entry::Occupied(entry) => Ok(entry.into_mut()),
            Entry::Vacant(entry) => {
                let state = Inkling2ShortConvState::new(
                    config.num_layer_visits(),
                    config.sconv_kernel_size,
                    config.num_key_value_heads * config.head_dim,
                    config.hidden_size,
                    DType::BFloat16,
                )?;
                Ok(entry.insert(state))
            }
        }
    }

    pub fn reset_sequence(&mut self, seq_id: SeqId, config: &Inkling2Config) -> Result<()> {
        self.state_store.end_seq_use(seq_id);
        self.coordinator
            .reset_scheduled_request(seq_id)
            .map_err(Error::from_reason)?;
        let fresh = Inkling2ShortConvState::new(
            config.num_layer_visits(),
            config.sconv_kernel_size,
            config.num_key_value_heads * config.head_dim,
            config.hidden_size,
            DType::BFloat16,
        )?;
        self.conv_states.insert(seq_id, fresh);
        self.prev_conv_snapshots.remove(&seq_id);
        self.block_boundary_conv.remove(&seq_id);
        self.draft_windows.remove(&seq_id);
        self.block_boundary_draft_window.remove(&seq_id);
        self.restored_draft_windows.remove(&seq_id);
        self.seq_reuse_cache.remove(&seq_id);
        self.seq_cache_salt.remove(&seq_id);
        self.seq_image_lineage.remove(&seq_id);
        self.seq_extra_capture_boundaries.remove(&seq_id);
        self.dspark_ar_fallback_seqs.remove(&seq_id);
        Ok(())
    }

    pub fn release_sequence(&mut self, seq_id: SeqId) {
        self.state_store.end_seq_use(seq_id);
        let _ = self.coordinator.release_request_all(seq_id);
        self.conv_states.remove(&seq_id);
        self.prev_conv_snapshots.remove(&seq_id);
        self.block_boundary_conv.remove(&seq_id);
        self.draft_windows.remove(&seq_id);
        self.block_boundary_draft_window.remove(&seq_id);
        self.restored_draft_windows.remove(&seq_id);
        self.seq_reuse_cache.remove(&seq_id);
        self.seq_cache_salt.remove(&seq_id);
        self.seq_image_lineage.remove(&seq_id);
        self.seq_extra_capture_boundaries.remove(&seq_id);
        self.dspark_ar_fallback_seqs.remove(&seq_id);
    }

    pub fn snapshot_conv_state(&self, seq_id: SeqId) -> Option<Inkling2ShortConvState> {
        self.conv_states.get(&seq_id).cloned()
    }

    pub fn restore_conv_state(&mut self, seq_id: SeqId, state: Inkling2ShortConvState) {
        self.conv_states.insert(seq_id, state);
    }
}

/// Speculative verification tree metadata passed to [`Inkling2Inner::paged_verify_ragged_taped_tree`]
/// and [`Inkling2Inner::paged_verify_ragged_taped_device_tree`].
#[derive(Clone, Copy)]
pub struct Inkling2VerifyTreeInput<'a> {
    /// Packed `[T, 2]` `UInt32` tree row table (`word0 = ancestors`, `word1 = (depth << 16) | parent`),
    /// produced by [`super::kernels::encode_inkling2_tree_rows`].
    pub tree_rows: &'a MxArray,
    /// Per-row tree depth relative to the lane's anchor (`depths.len() == T`), used to compute
    /// Global `tau(anchor + depth)` log-scaling.
    pub depths: &'a [u16],
}

/// Precomputed per-group attention metadata shared across all visits in the same group during
/// one forward call (Group 0: 8 Global visits, Group 1: 40 SWA visits).
pub struct GroupAttentionMeta {
    block_table_1d: Option<MxArray>,
    /// Per-sequence 1D block tables (built ONLY for multi-lane groups that actually run per-lane
    /// `inkling2_paged_prefill_attention` inside stacked `[N * K]` verify waves).
    per_seq_block_tables_1d: Vec<MxArray>,
    /// Hoisted per-lane `(block_table_2d [1, nb], seq_len [1], cu_seqlens_q [2])` for non-MPP
    /// peer lanes inside mixed multi-lane MPP verify waves (eliminates 16×/wave metadata uploads).
    per_seq_fallback_meta: Vec<Option<(MxArray, MxArray, MxArray)>>,
    block_table_2d: MxArray,
    seq_lens: MxArray,
    cu_seqlens_q: MxArray,
    /// Precomputed distinct live block count across all active rows in this group (hoisted out of
    /// `eval_gpu` to avoid 48×/step C++ bitset allocations & scans).
    live_blocks: i32,
    /// Precomputed distinct live block count per lane (for per-lane dispatches).
    per_seq_live_blocks: Vec<i32>,
    /// Prebuilt `int64` write slot mapping (`(slot_mapping, total_queries)`) computed ONCE
    /// per KV group before the 48-visit loop for fused `sconv_k4_kv_prep_paged` writes.
    write_slot_mapping: Option<(MxArray, u32)>,
    /// Physical pool block capacity against which every host `block_table` entry in this
    /// `GroupAttentionMeta` was validated before CUDA/MLX upload (0 if unvalidated).
    validated_num_blocks: u32,
}

/// How the paged attention primitive writes K/V and dispatches attention for a forward wave.
pub enum PagedWaveMode<'a> {
    /// Single sequence contiguous chunk (prefill or single-token decode).
    Single {
        seq_id: SeqId,
        first_pos: u32,
        floor: u32,
        rows: u32,
        use_mpp_prefill: bool,
        mpp_pass: Pass,
        pages_per_split: u32,
        int8_q_from: Option<u32>,
    },
    /// Multi-sequence uniform `[N, 1]` decode wave.
    BatchedDecode { planned_rows: &'a [(SeqId, u32)] },
    /// Packed multi-sequence (or single-sequence) varlen verify wave `[N * K]`.
    #[allow(dead_code)]
    RaggedVerify {
        ragged_rows: &'a [PagedRaggedRow],
        use_mpp_verify: bool,
        use_swa_mpp_verify: bool,
        pages_per_split: u32,
        int8_q_from: Option<u32>,
        tree_rows: Option<&'a MxArray>,
    },
}

impl<'a> PagedWaveMode<'a> {
    #[inline]
    fn tree_rows(&self) -> Option<&'a MxArray> {
        match *self {
            Self::RaggedVerify { tree_rows, .. } => tree_rows,
            _ => None,
        }
    }
}

#[cfg(not(target_os = "macos"))]
unsafe extern "C" {
    fn mlx_inkling2_cuda_sm_count() -> i32;
}

#[inline]
pub fn device_gpu_cores() -> u32 {
    #[cfg(target_os = "macos")]
    {
        static CORES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CORES.get_or_init(|| unsafe { mlx_sys::mlx_gpu_core_count() }.max(0) as u32)
    }
    #[cfg(not(target_os = "macos"))]
    {
        static CORES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *CORES.get_or_init(|| {
            if crate::accelerator::host_has_cuda() {
                unsafe { mlx_inkling2_cuda_sm_count() }.max(0) as u32
            } else {
                0
            }
        })
    }
}

#[inline]
pub fn device_pages_per_split() -> u32 {
    #[cfg(target_os = "macos")]
    {
        static PPS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *PPS.get_or_init(|| {
            let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
            let cores = device_gpu_cores();
            prefill_plan::pages_per_split(gpu_gen, cores)
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        32
    }
}

#[inline]
pub fn device_int8_query_from() -> Option<u32> {
    #[cfg(target_os = "macos")]
    {
        static FROM: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        *FROM.get_or_init(|| {
            let gpu_gen = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
            prefill_plan::int8_query_from(gpu_gen)
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        // On CUDA SM80+, both prefill and verify (`rows >= 4` solo and multi-lane varlen)
        // execute on BF16 Tensor Cores (`ink2_paged_prefill_tc_cuda`) over INT8 KTM pages,
        // which saturates DRAM bandwidth with higher precision than scalar `dp4a` INT8 queries
        // (while keeping `dp4a` available for explicit `int8_queries = true` callers).
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SwaMppVerifyMode {
    Off,
    Auto,
    ForceLowCtx,
}

/// Gate for routing SWA `M >= 4` verify lanes onto GQA-3 MPP verify.
/// Defaults to `Auto` (`first_logical_position >= 512` for solo `N == 1` waves: keeps short
/// `< 512` prompts and multi-lane `N >= 2` waves on batched varlen `inkling2_paged_attention`
/// while giving solo `>= 512` / `1511` / `2048` contexts the measured `-1.44 to -2.68 ms` MPP
/// speedup). `MLX_INKLING2_SWA_MPP_VERIFY=0` forces off; `=1` forces per-lane on for
/// `first_logical_position >= 64`.
#[inline]
fn swa_mpp_verify_mode() -> SwaMppVerifyMode {
    static MODE: std::sync::OnceLock<SwaMppVerifyMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("MLX_INKLING2_SWA_MPP_VERIFY").as_deref() {
            Ok("0" | "off" | "false") => SwaMppVerifyMode::Off,
            Ok("1" | "on" | "true") => SwaMppVerifyMode::ForceLowCtx,
            _ => SwaMppVerifyMode::Auto,
        },
    )
}

/// Per-lane eligibility for MPP `Pass::Verify` on Global attention layers.
///
/// Kept independent of peer lanes in the same ragged wave so pairing a long-context lane
/// (`first_logical_position >= 2048`, including `>= 7168` INT8-query MPP verify) with a
/// short-context peer (`< 2048`) never changes either lane's attention kernel or arithmetic.
#[inline]
pub fn lane_uses_mpp_verify(row: &PagedRaggedRow, mpp_supported: bool) -> bool {
    mpp_supported
        && row.query_len > 1
        && row.query_len <= prefill_plan::INKLING2_VERIFY_ROWS
        && row.first_logical_position >= 2048
}

#[inline]
fn lane_uses_swa_mpp_verify_with_mode(
    row: &PagedRaggedRow,
    mpp_supported: bool,
    mode: SwaMppVerifyMode,
) -> bool {
    if !mpp_supported || row.query_len < 4 || row.query_len > prefill_plan::INKLING2_VERIFY_ROWS {
        return false;
    }
    match mode {
        SwaMppVerifyMode::Off => false,
        SwaMppVerifyMode::Auto => row.first_logical_position >= 512,
        SwaMppVerifyMode::ForceLowCtx => row.first_logical_position >= 64,
    }
}

/// Per-lane eligibility for MPP `Pass::Verify` on SWA attention layers.
#[inline]
pub fn lane_uses_swa_mpp_verify(row: &PagedRaggedRow, mpp_supported: bool) -> bool {
    lane_uses_swa_mpp_verify_with_mode(row, mpp_supported, swa_mpp_verify_mode())
}

/// Wave-level eligibility for per-lane SWA MPP verify.
///
/// Under `Auto`, gated on solo `ragged_rows.len() == 1` so `N = 2..4` waves route all 40 SWA
/// visits through ONE batched varlen `inkling2_paged_attention_ex_tree` launch (0 slices,
/// 0 concats, 0 SWA workspaces) while keeping solo `N = 1` SWA MPP speedup and `ForceLowCtx`
/// explicit overrides intact.
#[inline]
pub fn wave_uses_swa_mpp_verify(
    ragged_rows: &[PagedRaggedRow],
    mpp_supported: bool,
    mode: SwaMppVerifyMode,
) -> bool {
    let allowed = match mode {
        SwaMppVerifyMode::Off => false,
        SwaMppVerifyMode::Auto => ragged_rows.len() == 1,
        SwaMppVerifyMode::ForceLowCtx => true,
    };
    allowed
        && ragged_rows
            .iter()
            .any(|r| lane_uses_swa_mpp_verify_with_mode(r, mpp_supported, mode))
}

/// Splash-tuned split count for Inkling2 MPP verify (`1..=16` rows) across Global & SWA layers.
#[inline]
fn inkling2_verify_split_count(
    rows: u32,
    first_pos: u32,
    sliding_window: u32,
    block_size: u32,
    cores: u32,
) -> u32 {
    let page_tokens = block_size.max(1);
    let total_visible = first_pos.saturating_add(rows);
    let active_tokens = if sliding_window > 0 {
        total_visible.min(sliding_window.saturating_add(rows))
    } else {
        total_visible
    };
    let active_pages = active_tokens.div_ceil(page_tokens);
    prefill_plan::inkling2_verify_splits(active_pages, rows, cores)
}

/// Decide whether an Inkling2 MPP prefill/verify launch should quantize queries to INT8 (`q8q`)
/// on the fly, matching Splash's per-split page threshold (`active_pages / splits >= 8` on
/// Apple10/M5+, disabled on Apple9 and below or when `activations == Bf16`).
///
/// Enables INT8×INT8 NAX matmul (`q8q`) on SWA prefill (40/48 visits!) and chunk-0 prefill
/// (`first_pos == 0`, `rows = 2048`), while keeping short-split verify launches on BF16 queries.
#[inline]
fn inkling2_use_int8_queries(
    kv_dtype: Inkling2KvDtype,
    int8_q_from: Option<u32>,
    rows: u32,
    first_pos: u32,
    sliding_window: u32,
    block_size: u32,
    splits: u32,
) -> bool {
    if kv_dtype != Inkling2KvDtype::Int8 {
        return false;
    }
    let Some(from_tokens) = int8_q_from else {
        return false;
    };
    let page_tokens = block_size.max(1);
    let min_pages_per_split = from_tokens.div_ceil(page_tokens);
    let total_visible = first_pos.saturating_add(rows);
    let active_tokens = if sliding_window > 0 {
        total_visible.min(sliding_window.saturating_add(rows))
    } else {
        total_visible
    };
    let active_pages = active_tokens.div_ceil(page_tokens);
    active_pages.div_ceil(splits.max(1)) >= min_pages_per_split
}

/// Resolve the active INT8-query prefill threshold for `(kv_format, activations)`.
/// Returns `None` when queries stay BF16 (either BF16 KV cache, `activations == Bf16`,
/// or GPU without INT8-query MPP support).
pub fn resolved_int8_query_from(
    kv_format: crate::transformer::KvFormat,
    activations: crate::transformer::Activations,
) -> Option<u32> {
    if kv_format != crate::transformer::KvFormat::Int8
        || activations == crate::transformer::Activations::Bf16
    {
        None
    } else {
        device_int8_query_from()
    }
}

/// Maximum per-lane persistent MPP workspace size kept across verify waves on Metal (`16 MiB` = 4M floats).
/// Larger prefill workspaces are released after the prefill chunk finishes instead of pinned on Metal.
const MAX_PERSISTENT_MPP_WORKSPACE_FLOATS: usize = 4 * 1024 * 1024;

/// Maximum per-lane persistent MPP workspace size kept across chunks/waves on CUDA (`128 MiB` = 32M floats),
/// eliminating per-chunk `MxArray::zeros` realloc + zero-fill churn for `splits > 1` prefill chunks up to 4096 rows.
const MAX_PERSISTENT_MPP_WORKSPACE_FLOATS_CUDA: usize = 32 * 1024 * 1024;

#[inline]
fn max_persistent_mpp_workspace_floats() -> usize {
    if crate::accelerator::cuda_ops_available() {
        MAX_PERSISTENT_MPP_WORKSPACE_FLOATS_CUDA
    } else {
        MAX_PERSISTENT_MPP_WORKSPACE_FLOATS
    }
}

/// Persist a completed MPP workspace into `rt.persistent_mpp_workspaces[lane_idx]` when within cap.
fn return_mpp_workspace_to_runtime(
    rt: &mut Inkling2PagedRuntime,
    lane_idx: usize,
    ws_opt: Option<MxArray>,
) {
    let max_floats = max_persistent_mpp_workspace_floats();
    if let Some(ws) = ws_opt
        && ws.size().ok().is_some_and(|n| (n as usize) <= max_floats)
    {
        if rt.persistent_mpp_workspaces.len() <= lane_idx {
            rt.persistent_mpp_workspaces
                .resize_with(lane_idx + 1, || None);
        }
        rt.persistent_mpp_workspaces[lane_idx] = Some(ws);
    }
}

/// Reuse a completed persistent MPP workspace (`is_available()` guarantees the previous wave's
/// GPU command buffer finished and its MLX graph node is detached) or allocate a fresh buffer.
fn take_or_alloc_mpp_workspace(cached: Option<MxArray>, needed_floats: u64) -> Result<MxArray> {
    if let Some(ws) = cached
        && ws.is_available()
        && ws.dtype()? == DType::Float32
        && ws.ndim()? == 1
        && ws.size()? >= needed_floats
    {
        return Ok(ws);
    }
    MxArray::zeros(&[needed_floats as i64], Some(DType::Float32))
}

/// Build `[num_seqs, max_blocks]` (and optional 1D / per-lane metadata ONLY when the group's
/// attention dispatch actually consumes them) for one KV cache group across `seqs = [(seq_id, query_len)]`.
#[cfg(feature = "test-hooks")]
pub fn build_group_attention_meta(
    adapter: &PagedKVCacheAdapter,
    seqs: &[(SeqId, u32)],
) -> Result<GroupAttentionMeta> {
    build_group_attention_meta_for_mode(adapter, seqs, seqs.len() == 1, seqs.len() > 1, None)
}

fn build_group_attention_meta_for_mode(
    adapter: &PagedKVCacheAdapter,
    seqs: &[(SeqId, u32)],
    need_block_table_1d: bool,
    need_per_seq_1d: bool,
    fallback_lane_specs: Option<&[Option<(u32, u32)>]>,
) -> Result<GroupAttentionMeta> {
    let num_seqs = seqs.len();
    if num_seqs == 0 {
        return Err(Error::from_reason(
            "build_group_attention_meta: empty sequence list",
        ));
    }
    let block_size = adapter.block_size().max(1);
    let sliding_window = adapter.sliding_window();
    let pool_num_blocks = adapter.block_capacity();
    let mut seq_lens_vec = Vec::with_capacity(num_seqs);
    let mut cu_q_vec = Vec::with_capacity(num_seqs + 1);
    cu_q_vec.push(0i32);
    let mut max_blocks = 0usize;
    let mut tables = Vec::with_capacity(num_seqs);
    let mut running_q = 0i32;

    for &(seq_id, q_len) in seqs {
        let table = adapter.block_table_for(seq_id).ok_or_else(|| {
            Error::from_reason(format!(
                "Inkling2 paged attention: missing block table for seq {seq_id}"
            ))
        })?;
        let ctx_len = i32::try_from(table.num_tokens()).map_err(|_| {
            Error::from_reason(format!(
                "Inkling2 paged attention: seq {seq_id} length exceeds i32"
            ))
        })?;
        seq_lens_vec.push(ctx_len);
        running_q = running_q
            .checked_add(q_len as i32)
            .ok_or_else(|| Error::from_reason("cu_seqlens_q overflow"))?;
        cu_q_vec.push(running_q);
        max_blocks = max_blocks.max(table.num_blocks());
        tables.push(table);
    }
    let max_blocks = max_blocks.max(1);
    let mut bt_flat = vec![0i32; num_seqs * max_blocks];
    let mut per_seq_block_tables_1d = if need_per_seq_1d {
        Vec::with_capacity(num_seqs)
    } else {
        Vec::new()
    };
    let mut per_seq_fallback_meta = if fallback_lane_specs.is_some() {
        Vec::with_capacity(num_seqs)
    } else {
        Vec::new()
    };
    let mut per_seq_live_blocks = Vec::with_capacity(num_seqs);
    let mut all_seen: Option<HashSet<u32>> = if num_seqs > 1 {
        Some(HashSet::new())
    } else {
        None
    };
    let mut single_live_blocks = 0i32;
    for (s_idx, table) in tables.iter().enumerate() {
        let q_len = seqs[s_idx].1;
        let row_off = s_idx * max_blocks;
        let nb = table.num_blocks().max(1);
        let mut seq_bt = if need_per_seq_1d {
            vec![0i32; nb]
        } else {
            Vec::new()
        };
        let blocks = table.blocks();
        let used_blocks = (table.num_tokens().div_ceil(block_size) as usize).min(blocks.len());
        let first_active_block = if sliding_window > 0 {
            let first_pos = table.num_tokens().saturating_sub(q_len);
            let min_kv_pos = first_pos.saturating_add(1).saturating_sub(sliding_window);
            ((min_kv_pos / block_size) as usize).min(used_blocks)
        } else {
            0
        };
        for (rel_idx, block) in blocks[first_active_block..used_blocks].iter().enumerate() {
            let b_idx = first_active_block + rel_idx;
            let bid = block.block_id as i32;
            bt_flat[row_off + b_idx] = bid;
            if need_per_seq_1d {
                seq_bt[b_idx] = bid;
            }
            if let Some(ref mut seen) = all_seen {
                seen.insert(block.block_id);
            }
        }
        // Within one sequence's table, all logical blocks in `[first_active_block..used_blocks]`
        // are distinct (pruned `null_block`s precede `first_active_block`), avoiding per-seq HashSets.
        let seq_live = (used_blocks - first_active_block) as i32;
        per_seq_live_blocks.push(seq_live);
        if num_seqs == 1 {
            single_live_blocks = seq_live;
        }
        if need_per_seq_1d {
            validate_host_block_table(&seq_bt, pool_num_blocks, "inkling2_bt_1d")?;
            let bt_1d = from_i32_cuda_pooled_guard(&seq_bt, &[nb as i64], true, "inkling2_bt_1d")?;
            if let Some(specs) = fallback_lane_specs {
                if let Some((first_pos, q_len)) = specs.get(s_idx).copied().flatten() {
                    // Build directly as a host-available leaf array (`Status::available`) rather
                    // than a lazy `reshape` view (`Status::evaluated`) so CUDA `read_metadata_host`
                    // takes the zero-sync host `memcpy` path.
                    let bt_lane = from_i32_cuda_pooled_guard(
                        &seq_bt,
                        &[1, nb as i64],
                        true,
                        "inkling2_bt_lane",
                    )?;
                    let sl_lane = MxArray::from_int32(&[(first_pos + q_len) as i32], &[1])?;
                    let cu_lane = MxArray::from_int32(&[0, q_len as i32], &[2])?;
                    per_seq_fallback_meta.push(Some((bt_lane, sl_lane, cu_lane)));
                } else {
                    per_seq_fallback_meta.push(None);
                }
            }
            per_seq_block_tables_1d.push(bt_1d);
        }
    }
    let live_blocks = match all_seen {
        Some(seen) => seen.len() as i32,
        None => single_live_blocks,
    };
    validate_host_block_table(&bt_flat, pool_num_blocks, "inkling2_bt_2d")?;
    let block_table_2d = from_i32_cuda_pooled_guard(
        &bt_flat,
        &[num_seqs as i64, max_blocks as i64],
        true,
        "inkling2_bt_2d",
    )?;
    let block_table_1d = if need_block_table_1d && num_seqs == 1 {
        // Construct directly as a host-available 1D leaf array (`Status::available`) rather than
        // `block_table_2d.reshape(...)` (whose `Reshape` primitive leaves `Status::evaluated` and
        // would force `cudaStreamSynchronize` 48x/chunk in `read_metadata_host`).
        Some(from_i32_cuda_pooled_guard(
            &bt_flat,
            &[max_blocks as i64],
            true,
            "inkling2_bt_1d_single",
        )?)
    } else {
        None
    };
    let seq_lens = MxArray::from_int32(&seq_lens_vec, &[num_seqs as i64])?;
    let cu_seqlens_q = MxArray::from_int32(&cu_q_vec, &[(num_seqs + 1) as i64])?;
    Ok(GroupAttentionMeta {
        block_table_1d,
        per_seq_block_tables_1d,
        per_seq_fallback_meta,
        block_table_2d,
        seq_lens,
        cu_seqlens_q,
        live_blocks,
        per_seq_live_blocks,
        write_slot_mapping: None,
        validated_num_blocks: pool_num_blocks,
    })
}

/// Validate every entry of a host `i32` block-table slice against `num_blocks`
/// (`0 <= bid < num_blocks`) before uploading to CUDA so the trusted scheduler
/// hot path enforces identical bounds to native `verify_block_table_bounds_*`
/// with zero GPU D2H syncs.
#[inline]
fn validate_host_block_table(data: &[i32], num_blocks: u32, ctx: &'static str) -> Result<()> {
    let limit = num_blocks as usize;
    for &bid in data {
        if bid < 0 || (bid as usize) >= limit {
            return Err(Error::from_reason(format!(
                "{ctx}: block_table entry {bid} out of range [0, {num_blocks})"
            )));
        }
    }
    Ok(())
}

#[inline]
fn ink2_verify_bt_d2h_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("MLX_INKLING2_VERIFY_BT")
            .ok()
            .is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// Upload an `i32` host slice into an [`MxArray`], routing payloads `>= 16 KiB`
/// on CUDA through the persistent pinned staging ring so MLX's 16 KiB
/// `move_to_device_memory` `encoder.synchronize()` cliff never stalls the compute
/// stream on long-context block tables or 4096-row chunks.
///
/// When `block_table_validated` is `true` (and debug `MLX_INKLING2_VERIFY_BT` is off),
/// passes `sync_after_copy = false` so the default CUDA compute stream orders the H2D
/// copy purely on-GPU via `cudaStreamWaitEvent` with zero CPU `cudaEventSynchronize`!
#[inline]
fn from_i32_cuda_pooled_guard(
    data: &[i32],
    shape: &[i64],
    block_table_validated: bool,
    ctx: &'static str,
) -> Result<MxArray> {
    let nbytes = std::mem::size_of_val(data);
    if crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu
        && nbytes >= 16_384
    {
        let sync_after_copy = !block_table_validated || ink2_verify_bt_d2h_enabled();
        let handle = unsafe {
            mlx_sys::mlx_array_from_host_bytes_cuda_pooled(
                data.as_ptr().cast(),
                nbytes,
                shape.as_ptr(),
                shape.len(),
                DType::Int32 as i32,
                sync_after_copy,
            )
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, ctx);
        }
    }
    MxArray::from_int32(data, shape)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubmitSchedule {
    None,
    Mid16_32,
    Early2_16_32,
    Exp2_6_14_30,
    Legacy,
}

#[inline]
fn resolve_paged_submit_schedule(env_val: Option<&str>, is_cuda: bool) -> SubmitSchedule {
    match env_val {
        Some("none" | "0") => SubmitSchedule::None,
        Some("16_32") => SubmitSchedule::Mid16_32,
        Some("2_16_32") => SubmitSchedule::Early2_16_32,
        Some("exp" | "2_6_14_30") => SubmitSchedule::Exp2_6_14_30,
        Some("legacy") => SubmitSchedule::Legacy,
        // On CUDA, keep the entire 48-visit verify/decode wave in one single MLX submission
        // (`SubmitSchedule::None`) to eliminate 3 mid-dispatch `async_eval` graph splits &
        // `MAX_ACTIVE_TASKS` CPU stalls inside `mtp_verify_dispatch`, while preserving Metal's
        // `Early2_16_32` default and explicit `MLX_INKLING2_SUBMIT_MODE` overrides.
        _ => {
            if is_cuda {
                SubmitSchedule::None
            } else {
                SubmitSchedule::Early2_16_32
            }
        }
    }
}

#[inline]
fn paged_submit_schedule() -> SubmitSchedule {
    static MODE: std::sync::OnceLock<SubmitSchedule> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let is_cuda =
            crate::accelerator::cuda_ops_available() && !crate::accelerator::host_has_metal();
        let env_val = std::env::var("MLX_INKLING2_SUBMIT_MODE").ok();
        resolve_paged_submit_schedule(env_val.as_deref(), is_cuda)
    })
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    pub static INJECT_FAIL_WAVE_EARLY_FLUSH_VISIT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    pub static INJECT_FAIL_WAVE_FINAL_LOGITS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Queue periodic decode/verify visits onto Metal or CUDA's single default stream while the
/// CPU builds later visits, hiding CPU graph-build latency behind GPU execution without
/// excessive command-buffer splits or cross-stream `cu::AtomicEvent::wait`.
/// Defaults to `Early2_16_32` (`visit_idx == 1, 15, 31`: 3 mid-forward flushes max).
///
/// CUDA single-stream safety: every Inkling2 paged decode/verify primitive runs on
/// `default_stream(Device::gpu)` with all KV writes wired as direct dependencies of attention
/// outputs (never calling Metal-only `async_eval_pending_pool_writes`), so single-stream
/// `async_eval_arrays_with_context` executes strictly in FIFO order without blocking the CPU.
#[inline]
fn maybe_submit_paged_visit(visit_idx: usize, num_visits: usize, partial: &MxArray) -> Result<()> {
    if visit_idx + 1 >= num_visits {
        return Ok(());
    }
    #[cfg(any(test, feature = "test-hooks"))]
    {
        let inject_err = INJECT_FAIL_WAVE_EARLY_FLUSH_VISIT.with(|cell| {
            if cell.get() == Some(visit_idx) {
                cell.set(None);
                true
            } else {
                false
            }
        });
        if inject_err {
            return Err(Error::from_reason(format!(
                "injected inkling2_wave_early_flush failure at visit {visit_idx}"
            )));
        }
    }
    let should_submit = match paged_submit_schedule() {
        SubmitSchedule::None => false,
        SubmitSchedule::Mid16_32 => visit_idx == 15 || visit_idx == 31,
        SubmitSchedule::Early2_16_32 => visit_idx == 1 || visit_idx == 15 || visit_idx == 31,
        SubmitSchedule::Exp2_6_14_30 => {
            visit_idx == 1 || visit_idx == 5 || visit_idx == 13 || visit_idx == 29
        }
        SubmitSchedule::Legacy => visit_idx < 4 || visit_idx % 8 == 3,
    };
    if should_submit
        && (crate::accelerator::supports_async_overlap()
            || crate::accelerator::cuda_ops_available())
    {
        MxArray::async_eval_arrays_with_context(&[partial], "inkling2_wave_early_flush")?;
    }
    Ok(())
}

/// Effective paged-prefill `async_eval` visit cadence for Inkling-2-Mini.
///
/// Honors an explicit `MLX_PAGED_PREFILL_EVAL_INTERVAL` override on every backend.
/// When unset:
/// - CUDA defaults to `12` visits (4 barriers per 48-visit chunk instead of 6, cutting host
///   graph-split overhead while keeping peak activation + optional mid-chunk ShortConv capture
///   memory safely bounded).
/// - Metal / CPU keep [`crate::array::paged_prefill_eval_interval()`] (default `8`).
#[inline]
fn inkling2_prefill_eval_interval() -> i32 {
    if crate::accelerator::cuda_ops_available() {
        static CACHED: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| match std::env::var("MLX_PAGED_PREFILL_EVAL_INTERVAL") {
            Ok(s) => match s.trim().parse::<i32>() {
                Ok(n) if n > 0 => n,
                _ => 12,
            },
            Err(_) => 12,
        })
    } else {
        crate::array::paged_prefill_eval_interval()
    }
}

/// Extract a standalone `[history_len, C]` ShortConv snapshot at `cap_off` (`1 <= cap_off < T`)
/// from a single-visit tape without retaining a view into the full `[T, C]` pre-conv tensor.
fn detach_mid_conv_stream(
    tape: Option<StreamShortConvTape>,
    cap_off: usize,
    stream_name: &'static str,
) -> Result<MxArray> {
    let tape = tape.ok_or_else(|| {
        Error::from_reason(format!(
            "Inkling2 mid-chunk ShortConv capture missing `{stream_name}` tape at offset {cap_off}"
        ))
    })?;
    let hist_len = tape.hist_before.shape_at(0)? as usize;
    let sliced = tape.commit_prefix(cap_off)?;
    if cap_off >= hist_len {
        sliced.deep_copy()
    } else {
        // `commit_prefix` already allocated a fresh `[hist_len, C]` buffer via `concatenate`.
        Ok(sliced)
    }
}

/// Multi-token paged prefill per-visit memory/pipeline barrier.
///
/// On Metal (`supports_async_overlap()`) and CUDA (`cuda_ops_available()`), submits a non-blocking
/// checked `async_eval` barrier every `inkling2_prefill_eval_interval()` visits (default 8 on
/// Metal, 12 on CUDA, skipping the final visit), eliminating blocking CPU stalls + `clear_cache()`
/// (`cudaMemPoolTrimTo`) wipes per prefill chunk while detaching upstream graph intermediates
/// (including any mid-chunk ShortConv capture slices in `pending_mid_eval`) every K visits.
///
/// CUDA single-stream safety: on CUDA `Stream::generation()` collapses to
/// `Stream::default(DeviceType::Gpu)` (`supports_secondary_gpu_streams() == false`), and every
/// Inkling2 paged prefill primitive executes on `default_stream(Device::gpu)` with no CPU
/// primitives. `eval_impl(..., async = true)` therefore records a single-stream GPU
/// `CopyableCudaEvent` (`signal_value == 1`, zero cross-stream `cu::AtomicEvent::wait` — matching
/// `dflash2_decode.rs::async_flush_cuda_*`), subsequent visits execute strictly in stream FIFO
/// order, chunk completion synchronously evaluates the final outputs/pool writes, and
/// `rollback_prefill_unit` calls `crate::array::synchronize()` before freeing KV slots on abort.
///
/// On CPU-only hosts, preserves the synchronous `eval` + `clear_cache` fallback.
#[inline]
fn maybe_submit_inkling2_prefill_visit(
    visit_idx: usize,
    num_visits: usize,
    partial: &MxArray,
    pending_mid_eval: &mut Vec<MxArray>,
) -> Result<()> {
    if visit_idx + 1 >= num_visits {
        return Ok(());
    }
    if crate::accelerator::supports_async_overlap() || crate::accelerator::cuda_ops_available() {
        let interval = inkling2_prefill_eval_interval();
        if interval > 0 && (visit_idx + 1).is_multiple_of(interval as usize) {
            if pending_mid_eval.is_empty() {
                MxArray::async_eval_arrays_with_context(
                    &[partial],
                    "inkling2_prefill_layer_barrier",
                )?;
            } else {
                let mut refs: Vec<&MxArray> = Vec::with_capacity(1 + pending_mid_eval.len());
                refs.push(partial);
                for arr in pending_mid_eval.iter() {
                    refs.push(arr);
                }
                MxArray::async_eval_arrays_with_context(&refs, "inkling2_prefill_layer_barrier")?;
                pending_mid_eval.clear();
            }
        }
        Ok(())
    } else {
        crate::array::maybe_eval_clear_for_paged_prefill_layer(visit_idx, partial)
    }
}

/// Token ID input source for [`Inkling2Inner::forward_paged_wave_inner`]:
/// host slice (prefill / AR / host verify) or device-resident `[T]` Int32 `MxArray`
/// (zero-sync DSpark `verify_device`).
#[derive(Clone, Copy)]
enum WaveTokenIds<'a> {
    Host(&'a [u32]),
    Device { ids: &'a MxArray, len: usize },
}

impl WaveTokenIds<'_> {
    #[inline]
    fn len(&self) -> usize {
        match *self {
            Self::Host(s) => s.len(),
            Self::Device { len, .. } => len,
        }
    }
}

/// Output format of [`Inkling2Inner::compute_final_norm_and_logits`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsOutput {
    /// Materialize `[T, unpadded_vocab]` FP32 softcapped logits.
    FullSoftcap,
    /// Fused vocab slice + softcap + 2-stage GPU argmax -> `[T]` Int32 (zero `[T, V]` DRAM write!).
    GreedyArgmax,
}

/// Completed internal sub-slice buffered until its enclosing scheduler prefill unit
/// `[unit_start..unit_end)` finishes cleanly, guaranteeing atomic rollback across sub-slices
/// without mutating draft contexts, boundary snapshots, or StateStore on mid-unit failure.
struct PendingPrefillSubSlice {
    first_pos: u32,
    end: usize,
    rows: usize,
    conv_after: Inkling2ShortConvState,
    captured_taps: Vec<MxArray>,
}

/// Resumable 48-visit prefill unit for 100ms layer-chunked prefill interleaving.
///
/// While a long prefill is paused between visits (`ScheduledPrefillPass::Paused`), active decode
/// lanes run batched `[N, 1]` decode steps on independent sequences without stalling past the
/// 500ms decode-gap cap. If preempted or blocked mid-unit (even on sub-slice `k >= 1`),
/// `abort_prefill_run` / `rollback_prefill_unit` restores `unit_initial_conv` and rolls back ALL
/// uncommitted KV rows in `[unit_start..committed)` cleanly.
/// Cross-pass message state stored across visits of an [`Inkling2PrefillRun`] pass (1 or 2).
enum PrefillCrossPass {
    Batched {
        msgs: MxArray,
        offsets: Vec<Option<usize>>,
    },
    RawBank(Vec<MxArray>),
}

/// Cross-pass message input passed to `forward_physical_layer_paged` on passes 1 & 2.
#[derive(Clone, Copy)]
enum CrossPassInput<'a> {
    Batched {
        msgs: &'a MxArray,
        stream_offset: usize,
    },
    RawBank(&'a [MxArray]),
}

/// How `forward_paged_wave_inner` commits atomically staged ShortConv states after the entire
/// wave, early flushes, final norm, logits, and subslice eval succeed.
///
/// Pre-wave states in `rt.conv_states` are NEVER mutated during the wave, so any mid-wave or
/// post-wave failure leaves every sequence's ShortConv histories 100% untouched.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WaveConvRollback {
    /// Atomically commit staged ShortConv states into `rt.conv_states` only after the entire wave
    /// and final logits succeed (zero upfront 192-clone snapshot, zero `k`/`v`/`attn_post` clones
    /// on the fast fused path).
    Atomic,
    /// Atomically commit staged ShortConv state on success AND move the replaced pre-wave state
    /// into `rt.prev_conv_snapshots` in O(1) (for `reconcile_paged_request_tokens`).
    CaptureSinglePrevSnapshot { seq_id: SeqId, first_pos: u32 },
}

pub struct Inkling2PrefillRun {
    unit_start: usize,
    unit_end: usize,
    start: usize,
    end: usize,
    first_pos: u32,
    rows: u32,
    compute_last_logits: bool,
    cache_salt: u64,
    reuse_cache: bool,
    next_visit: usize,
    blocks: Vec<MxArray>,
    partial: MxArray,
    prelude_blocks: Vec<MxArray>,
    prelude_partial: Option<MxArray>,
    prelude_block_count: usize,
    current_cross_pass: Option<PrefillCrossPass>,
    group_metas: Vec<GroupAttentionMeta>,
    kv_dtype: Inkling2KvDtype,
    block_size: u32,
    mpp_workspace: Option<MxArray>,
    global_tau: Option<MxArray>,
    use_mpp_prefill: bool,
    mpp_pass: Pass,
    pages_per_split: u32,
    int8_q_from: Option<u32>,
    unit_initial_conv: Option<Inkling2ShortConvState>,
    tap_visits: Vec<usize>,
    captured_taps: Vec<MxArray>,
    pending_subs: Vec<PendingPrefillSubSlice>,
}

impl Inkling2PrefillRun {
    /// Approximate rows completed so far across the scheduler unit `[unit_start..unit_end)`.
    pub fn rows_done(&self, total_visits: usize) -> u32 {
        let completed_sub = u32::try_from(self.start.saturating_sub(self.unit_start)).unwrap_or(0);
        if total_visits == 0 {
            return completed_sub;
        }
        let frac =
            (self.next_visit as u64).saturating_mul(u64::from(self.rows)) / (total_visits as u64);
        completed_sub.saturating_add(u32::try_from(frac).unwrap_or(self.rows))
    }

    /// End token offset of the currently executing sub-slice (`[start..end)`).
    pub fn in_flight_end(&self) -> u32 {
        u32::try_from(self.end).unwrap_or(u32::MAX)
    }

    /// Whether this active prefill run will publish staged boundaries to `StateStore`.
    pub fn is_reuse_cache(&self) -> bool {
        self.reuse_cache
    }

    /// Exact unpublished sub-slice end offsets belonging to this active run:
    /// every buffered sub-slice in `pending_subs` plus the currently executing
    /// sub-slice's `end`.
    pub fn unpublished_sub_ends(&self) -> impl Iterator<Item = u32> + '_ {
        self.pending_subs
            .iter()
            .filter_map(|sub| u32::try_from(sub.end).ok())
            .chain(u32::try_from(self.end).ok())
    }
}

/// Internal sub-slice ends within `[start..end)` so rolling checkpoints (every 4096 tokens),
/// installed extra capture boundaries, and the prompt's deepest block junction
/// `((prompt_len - 1) / bs) * bs` are always hit with exact ShortConv + SWA state even when
/// `MeasuredConfig` chooses arbitrary prefill cut sizes.
pub fn prefill_sub_boundaries_with_extra<'a, I>(
    start: usize,
    end: usize,
    prompt_len: usize,
    block_size: u32,
    extra: Option<I>,
) -> Vec<usize>
where
    I: IntoIterator<Item = &'a u32>,
{
    let bs = block_size.max(1);
    let mut subs = Vec::new();
    if let (Ok(prompt_u32), Ok(start_u32)) = (u32::try_from(prompt_len), u32::try_from(start)) {
        for cp in planned_rolling_checkpoints(prompt_u32, start_u32, bs) {
            let cp_us = cp as usize;
            if cp_us > start && cp_us < end {
                subs.push(cp_us);
            }
        }
        let junction = ((prompt_u32.saturating_sub(1) / bs) * bs) as usize;
        if junction > start && junction < end {
            subs.push(junction);
        }
    }
    if let Some(extra) = extra {
        for &b in extra {
            let b_us = b as usize;
            if b_us > start && b_us < end && b_us < prompt_len {
                subs.push(b_us);
            }
        }
    }
    subs.push(end);
    subs.sort_unstable();
    subs.dedup();
    subs
}

impl Inkling2Inner {
    /// Normalize and install per-sequence extra capture boundaries for `seq_id`.
    ///
    /// Floors each raw token offset to `block_size` (`(raw / bs) * bs`) and retains only
    /// strictly positive boundaries at or before the prompt's deepest complete block junction
    /// `((prompt_tokens - 1) / bs) * bs`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_seq_prefix_breakpoints_inner(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        self.set_seq_prefix_breakpoints_impl(seq_id, prompt_tokens, breakpoints);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_seq_prefix_breakpoints_inner(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        self.set_seq_prefix_breakpoints_impl(seq_id, prompt_tokens, breakpoints);
    }

    fn set_seq_prefix_breakpoints_impl(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        let bs = rt.coordinator.block_size().max(1);
        let junction = (prompt_tokens.saturating_sub(1) / bs) * bs;
        let mut normalized = BTreeSet::new();
        for &raw in breakpoints {
            let aligned = (raw / bs) * bs;
            if aligned > 0 && aligned <= junction {
                normalized.insert(aligned);
            }
        }
        if normalized.is_empty() {
            rt.seq_extra_capture_boundaries.remove(&seq_id);
        } else {
            rt.seq_extra_capture_boundaries.insert(
                seq_id,
                SeqCaptureBoundaries {
                    structural: normalized,
                    shared: BTreeSet::new(),
                },
            );
        }
    }

    /// Merge rolling checkpoints, installed `seq_extra_capture_boundaries`, and the prompt
    /// junction strictly inside `(cached_prefix, prompt_tokens)` in strictly ascending order
    /// without duplicates.
    pub(crate) fn extra_prefill_breaks_for_seq(
        &self,
        seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Vec<u32> {
        // Every break below is a state capture point; a turn that publishes
        // no state (a load warm-up's scratch turn) keeps its own slices.
        if self
            .paged
            .as_ref()
            .is_some_and(|rt| !rt.seq_reuse_cache(seq_id))
        {
            return Vec::new();
        }
        let block_size = self
            .paged
            .as_ref()
            .map_or(32, |rt| rt.coordinator.block_size())
            .max(1);
        let mut breaks = planned_rolling_checkpoints(prompt_tokens, cached_prefix, block_size);
        let extra = self
            .paged
            .as_ref()
            .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id));
        let has_extra = extra.is_some_and(|e| !e.is_empty());
        let chunk_limit_u32 = self
            .paged
            .as_ref()
            .map_or(default_inkling2_paged_prefill_max_chunk() as usize, |rt| {
                rt.prefill_chunk_size
            })
            .clamp(1, u32::MAX as usize) as u32;
        let can_fold_junction = crate::accelerator::cuda_ops_available()
            && self.config.sconv_kernel_size == 4
            && !has_extra
            && self.dflash2.is_none()
            && self.dspark.is_none()
            && !self.scheduled_dspark.seq_lanes.contains_key(&seq_id);
        let junction = (prompt_tokens.saturating_sub(1) / block_size) * block_size;
        if junction > cached_prefix && junction > 0 && junction < prompt_tokens {
            // On CUDA without extra breakpoints or draft taps, omit the trailing `junction`
            // scheduler break whenever `[prev_grid_start..prompt_tokens)` fits in a single
            // prefill chunk so `run_paged_prefill_pass` captures `junction` in-pass (avoiding
            // 48 cold MoE visits on the trailing micro-chunk).
            let omit_junction = if can_fold_junction && !breaks.contains(&junction) {
                let last_prior = breaks.last().copied().unwrap_or(cached_prefix);
                if junction > last_prior {
                    let dist = junction - last_prior;
                    let prev_grid_start =
                        last_prior + ((dist - 1) / chunk_limit_u32) * chunk_limit_u32;
                    prompt_tokens.saturating_sub(prev_grid_start) <= chunk_limit_u32
                } else {
                    false
                }
            } else {
                false
            };
            if !omit_junction {
                breaks.push(junction);
            }
        }
        if let Some(extra) = extra {
            for &b in extra {
                if b > cached_prefix && b < prompt_tokens {
                    breaks.push(b);
                }
            }
        }
        breaks.sort_unstable();
        breaks.dedup();
        breaks
    }
    /// Access the paged KV coordinator if initialized.
    pub fn paged_coordinator(&self) -> Option<&Inkling2KVCacheCoordinator> {
        self.paged.as_ref().map(|r| &r.coordinator)
    }

    /// Mutably access the paged KV coordinator if initialized.
    pub fn paged_coordinator_mut(&mut self) -> Option<&mut Inkling2KVCacheCoordinator> {
        self.paged.as_mut().map(|r| &mut r.coordinator)
    }

    /// Snapshot `seq_id`'s 48-visit ShortConv state (O(1) MLX array refcount clone; used by Phase 5
    /// DSpark speculative rollback).
    pub fn snapshot_paged_conv_state(&self, seq_id: SeqId) -> Option<Inkling2ShortConvState> {
        self.paged.as_ref()?.snapshot_conv_state(seq_id)
    }

    /// Restore `seq_id`'s 48-visit ShortConv state after a speculative rollback.
    pub fn restore_paged_conv_state(&mut self, seq_id: SeqId, state: Inkling2ShortConvState) {
        if let Some(ref mut rt) = self.paged {
            rt.restore_conv_state(seq_id, state);
        }
    }

    /// Reset a single paged sequence (both KV groups + 48-visit ShortConv state).
    pub fn reset_paged_sequence(&mut self, seq_id: SeqId) -> Result<()> {
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Inkling2Model: paged runtime not initialized"))?;
        rt.reset_sequence(seq_id, &self.config)
    }

    /// Record an already-fused DFlash2 context slice (`[keep, D]` or `[1, keep, D]`) starting at
    /// `first_pos` into `seq_id`'s live 4-bit [`DraftContextWindow`] ring.
    pub(crate) fn record_fused_to_draft_window(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused_kept: &MxArray,
    ) -> Result<()> {
        let Some(ref draft) = self.dflash2 else {
            return Ok(());
        };
        let width = draft.config.context_width();
        let slots = draft.config.sliding_window as u32;
        if width == 0 || slots == 0 {
            return Ok(());
        }
        if let Some(ref mut rt) = self.paged {
            rt.record_fused_draft_window(seq_id, first_pos, fused_kept, width, slots)?;
        }
        Ok(())
    }

    /// Best-effort DFlash2 draft-window capture for already-fused context rows: on any error,
    /// logs a warning and invalidates `seq_id`'s optional draft windows without failing the
    /// already-committed target KV, ShortConv, and live draft ring step.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn record_fused_to_draft_window_best_effort(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused_kept: &MxArray,
    ) {
        self.record_fused_to_draft_window_best_effort_inner(seq_id, first_pos, fused_kept);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_fused_to_draft_window_best_effort(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused_kept: &MxArray,
    ) {
        self.record_fused_to_draft_window_best_effort_inner(seq_id, first_pos, fused_kept);
    }

    fn record_fused_to_draft_window_best_effort_inner(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        fused_kept: &MxArray,
    ) {
        if let Err(err) = self.record_fused_to_draft_window(seq_id, first_pos, fused_kept) {
            tracing::warn!(
                target: "mlx_core::inkling2::paged",
                "Inkling2: optional DFlash2 draft window capture failed for seq {seq_id} at pos {first_pos} ({err}); invalidating draft window"
            );
            if let Some(rt) = self.paged.as_mut() {
                rt.invalidate_draft_window(seq_id);
            }
        }
    }

    /// Fuse the first `keep` rows of target `taps` (`[T, D]` per tapped visit) via the loaded
    /// DFlash2 draft model and store them starting at `first_pos` into `seq_id`'s live 4-bit
    /// [`DraftContextWindow`] ring (used on AR prefill/decode/peer paths when DFlash2 is loaded).
    pub(crate) fn record_taps_to_draft_window(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        taps: &[MxArray],
        keep: usize,
    ) -> Result<()> {
        if keep == 0 || taps.is_empty() {
            return Ok(());
        }
        let (fused, width, slots) = {
            let Some(ref draft) = self.dflash2 else {
                return Ok(());
            };
            let expected = draft.config.target_layers.len();
            if taps.len() != expected {
                return Err(Error::from_reason(format!(
                    "Inkling2 record_taps_to_draft_window expected {expected} taps, got {}",
                    taps.len()
                )));
            }
            let total_rows = taps[0].shape_at(0)? as usize;
            if keep > total_rows {
                return Err(Error::from_reason(format!(
                    "Inkling2 record_taps_to_draft_window keep={keep} exceeds tap rows {total_rows}"
                )));
            }
            let mut taps_3d = Vec::with_capacity(taps.len());
            for tap in taps {
                let sliced = if keep < total_rows {
                    tap.slice_axis(0, 0, keep as i64)?
                } else {
                    tap.clone()
                };
                let bf16 = if sliced.dtype()? == DType::BFloat16 {
                    sliced
                } else {
                    sliced.astype(DType::BFloat16)?
                };
                taps_3d.push(bf16.expand_dims(0)?);
            }
            let fused = draft.fuse_context(&taps_3d)?;
            (
                fused,
                draft.config.context_width(),
                draft.config.sliding_window as u32,
            )
        };
        if width == 0 || slots == 0 {
            return Ok(());
        }
        if let Some(ref mut rt) = self.paged {
            rt.record_fused_draft_window(seq_id, first_pos, &fused, width, slots)?;
        }
        Ok(())
    }

    /// Best-effort AR draft-window capture: on any error, logs a warning and invalidates
    /// `seq_id`'s optional draft windows without failing the already-committed AR step.
    pub(crate) fn record_taps_to_draft_window_best_effort(
        &mut self,
        seq_id: SeqId,
        first_pos: u32,
        taps: &[MxArray],
        keep: usize,
        context: &str,
    ) {
        if let Err(err) = self.record_taps_to_draft_window(seq_id, first_pos, taps, keep) {
            tracing::warn!(
                target: "mlx_core::inkling2::paged",
                "Inkling2 {context}: optional DFlash2 draft window capture failed for seq {seq_id} ({err}); invalidating draft window"
            );
            if let Some(rt) = self.paged.as_mut() {
                rt.invalidate_draft_window(seq_id);
            }
        }
    }

    /// Best-effort batched AR draft-window capture after target KV + ShortConv have committed.
    ///
    /// - If fusing the batch fails, warns and invalidates every row in `planned_rows`.
    /// - If slicing or storing an individual row fails, warns and invalidates ONLY that row,
    ///   leaving unaffected peer rows' draft windows intact.
    #[cfg(not(feature = "test-hooks"))]
    fn record_batched_taps_to_draft_windows_best_effort(
        &mut self,
        planned_rows: &[(SeqId, u32)],
        taps: &[MxArray],
    ) {
        self.record_batched_taps_to_draft_windows_best_effort_inner(planned_rows, taps);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn record_batched_taps_to_draft_windows_best_effort(
        &mut self,
        planned_rows: &[(SeqId, u32)],
        taps: &[MxArray],
    ) {
        self.record_batched_taps_to_draft_windows_best_effort_inner(planned_rows, taps);
    }

    fn record_batched_taps_to_draft_windows_best_effort_inner(
        &mut self,
        planned_rows: &[(SeqId, u32)],
        taps: &[MxArray],
    ) {
        if taps.is_empty() {
            return;
        }
        let any_reuse = self
            .paged
            .as_ref()
            .is_some_and(|rt| planned_rows.iter().any(|&(sid, _)| rt.seq_reuse_cache(sid)));
        if !any_reuse {
            return;
        }
        let Some(ref draft) = self.dflash2 else {
            return;
        };
        let fuse_res: Result<(MxArray, u32, u32)> = (|| {
            let expected = draft.config.target_layers.len();
            if taps.len() != expected {
                return Err(Error::from_reason(format!(
                    "Inkling2 batched draft window capture expected {expected} taps, got {}",
                    taps.len()
                )));
            }
            let total_rows = taps[0].shape_at(0)? as usize;
            if total_rows != planned_rows.len() {
                return Err(Error::from_reason(format!(
                    "Inkling2 batched draft window capture tap rows {total_rows} != batch {}",
                    planned_rows.len()
                )));
            }
            let mut taps_3d = Vec::with_capacity(taps.len());
            for tap in taps {
                let bf16 = if tap.dtype()? == DType::BFloat16 {
                    tap.clone()
                } else {
                    tap.astype(DType::BFloat16)?
                };
                taps_3d.push(bf16.expand_dims(0)?);
            }
            let fused = draft.fuse_context(&taps_3d)?;
            Ok((
                fused,
                draft.config.context_width(),
                draft.config.sliding_window as u32,
            ))
        })();
        let (fused, width, slots) = match fuse_res {
            Ok(out) => out,
            Err(err) => {
                tracing::warn!(
                    target: "mlx_core::inkling2::paged",
                    "Inkling2 batched AR decode: optional DFlash2 draft window fuse failed ({err}); invalidating {} row(s)",
                    planned_rows.len()
                );
                if let Some(rt) = self.paged.as_mut() {
                    for &(seq_id, _) in planned_rows {
                        if rt.seq_reuse_cache(seq_id) {
                            rt.invalidate_draft_window(seq_id);
                        }
                    }
                }
                return;
            }
        };
        if width == 0 || slots == 0 {
            return;
        }
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        for (i, &(seq_id, pos)) in planned_rows.iter().enumerate() {
            if !rt.seq_reuse_cache(seq_id) {
                continue;
            }
            let row_res = (|| -> Result<()> {
                let row_fused = fused.slice_axis(1, i as i64, (i + 1) as i64)?;
                rt.record_fused_draft_window(seq_id, pos, &row_fused, width, slots)
            })();
            if let Err(err) = row_res {
                tracing::warn!(
                    target: "mlx_core::inkling2::paged",
                    "Inkling2 batched AR decode: optional DFlash2 draft window capture failed for seq {seq_id} ({err}); invalidating draft window"
                );
                rt.invalidate_draft_window(seq_id);
            }
        }
    }

    /// Evaluate pending pool writes, asynchronously schedule updated ShortConv states,
    /// and prune expired SWA blocks for `seq_id`.
    /// Returns the number of SWA physical blocks reclaimed.
    pub fn settle_paged_step(&mut self, seq_id: SeqId) -> Result<u32> {
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Inkling2Model: paged runtime not initialized"))?;
        rt.coordinator
            .eval_pending_pool_writes_all()
            .map_err(Error::from_reason)?;
        let mut arrays: Vec<&MxArray> = Vec::new();
        if let Some(conv) = rt.conv_states.get(&seq_id) {
            for v in &conv.visits {
                arrays.push(&v.k);
                arrays.push(&v.v);
                arrays.push(&v.attn_post);
                arrays.push(&v.mlp_post);
            }
        }
        if let Some(dw) = rt.draft_windows.get(&seq_id) {
            dw.collect_arrays(&mut arrays);
        }
        arrays.retain(|arr| !arr.is_available());
        if !arrays.is_empty() {
            MxArray::flush_graph_barrier_with_context(&arrays, "inkling2_settle_paged_step")?;
        }
        rt.coordinator
            .prune_sliding_all(seq_id)
            .map_err(Error::from_reason)
    }

    /// Evaluate pending pool writes and prune expired SWA blocks anchored at `committed_tokens`
    /// (safe during an open speculative cycle).
    pub fn settle_paged_step_committed(
        &mut self,
        seq_id: SeqId,
        committed_tokens: u32,
    ) -> Result<u32> {
        let rt = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Inkling2Model: paged runtime not initialized"))?;
        rt.coordinator
            .eval_pending_pool_writes_all()
            .map_err(Error::from_reason)?;
        rt.coordinator
            .prune_sliding_all_committed(seq_id, committed_tokens)
            .map_err(Error::from_reason)
    }

    /// Atomically roll back an aborted or failed prefill unit `[unit_start..)` for `seq_id`
    /// across BOTH Group 0 (Global) and Group 1 (SWA) KV caches, ShortConv state, block-boundary
    /// snapshots, draft windows, and any draft lane that drifted past `unit_start`.
    fn rollback_prefill_unit(
        &mut self,
        seq_id: SeqId,
        unit_start: usize,
        unit_initial_conv: Option<Inkling2ShortConvState>,
    ) {
        let target_u32 = u32::try_from(unit_start).unwrap_or(u32::MAX);
        if let Some(rt) = self.paged.as_mut() {
            let _ = rt.coordinator.eval_pending_pool_writes_all();
            // Drain any asynchronously submitted Metal prefill windows before
            // rolling back and returning physical KV slots to the allocator.
            crate::array::synchronize();
            if let Ok(committed) = rt.coordinator.request_token_count_all(seq_id) {
                let delta = committed.saturating_sub(target_u32);
                if delta > 0 {
                    let _ = rt.coordinator.rollback_last_tokens_all(seq_id, delta);
                }
            }
            match unit_initial_conv {
                Some(conv) if unit_start > 0 => {
                    rt.conv_states.insert(seq_id, conv);
                }
                _ => {
                    rt.conv_states.remove(&seq_id);
                }
            }
            rt.rewind_block_boundary_conv(seq_id, target_u32);
        }
        // Defense-in-depth fail-closed guard: draft taps are deferred until full-unit commit,
        // so `committed_len()` should already equal `unit_start`; drop if ever ahead.
        if self
            .scheduled_dspark
            .seq_lanes
            .get(&seq_id)
            .is_some_and(|lane| lane.ctx.committed_len() as usize > unit_start)
        {
            self.scheduled_dspark.seq_lanes.remove(&seq_id);
            self.scheduled_dspark.sync_decode_limit();
        }
        if self
            .dspark_turn_contexts
            .get(&seq_id)
            .is_some_and(|ctx| ctx.committed_len() as usize > unit_start)
        {
            self.dspark_turn_contexts.remove(&seq_id);
        }
    }

    /// Phase 1 of atomic prefill unit commit: feed buffered sub-slices into DSpark/DFlash2 draft
    /// contexts and capture any per-sub-slice boundary draft windows WITHOUT mutating
    /// `block_boundary_conv` or `StateStore`.
    ///
    /// If any fallible draft append fails, restores any pre-unit `block_boundary_draft_window`
    /// and returns `Err` so `rollback_prefill_unit` rewinds live state cleanly while leaving
    /// `StateStore` checkpoints and Group 0 block marks completely untouched.
    fn stage_prefill_unit_subs(
        &mut self,
        seq_id: SeqId,
        reuse_cache: bool,
        tap_visits: &[usize],
        subs: Vec<PendingPrefillSubSlice>,
        context: &'static str,
    ) -> Result<StagedPrefillUnit> {
        let prior_boundary_draft_window = self
            .paged
            .as_mut()
            .and_then(|rt| rt.block_boundary_draft_window.remove(&seq_id));
        let mut boundaries = Vec::with_capacity(subs.len());

        let stage_res: Result<()> = (|| {
            for sub in subs {
                let mut draft_window_invalidated = false;
                if !tap_visits.is_empty() {
                    if self.scheduled_dspark.seq_lanes.contains_key(&seq_id) {
                        #[cfg(any(test, feature = "test-hooks"))]
                        if FAIL_PREFILL_DRAFT_APPEND_AT.with(std::cell::Cell::get)
                            == Some((seq_id, sub.first_pos))
                        {
                            return Err(Error::from_reason(format!(
                                "injected prefill draft append failure for seq {seq_id} at pos {}",
                                sub.first_pos
                            )));
                        }
                        self.append_scheduled_dspark_prefill(
                            seq_id,
                            sub.first_pos,
                            &sub.captured_taps,
                            sub.rows,
                        )?;
                        if reuse_cache
                            && self.dflash2.is_some()
                            && !sub.captured_taps.is_empty()
                            && sub.rows > 0
                            && self.paged.as_ref().is_some_and(|rt| {
                                rt.seq_reuse_cache(seq_id)
                                    && !rt.draft_windows.contains_key(&seq_id)
                            })
                        {
                            draft_window_invalidated = true;
                        }
                    } else if reuse_cache && self.dflash2.is_some() && !sub.captured_taps.is_empty()
                    {
                        self.record_taps_to_draft_window_best_effort(
                            seq_id,
                            sub.first_pos,
                            &sub.captured_taps,
                            sub.rows,
                            context,
                        );
                        if sub.rows > 0
                            && self
                                .paged
                                .as_ref()
                                .is_some_and(|rt| !rt.draft_windows.contains_key(&seq_id))
                        {
                            draft_window_invalidated = true;
                        }
                    }
                }
                let draft_window = self
                    .paged
                    .as_mut()
                    .and_then(|rt| rt.block_boundary_draft_window.remove(&seq_id));
                boundaries.push(StagedPrefillBoundary {
                    end: sub.end,
                    conv_after: sub.conv_after,
                    draft_window,
                    draft_window_invalidated,
                });
            }
            Ok(())
        })();

        if let Err(err) = stage_res {
            if let Some(prior) = prior_boundary_draft_window
                && let Some(rt) = self.paged.as_mut()
            {
                rt.block_boundary_draft_window.insert(seq_id, prior);
            }
            return Err(err);
        }

        Ok(StagedPrefillUnit {
            prior_boundary_draft_window,
            boundaries,
        })
    }

    /// Phase 2 of atomic prefill unit commit: runs ONLY after every fallible draft append and
    /// committed KV pool write has succeeded. Records block-aligned ShortConv + draft-window
    /// boundaries and publishes rolling checkpoints / prompt junctions to `StateStore` BEFORE
    /// final SWA pruning retires blocks past `unit_start`.
    fn publish_staged_prefill_boundaries(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        cache_salt: u64,
        reuse_cache: bool,
        staged: StagedPrefillUnit,
        context: &'static str,
    ) {
        let bs = self
            .paged
            .as_ref()
            .map_or(1, |rt| rt.coordinator.block_size().max(1));
        if let Some(prior) = staged.prior_boundary_draft_window
            && let Some(rt) = self.paged.as_mut()
        {
            rt.block_boundary_draft_window.insert(seq_id, prior);
        }
        for sub in staged.boundaries {
            if let Some(rt) = self.paged.as_mut() {
                if sub.draft_window_invalidated {
                    rt.block_boundary_draft_window.remove(&seq_id);
                } else if let Some((wb, win)) = sub.draft_window {
                    rt.block_boundary_draft_window.insert(seq_id, (wb, win));
                }
                if let Ok(sub_end_u32) = u32::try_from(sub.end)
                    && sub_end_u32 > 0
                    && sub_end_u32.is_multiple_of(bs)
                {
                    rt.push_block_boundary_conv(seq_id, sub_end_u32, sub.conv_after.clone());
                }
            }
            if reuse_cache {
                self.maybe_capture_rolling_checkpoint_with_conv_best_effort(
                    seq_id,
                    source,
                    sub.end,
                    &sub.conv_after,
                    cache_salt,
                    context,
                );
            }
        }
    }

    /// Post-publication async eval and SWA pruning for an already-committed prefill unit.
    ///
    /// Called ONLY after `settle_paged_step_committed` has already validated and evaluated all
    /// pending KV pool writes and `publish_staged_prefill_boundaries` has published any staged
    /// checkpoints, so a warning-only prune error can never report a rolled-back unit after
    /// `StateStore` publication.
    fn finish_committed_prefill_settle(&mut self, seq_id: SeqId, context: &'static str) {
        if let Err(err) = self.settle_paged_step(seq_id) {
            tracing::warn!(
                target: "mlx_core::inkling2::paged",
                seq_id,
                context,
                error = %err,
                "Inkling2 {context}: post-commit SWA prune failed after StateStore publication; keeping committed state"
            );
        }
    }

    /// Abort an in-flight layer-chunked prefill run for `seq_id`, rolling back ALL uncommitted
    /// KV rows across every sub-slice of `[unit_start..committed)` and restoring the ShortConv
    /// snapshot captured before sub-slice 0.
    pub(crate) fn abort_prefill_run(&mut self, seq_id: SeqId) {
        let Some(run) = self.prefill_runs.remove(&seq_id) else {
            return;
        };
        self.rollback_prefill_unit(seq_id, run.unit_start, run.unit_initial_conv);
    }

    /// Execute one pass (up to `budget_ms`, or to completion when `None`) of the scheduled
    /// prefill unit `source[start..end)` for `seq_id`.
    ///
    /// Returns:
    /// - `ScheduledPrefillPass::Paused` when `budget_ms` expires mid-48-visit pass so active
    ///   decode lanes can interleave batched `[N, 1]` decode steps without exceeding the 500ms gap.
    /// - `ScheduledPrefillPass::Done(logits)` once all 48 visits complete (producing `[vocab]`
    ///   logits when `end == source.len()`, else `None`), settling KV writes, pruning expired SWA
    ///   blocks, and publishing a rolling `StateClass::Checkpoint` when `end` lands on a planned
    ///   checkpoint rung.
    #[allow(clippy::too_many_arguments)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn run_paged_prefill_pass(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        start: usize,
        end: usize,
        cache_salt: u64,
        reuse_cache: bool,
        generation_stream: Stream,
        budget_ms: Option<f64>,
    ) -> Result<ScheduledPrefillPass> {
        self.run_paged_prefill_pass_inner(
            seq_id,
            source,
            start,
            end,
            cache_salt,
            reuse_cache,
            generation_stream,
            budget_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn run_paged_prefill_pass(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        start: usize,
        end: usize,
        cache_salt: u64,
        reuse_cache: bool,
        generation_stream: Stream,
        budget_ms: Option<f64>,
    ) -> Result<ScheduledPrefillPass> {
        self.run_paged_prefill_pass_inner(
            seq_id,
            source,
            start,
            end,
            cache_salt,
            reuse_cache,
            generation_stream,
            budget_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_paged_prefill_pass_inner(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        start: usize,
        end: usize,
        cache_salt: u64,
        reuse_cache: bool,
        generation_stream: Stream,
        budget_ms: Option<f64>,
    ) -> Result<ScheduledPrefillPass> {
        let _ctx = StreamContext::new(generation_stream);
        if start >= end || end > source.len() {
            return Err(Error::from_reason(format!(
                "Inkling2 run_paged_prefill_pass: invalid slice [{start}..{end}) for len {}",
                source.len()
            )));
        }
        // Disable CUDA Graph capture during multi-row paged prefill passes so
        // dynamic prefill shapes don't incur graph-capture churn or 48x/chunk
        // `encoder.commit()` graph breaks in `Inkling2QrClipSconvK4KvPrepPagedCuda`.
        // Scoped to this pass call so interleaved `[N, 1]` decode steps between
        // `ScheduledPrefillPass::Paused` keep CUDA graphs enabled.
        let _graphs_guard =
            (end - start > 1).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let bs = {
            let rt = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Inkling2Inner: paged runtime missing"))?;
            rt.seq_cache_salt.insert(seq_id, cache_salt);
            rt.coordinator.block_size()
        };

        // Fast path: unbounded slice with no active run executes sub-slices (splitting at any
        // internal rolling checkpoint or prompt junction when `reuse_cache` permits publication),
        // committing atomically at `end` or rolling back the entire unit to `start` on error.
        if budget_ms.is_none() && !self.prefill_runs.contains_key(&seq_id) {
            let (mut subs, has_extra, chunk_limit) = {
                let extra = self
                    .paged
                    .as_ref()
                    .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id));
                let has_extra = extra.is_some_and(|e| !e.is_empty());
                let chunk_limit = self
                    .paged
                    .as_ref()
                    .map_or(default_inkling2_paged_prefill_max_chunk() as usize, |rt| {
                        rt.prefill_chunk_size
                    })
                    .max(1);
                let subs = if reuse_cache {
                    prefill_sub_boundaries_with_extra(start, end, source.len(), bs, extra)
                } else {
                    vec![end]
                };
                (subs, has_extra, chunk_limit)
            };
            let tap_visits = if self.scheduled_dspark.seq_lanes.contains_key(&seq_id) {
                self.active_draft_tap_visits()
                    .map(|taps| taps.to_vec())
                    .unwrap_or_default()
            } else if reuse_cache && let Some(ref draft) = self.dflash2 {
                draft.config.target_layers.clone()
            } else {
                Vec::new()
            };
            let can_fold_junction = crate::accelerator::cuda_ops_available()
                && reuse_cache
                && self.config.sconv_kernel_size == 4
                && tap_visits.is_empty()
                && self.dflash2.is_none()
                && self.dspark.is_none()
                && !has_extra;
            let mut folded_mid_junction: Option<usize> = None;
            if can_fold_junction && subs.len() >= 2 {
                let last = subs[subs.len() - 1];
                let prev = subs[subs.len() - 2];
                let prev_start = if subs.len() >= 3 {
                    subs[subs.len() - 3]
                } else {
                    start
                };
                let bs_usize = bs.max(1) as usize;
                let junction = (source.len().saturating_sub(1) / bs_usize) * bs_usize;
                if last == source.len()
                    && prev == junction
                    && junction > prev_start
                    && junction < source.len()
                    && last - prev_start <= chunk_limit
                {
                    subs.remove(subs.len() - 2);
                    folded_mid_junction = Some(junction);
                }
            }
            // Proactively reclaim idle Group 1 SWA owners for the whole unit before sub-slice 0.
            let unit_end_u32 = u32::try_from(end).unwrap_or(u32::MAX);
            self.ensure_swa_headroom_for_total(seq_id, unit_end_u32);

            let unit_initial_conv = {
                let rt = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Inkling2Inner: paged runtime missing"))?;
                let pos = rt
                    .coordinator
                    .request_token_count_all(seq_id)
                    .map_err(Error::from_reason)?;
                if pos as usize != start {
                    return Err(Error::from_reason(format!(
                        "Inkling2 prefill frontier mismatch: KV at {pos}, expected {start}"
                    )));
                }
                if start == 0 {
                    let _ = rt.ensure_conv_state(seq_id, &self.config)?;
                    None
                } else {
                    Some(rt.ensure_conv_state(seq_id, &self.config)?.clone())
                }
            };

            let fast_res: Result<(Option<MxArray>, StagedPrefillUnit)> = (|| {
                let mut sub_start = start;
                let mut final_logits_opt = None;
                let mut pending_subs: Vec<PendingPrefillSubSlice> =
                    Vec::with_capacity(subs.len() + usize::from(folded_mid_junction.is_some()));
                let unit_start_u32 = u32::try_from(start).unwrap_or(u32::MAX);
                for sub_end in subs {
                    let chunk = &source[sub_start..sub_end];
                    let mid_junction =
                        folded_mid_junction.filter(|&j| j > sub_start && j < sub_end);
                    let mid_cap_off = mid_junction.map(|j| j - sub_start);
                    self.ensure_swa_headroom_for_total(seq_id, unit_end_u32);
                    let first_pos = {
                        let rt = self.paged.as_mut().ok_or_else(|| {
                            Error::from_reason("Inkling2Inner: paged runtime missing")
                        })?;
                        rt.ensure_conv_state(seq_id, &self.config)?;
                        let pos = rt
                            .coordinator
                            .request_token_count_all(seq_id)
                            .map_err(Error::from_reason)?;
                        if pos as usize != sub_start {
                            return Err(Error::from_reason(format!(
                                "Inkling2 prefill frontier mismatch: KV at {pos}, expected {sub_start}"
                            )));
                        }
                        rt.coordinator
                            .record_tokens_all(seq_id, chunk)
                            .map_err(Error::from_reason)?;
                        pos
                    };
                    let (logits_opt, taps, mid_conv_opt) = self
                        .forward_paged_single_chunk_with_taps_and_mid_conv(
                            seq_id,
                            chunk,
                            None,
                            first_pos,
                            sub_end == source.len(),
                            &tap_visits,
                            mid_cap_off,
                        )?;
                    if sub_end < end {
                        // Anchor SWA pruning at `unit_start` so both lossless rollback and
                        // boundary checkpoint capture keep every in-window block alive.
                        let _ = self.settle_paged_step_committed(seq_id, unit_start_u32)?;
                        let tap_refs: Vec<&MxArray> =
                            taps.iter().filter(|t| !t.is_available()).collect();
                        if !tap_refs.is_empty() {
                            MxArray::eval_arrays_with_context(
                                &tap_refs,
                                "inkling2_prefill_subslice_taps",
                            )?;
                        }
                    } else if let Some(rt) = self.paged.as_mut() {
                        rt.coordinator
                            .eval_pending_pool_writes_all()
                            .map_err(Error::from_reason)?;
                    }
                    let conv_after = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.conv_states.get(&seq_id).cloned())
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Inkling2 prefill fast path: missing conv state for seq {seq_id}"
                            ))
                        })?;
                    if let (Some(j_abs), Some(mid_conv)) = (mid_junction, mid_conv_opt) {
                        pending_subs.push(PendingPrefillSubSlice {
                            first_pos,
                            end: j_abs,
                            rows: j_abs - sub_start,
                            conv_after: mid_conv,
                            captured_taps: Vec::new(),
                        });
                    }
                    pending_subs.push(PendingPrefillSubSlice {
                        first_pos: mid_junction
                            .and_then(|j| u32::try_from(j).ok())
                            .unwrap_or(first_pos),
                        end: sub_end,
                        rows: mid_junction.map_or(chunk.len(), |j| sub_end - j),
                        conv_after,
                        captured_taps: taps,
                    });
                    if sub_end == end {
                        final_logits_opt = logits_opt;
                    }
                    sub_start = sub_end;
                }
                let final_logits = match final_logits_opt {
                    Some(l) => Some(l.squeeze(Some(&[0]))?),
                    None => None,
                };
                let _ = self.settle_paged_step_committed(seq_id, unit_start_u32)?;
                let staged = self.stage_prefill_unit_subs(
                    seq_id,
                    reuse_cache,
                    &tap_visits,
                    pending_subs,
                    "scheduled prefill",
                )?;
                Ok((final_logits, staged))
            })();
            return match fast_res {
                Ok((logits, staged)) => {
                    self.publish_staged_prefill_boundaries(
                        seq_id,
                        source,
                        cache_salt,
                        reuse_cache,
                        staged,
                        "scheduled prefill",
                    );
                    self.finish_committed_prefill_settle(seq_id, "scheduled prefill");
                    Ok(ScheduledPrefillPass::Done(logits))
                }
                Err(err) => {
                    self.rollback_prefill_unit(seq_id, start, unit_initial_conv);
                    Err(err)
                }
            };
        }

        // Resumable pass path: either resume an existing run for `[start..end)` or initialize one
        // starting at the first internal sub-boundary.
        let mut run = match self.prefill_runs.remove(&seq_id) {
            Some(existing)
                if existing.unit_start == start
                    && existing.unit_end == end
                    && existing.reuse_cache == reuse_cache =>
            {
                existing
            }
            Some(stale) => {
                // Unit changed (e.g. after replay); roll back stale unit cleanly.
                self.prefill_runs.insert(seq_id, stale);
                self.abort_prefill_run(seq_id);
                let first_sub_end = if reuse_cache {
                    let extra = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id));
                    prefill_sub_boundaries_with_extra(start, end, source.len(), bs, extra)[0]
                } else {
                    end
                };
                self.init_prefill_run(
                    seq_id,
                    source,
                    start,
                    end,
                    start,
                    first_sub_end,
                    cache_salt,
                    reuse_cache,
                    first_sub_end == source.len(),
                    None,
                    Vec::new(),
                )?
            }
            None => {
                let first_sub_end = if reuse_cache {
                    let extra = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id));
                    prefill_sub_boundaries_with_extra(start, end, source.len(), bs, extra)[0]
                } else {
                    end
                };
                self.init_prefill_run(
                    seq_id,
                    source,
                    start,
                    end,
                    start,
                    first_sub_end,
                    cache_salt,
                    reuse_cache,
                    first_sub_end == source.len(),
                    None,
                    Vec::new(),
                )?
            }
        };

        let pass_started = Instant::now();
        let visits = self.config.visits();
        let num_visits = visits.len();
        let block_size_res = self.config.n_layers_per_attn_res_block;
        let act_dtype = DType::BFloat16;
        let lc = self.config.loop_config.clone();
        let core_len = lc.as_ref().map_or(0, |c| c.core_end - c.core_start);

        let mut visits_this_pass = 0usize;
        loop {
            let cu_seqlens_q = [0usize, run.rows as usize];
            let mode = PagedWaveMode::Single {
                seq_id,
                first_pos: run.first_pos,
                floor: run.first_pos,
                rows: run.rows,
                use_mpp_prefill: run.use_mpp_prefill,
                mpp_pass: run.mpp_pass,
                pages_per_split: run.pages_per_split,
                int8_q_from: run.int8_q_from,
            };

            // Extract `conv` ONCE before the visit loop (zero per-visit HashMap remove/insert!).
            let mut conv_state = match self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Inkling2Inner: paged runtime missing"))
                .and_then(|rt| {
                    rt.conv_states.remove(&seq_id).ok_or_else(|| {
                        Error::from_reason(format!(
                            "Inkling2 prefill pass: missing conv state for seq {seq_id}"
                        ))
                    })
                }) {
                Ok(c) => c,
                Err(err) => {
                    self.prefill_runs.insert(seq_id, run);
                    self.abort_prefill_run(seq_id);
                    return Err(err);
                }
            };

            let mut loop_outcome: Result<bool> = Ok(false); // Ok(true) => paused
            let mut prev_barrier: Option<Vec<MxArray>> = None;
            while run.next_visit < num_visits {
                if self
                    .turn_cancel
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Relaxed))
                {
                    loop_outcome = Err(Error::from_reason("prefill cancelled"));
                    break;
                }

                let visit_idx = run.next_visit;
                let v_meta = visits[visit_idx];

                // Handle Prelude -> Core pass transitions & cross-pass bank resets
                // identically to `forward_paged_wave_inner` (zero normalize/stack dispatches!).
                if let Some(ref lc_ref) = lc {
                    if visit_idx == lc_ref.core_start && run.prelude_partial.is_none() {
                        run.prelude_blocks = run.blocks.clone();
                        run.prelude_partial = Some(run.partial.clone());
                        run.prelude_block_count = run.prelude_blocks.len();
                    } else if v_meta.pass_idx > 0
                        && core_len > 0
                        && visit_idx == lc_ref.core_start + v_meta.pass_idx * core_len
                    {
                        let mut bank = Vec::with_capacity(
                            run.blocks.len().saturating_sub(run.prelude_block_count + 1) + 1,
                        );
                        bank.extend_from_slice(&run.blocks[run.prelude_block_count + 1..]);
                        bank.push(run.partial.clone());
                        run.blocks = run.prelude_blocks.clone();
                        if let Some(ref pp) = run.prelude_partial {
                            run.partial = pp.clone();
                        }
                        let cross_pass_res: Result<PrefillCrossPass> = (|| {
                            // Bound batched cross-pass `BlockAttnRes` (`[48, T, D]`) to
                            // `T <= 32` (`<= 13.5 MiB` FP32 / `6.75 MiB` BF16 vs `864 MiB` at
                            // `T = 2048`); larger prefill chunks use per-layer 4-query
                            // `BlockAttnRes`.
                            if (super::kernels::metal_is_available()
                                || crate::accelerator::cuda_ops_available())
                                && (run.rows as usize) <= MAX_BATCHED_CROSS_PASS_TOKENS
                            {
                                let rt = self.paged.as_mut().ok_or_else(|| {
                                    Error::from_reason("Inkling2Inner: paged runtime missing")
                                })?;
                                if let Some((all_q, offsets)) = rt
                                    .ensure_batched_cross_pass_queries(
                                        &self.layers,
                                        lc_ref.core_start,
                                        lc_ref.core_end,
                                    )?
                                {
                                    let bank_refs: Vec<&MxArray> = bank.iter().collect();
                                    let loop_mix_dtype = if crate::kernels::inkling2::available()
                                        && (run.rows as usize) > 16
                                    {
                                        DType::BFloat16
                                    } else {
                                        DType::Float32
                                    };
                                    let msgs = inkling2_block_attn_res(
                                        &bank_refs,
                                        None,
                                        all_q,
                                        None,
                                        ATTN_RES_EPS,
                                        ATTN_RES_EPS,
                                        false,
                                        loop_mix_dtype,
                                    )?;
                                    return Ok(PrefillCrossPass::Batched {
                                        msgs,
                                        offsets: offsets.to_vec(),
                                    });
                                }
                            }
                            Ok(PrefillCrossPass::RawBank(bank))
                        })();
                        match cross_pass_res {
                            Ok(cp) => run.current_cross_pass = Some(cp),
                            Err(err) => {
                                loop_outcome = Err(err);
                                break;
                            }
                        }
                    } else if visit_idx == lc_ref.core_start + lc_ref.num_passes * core_len {
                        // Entering Coda: clear cross-pass bank.
                        run.current_cross_pass = None;
                    }
                }

                // Target hidden state taps (`[5, 23, 41]`): capture AFTER any pass restart and
                // BEFORE executing the layer at `visit_idx`!
                if run.tap_visits.contains(&visit_idx) {
                    run.captured_taps.push(run.partial.clone());
                }

                let layer = &self.layers[v_meta.phys_layer];
                let cross_pass_in = match run.current_cross_pass.as_ref() {
                    Some(PrefillCrossPass::Batched { msgs, offsets }) => offsets
                        .get(v_meta.phys_layer)
                        .copied()
                        .flatten()
                        .map(|stream_offset| CrossPassInput::Batched {
                            msgs,
                            stream_offset,
                        }),
                    Some(PrefillCrossPass::RawBank(bank)) => {
                        Some(CrossPassInput::RawBank(bank.as_slice()))
                    }
                    None => None,
                };

                let step_res = {
                    let rt = self
                        .paged
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Inkling2Inner: paged runtime missing"));
                    match rt {
                        Err(e) => Err(e),
                        Ok(rt) => {
                            let route_res = rt
                                .coordinator
                                .route_for_visit(visit_idx)
                                .ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "Inkling2 prefill pass: missing KV route for visit {visit_idx}"
                                    ))
                                })
                                .cloned();
                            match route_res {
                                Err(e) => Err(e),
                                Ok(route) => match rt
                                    .coordinator
                                    .adapter_mut(route.group_id)
                                    .map_err(Error::from_reason)
                                {
                                    Err(e) => Err(e),
                                    Ok(adapter) => {
                                        let group_meta = &run.group_metas[route.group_id];
                                        let visit_convs_in = [&conv_state.visits[visit_idx]];
                                        let mut visit_convs_out: [Option<VisitShortConvState>; 1] =
                                            [None];
                                        let res = forward_physical_layer_paged(
                                            layer,
                                            &mut run.blocks,
                                            &mut run.partial,
                                            block_size_res,
                                            route.physical_layer_ordinal as u32,
                                            adapter,
                                            group_meta,
                                            run.kv_dtype,
                                            run.block_size,
                                            &mode,
                                            &cu_seqlens_q,
                                            run.global_tau.as_ref(),
                                            &visit_convs_in,
                                            &mut visit_convs_out,
                                            None,
                                            cross_pass_in,
                                            std::slice::from_mut(&mut run.mpp_workspace),
                                            act_dtype,
                                        );
                                        if res.is_ok()
                                            && let Some(next_vc) = visit_convs_out[0].take()
                                        {
                                            conv_state.visits[visit_idx] = next_vc;
                                        }
                                        res
                                    }
                                },
                            }
                        }
                    }
                };

                if let Err(err) = step_res {
                    loop_outcome = Err(err);
                    break;
                }

                run.next_visit += 1;
                visits_this_pass += 1;

                // Check budget every 4 visits. On Metal (`supports_async_overlap()`) and CUDA
                // (`cuda_ops_available()`), use a double-buffered 1-window overlap: submit each
                // 4-visit window asynchronously, then wait on the *previous* window at the next
                // 4-visit checkpoint so CPU graph building overlaps GPU execution while
                // `pass_started.elapsed()` reflects real GPU time and at most one 4-visit window
                // is ever in flight past `budget`. On CUDA single-stream, queue the current window
                // via `async_eval_arrays_with_context` *before* waiting on `prev_barrier` so the
                // GPU stream stays fed with zero idle bubbles (and never falls back to blocking
                // `flush_graph_barrier_with_context` / `async_eval_pending_pool_writes`).
                if let Some(budget) = budget_ms
                    && run.next_visit < num_visits
                    && visits_this_pass >= 4
                    && run.next_visit.is_multiple_of(4)
                {
                    let mut to_eval: Vec<&MxArray> = Vec::with_capacity(run.blocks.len() + 4);
                    for b in &run.blocks {
                        to_eval.push(b);
                    }
                    match run.current_cross_pass.as_ref() {
                        Some(PrefillCrossPass::Batched { msgs, .. }) => to_eval.push(msgs),
                        Some(PrefillCrossPass::RawBank(bank)) => {
                            for b in bank {
                                to_eval.push(b);
                            }
                        }
                        None => {}
                    }
                    to_eval.push(&run.partial);
                    if crate::accelerator::supports_async_overlap() {
                        if let Some(prev) = prev_barrier.take() {
                            let prev_refs: Vec<&MxArray> = prev.iter().collect();
                            if let Err(err) = MxArray::eval_arrays_with_context(
                                &prev_refs,
                                "inkling2_prefill_pass_prev_barrier",
                            ) {
                                loop_outcome = Err(err);
                                break;
                            }
                        }
                        if pass_started.elapsed().as_secs_f64() * 1000.0 >= budget {
                            // Materialize the current window cleanly before pausing/yielding
                            // back to the scheduler.
                            if let Err(err) = MxArray::eval_arrays_with_context(
                                &to_eval,
                                "inkling2_prefill_pass_pause",
                            ) {
                                loop_outcome = Err(err);
                                break;
                            }
                            if let Some(rt) = self.paged.as_mut()
                                && let Err(err) = rt
                                    .coordinator
                                    .eval_pending_pool_writes_all()
                                    .map_err(Error::from_reason)
                            {
                                loop_outcome = Err(err);
                                break;
                            }
                            loop_outcome = Ok(true);
                            break;
                        }
                        if let Some(rt) = self.paged.as_mut() {
                            let num_groups = rt.coordinator.groups().len();
                            let mut pool_err = None;
                            for gid in 0..num_groups {
                                if let Err(err) = rt
                                    .coordinator
                                    .adapter_mut(gid)
                                    .and_then(|adapter| adapter.async_eval_pending_pool_writes())
                                    .map_err(Error::from_reason)
                                {
                                    pool_err = Some(err);
                                    break;
                                }
                            }
                            if let Some(err) = pool_err {
                                loop_outcome = Err(err);
                                break;
                            }
                        }
                        if let Err(err) = MxArray::flush_graph_barrier_with_context(
                            &to_eval,
                            "inkling2_prefill_pass_barrier",
                        ) {
                            loop_outcome = Err(err);
                            break;
                        }
                        prev_barrier = Some(to_eval.iter().map(|&arr| arr.clone()).collect());
                    } else if crate::accelerator::cuda_ops_available() {
                        if prev_barrier.is_none()
                            && pass_started.elapsed().as_secs_f64() * 1000.0 >= budget
                        {
                            if let Err(err) = MxArray::eval_arrays_with_context(
                                &to_eval,
                                "inkling2_prefill_pass_pause",
                            ) {
                                loop_outcome = Err(err);
                                break;
                            }
                            if let Some(rt) = self.paged.as_mut()
                                && let Err(err) = rt
                                    .coordinator
                                    .eval_pending_pool_writes_all()
                                    .map_err(Error::from_reason)
                            {
                                loop_outcome = Err(err);
                                break;
                            }
                            loop_outcome = Ok(true);
                            break;
                        }
                        // Enqueue the current 4-visit window on the default CUDA stream BEFORE
                        // waiting on `prev_barrier` so GPU execution continues seamlessly with
                        // zero bubble (all KV writes are direct dependencies of `run.partial`).
                        if let Err(err) = MxArray::async_eval_arrays_with_context(
                            &to_eval,
                            "inkling2_prefill_pass_barrier",
                        ) {
                            loop_outcome = Err(err);
                            break;
                        }
                        if let Some(prev) = prev_barrier.take() {
                            let prev_refs: Vec<&MxArray> = prev.iter().collect();
                            if let Err(err) = MxArray::eval_arrays_with_context(
                                &prev_refs,
                                "inkling2_prefill_pass_prev_barrier",
                            ) {
                                loop_outcome = Err(err);
                                break;
                            }
                        }
                        if pass_started.elapsed().as_secs_f64() * 1000.0 >= budget {
                            if let Err(err) = MxArray::eval_arrays_with_context(
                                &to_eval,
                                "inkling2_prefill_pass_pause",
                            ) {
                                loop_outcome = Err(err);
                                break;
                            }
                            if let Some(rt) = self.paged.as_mut()
                                && let Err(err) = rt
                                    .coordinator
                                    .eval_pending_pool_writes_all()
                                    .map_err(Error::from_reason)
                            {
                                loop_outcome = Err(err);
                                break;
                            }
                            loop_outcome = Ok(true);
                            break;
                        }
                        prev_barrier = Some(to_eval.iter().map(|&arr| arr.clone()).collect());
                    } else {
                        if let Err(err) = MxArray::eval_arrays_with_context(
                            &to_eval,
                            "inkling2_prefill_pass_barrier",
                        ) {
                            loop_outcome = Err(err);
                            break;
                        }
                        if let Some(rt) = self.paged.as_mut()
                            && let Err(err) = rt
                                .coordinator
                                .eval_pending_pool_writes_all()
                                .map_err(Error::from_reason)
                        {
                            loop_outcome = Err(err);
                            break;
                        }
                        if pass_started.elapsed().as_secs_f64() * 1000.0 >= budget {
                            loop_outcome = Ok(true);
                            break;
                        }
                    }
                }
            }

            // Always restore `conv_state` before handling pause / error / completion!
            if let Some(rt) = self.paged.as_mut() {
                rt.conv_states.insert(seq_id, conv_state);
            }
            match loop_outcome {
                Err(err) => {
                    if (crate::accelerator::supports_async_overlap()
                        || crate::accelerator::cuda_ops_available())
                        && budget_ms.is_some()
                    {
                        // Drain any in-flight async window before aborting and freeing KV slots.
                        crate::array::synchronize();
                    }
                    self.prefill_runs.insert(seq_id, run);
                    self.abort_prefill_run(seq_id);
                    return Err(err);
                }
                Ok(true) => {
                    self.prefill_runs.insert(seq_id, run);
                    return Ok(ScheduledPrefillPass::Paused);
                }
                Ok(false) => {}
            }

            // All 48 visits finished for `[run.start..run.end)`: evaluate outputs/taps and either
            // buffer this intermediate sub-slice (preserving SWA blocks at `unit_start`) or commit
            // the entire unit `[run.unit_start..run.unit_end)` atomically!
            let capture_final_norm = run.tap_visits.contains(&num_visits);
            let is_unit_end = run.end >= run.unit_end;
            let unit_start_u32 = u32::try_from(run.unit_start).unwrap_or(u32::MAX);
            let post_res: Result<(Option<MxArray>, Inkling2ShortConvState)> = (|| {
                let (logits_opt, final_norm_opt) = self.compute_final_norm_and_logits(
                    &run.blocks,
                    &run.partial,
                    run.rows as usize,
                    /* last_only */ true,
                    capture_final_norm,
                    run.compute_last_logits,
                    LogitsOutput::FullSoftcap,
                    act_dtype,
                )?;
                if let Some(norm_all) = final_norm_opt {
                    run.captured_taps.push(norm_all);
                }
                let logits = match logits_opt {
                    Some(l) => Some(l.squeeze(Some(&[0]))?),
                    None => {
                        // Coalesce `run.partial` and all `run.captured_taps` (including
                        // `final_norm_opt` just pushed above) into ONE GPU sync per sub-slice.
                        let mut to_eval: Vec<&MxArray> =
                            Vec::with_capacity(1 + run.captured_taps.len());
                        to_eval.push(&run.partial);
                        for tap in &run.captured_taps {
                            to_eval.push(tap);
                        }
                        MxArray::eval_arrays_with_context(
                            &to_eval,
                            "inkling2_prefill_pass_subslice",
                        )?;
                        None
                    }
                };
                if is_unit_end {
                    if let Some(rt) = self.paged.as_mut() {
                        rt.coordinator
                            .eval_pending_pool_writes_all()
                            .map_err(Error::from_reason)?;
                    }
                } else {
                    // Anchor SWA pruning at `unit_start` so rolling back if a later sub-slice
                    // hits `allocation_blocked` or cancellation never touches pruned null blocks.
                    let _ = self.settle_paged_step_committed(seq_id, unit_start_u32)?;
                    let tap_refs: Vec<&MxArray> = run
                        .captured_taps
                        .iter()
                        .filter(|t| !t.is_available())
                        .collect();
                    if !tap_refs.is_empty() {
                        MxArray::eval_arrays_with_context(
                            &tap_refs,
                            "inkling2_prefill_pass_subslice_taps",
                        )?;
                    }
                }
                let conv_after = self
                    .paged
                    .as_ref()
                    .and_then(|rt| rt.conv_states.get(&seq_id).cloned())
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "Inkling2 prefill pass: missing conv state after sub-slice for seq {seq_id}"
                        ))
                    })?;
                Ok((logits, conv_after))
            })();
            let (logits, conv_after) = match post_res {
                Ok(out) => out,
                Err(err) => {
                    self.prefill_runs.insert(seq_id, run);
                    self.abort_prefill_run(seq_id);
                    return Err(err);
                }
            };

            let sub_entry = PendingPrefillSubSlice {
                first_pos: run.first_pos,
                end: run.end,
                rows: run.rows as usize,
                conv_after,
                captured_taps: std::mem::take(&mut run.captured_taps),
            };
            run.pending_subs.push(sub_entry);

            if is_unit_end {
                let unit_start = run.unit_start;
                let unit_initial_conv = run.unit_initial_conv.take();
                let run_cache_salt = run.cache_salt;
                let run_reuse_cache = run.reuse_cache;
                let commit_res: Result<StagedPrefillUnit> = (|| {
                    let _ = self.settle_paged_step_committed(seq_id, unit_start_u32)?;
                    self.stage_prefill_unit_subs(
                        seq_id,
                        run_reuse_cache,
                        &run.tap_visits,
                        std::mem::take(&mut run.pending_subs),
                        "scheduled prefill pass",
                    )
                })();
                let staged = match commit_res {
                    Ok(staged) => staged,
                    Err(err) => {
                        self.rollback_prefill_unit(seq_id, unit_start, unit_initial_conv);
                        return Err(err);
                    }
                };
                self.publish_staged_prefill_boundaries(
                    seq_id,
                    source,
                    run_cache_salt,
                    run_reuse_cache,
                    staged,
                    "scheduled prefill pass",
                );
                self.finish_committed_prefill_settle(seq_id, "scheduled prefill pass");
                if let Some(rt) = self.paged.as_mut() {
                    return_mpp_workspace_to_runtime(rt, 0, run.mpp_workspace.take());
                }
                return Ok(ScheduledPrefillPass::Done(logits));
            }

            // Return the completed sub-slice's MPP workspace before initializing the next sub-slice
            // so `init_prefill_run` reuses it without reallocating + zero-filling.
            if let Some(rt) = self.paged.as_mut() {
                return_mpp_workspace_to_runtime(rt, 0, run.mpp_workspace.take());
            }

            // Advance to next internal sub-slice while preserving `unit_start`,
            // `unit_initial_conv`, and buffered `pending_subs` across sub-slices so any failure
            // (including Group 1 SWA `allocation_blocked`!) rolls the ENTIRE unit back to
            // `unit_start` cleanly with zero leaked tokens!
            let unit_start = run.unit_start;
            let unit_end = run.unit_end;
            let unit_initial_conv = run.unit_initial_conv.take();
            let pending_subs = std::mem::take(&mut run.pending_subs);
            let run_cache_salt = run.cache_salt;
            let run_reuse_cache = run.reuse_cache;
            let next_start = run.end;
            let next_end = if run_reuse_cache {
                let extra = self
                    .paged
                    .as_ref()
                    .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id));
                prefill_sub_boundaries_with_extra(next_start, unit_end, source.len(), bs, extra)[0]
            } else {
                unit_end
            };
            match self.init_prefill_run(
                seq_id,
                source,
                unit_start,
                unit_end,
                next_start,
                next_end,
                run_cache_salt,
                run_reuse_cache,
                next_end == source.len(),
                unit_initial_conv.clone(),
                pending_subs,
            ) {
                Ok(next_run) => run = next_run,
                Err(err) => {
                    self.rollback_prefill_unit(seq_id, unit_start, unit_initial_conv);
                    return Err(err);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn init_prefill_run(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        unit_start: usize,
        unit_end: usize,
        start: usize,
        end: usize,
        cache_salt: u64,
        reuse_cache: bool,
        compute_last_logits: bool,
        preserved_unit_conv: Option<Inkling2ShortConvState>,
        pending_subs: Vec<PendingPrefillSubSlice>,
    ) -> Result<Inkling2PrefillRun> {
        let chunk = &source[start..end];
        let rows = u32::try_from(chunk.len())
            .map_err(|_| Error::from_reason("Inkling2 prefill slice length overflows u32"))?;
        let act_dtype = DType::BFloat16;

        // Proactively reclaim idle Group 1 (SWA) owners before recording tokens.
        self.ensure_swa_headroom_for_total(seq_id, u32::try_from(unit_end).unwrap_or(u32::MAX));

        let (first_pos, unit_initial_conv) = {
            let rt = self
                .paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Inkling2Inner: paged runtime missing"))?;
            let pos = rt
                .coordinator
                .request_token_count_all(seq_id)
                .map_err(Error::from_reason)?;
            if pos as usize != start {
                return Err(Error::from_reason(format!(
                    "Inkling2 prefill frontier mismatch: KV at {pos}, expected {start}"
                )));
            }
            let conv_snap = if start == unit_start {
                if unit_start == 0 {
                    let _ = rt.ensure_conv_state(seq_id, &self.config)?;
                    None
                } else {
                    Some(rt.ensure_conv_state(seq_id, &self.config)?.clone())
                }
            } else {
                let _ = rt.ensure_conv_state(seq_id, &self.config)?;
                preserved_unit_conv
            };
            rt.coordinator
                .record_tokens_all(seq_id, chunk)
                .map_err(Error::from_reason)?;
            (pos, conv_snap)
        };

        let build_res: Result<Inkling2PrefillRun> = (|| {
            let ids_i32: Vec<i32> = chunk.iter().map(|&id| id as i32).collect();
            let ids_arr = from_i32_cuda_pooled_guard(
                &ids_i32,
                &[rows as i64],
                false,
                "inkling2_prefill_ids",
            )?;
            let partial = if act_dtype == DType::BFloat16
                && let Some(fused) = super::cuda_forward::try_embed_rmsnorm_cuda(
                    &self.embed_tokens,
                    &ids_arr,
                    &self.embed_norm,
                    self.config.rms_norm_eps as f32,
                )? {
                fused
            } else {
                let raw_emb = self.embed_tokens.forward(&ids_arr)?;
                apply_sublayer_rms_norm(
                    &raw_emb,
                    &self.embed_norm,
                    self.config.rms_norm_eps as f32,
                    act_dtype,
                )?
            };

            let use_mpp_prefill = rows > 1 && inkling2_paged_prefill_mpp_supported();
            let mpp_pass = if rows <= prefill_plan::INKLING2_VERIFY_ROWS {
                Pass::Verify
            } else {
                Pass::Prefill
            };
            let pages_per_split = device_pages_per_split();
            let int8_q_from = if self.activations == crate::transformer::Activations::Bf16 {
                None
            } else {
                device_int8_query_from()
            };

            let seq_q_lens = [(seq_id, rows)];
            let (group_metas, kv_dtype, block_size, mpp_workspace) = {
                let rt = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Inkling2Inner: paged runtime missing"))?;
                let num_groups = rt.coordinator.groups().len();
                let mut metas = Vec::with_capacity(num_groups);
                for gid in 0..num_groups {
                    let adapter = rt
                        .coordinator
                        .adapter_mut(gid)
                        .map_err(Error::from_reason)?;
                    let mut meta = build_group_attention_meta_for_mode(
                        adapter,
                        &seq_q_lens,
                        use_mpp_prefill,
                        false,
                        None,
                    )?;
                    if crate::engine::persistence::paged_kv_backend_available() {
                        meta.write_slot_mapping = Some(
                            adapter
                                .build_single_write_slot_mapping(seq_id, first_pos, rows, first_pos)
                                .map_err(Error::from_reason)?,
                        );
                    }
                    metas.push(meta);
                }
                let ws = if use_mpp_prefill {
                    let splits_needed = match mpp_pass {
                        Pass::Verify | Pass::VerifyTree => {
                            prefill_plan::inkling2_verify_most_splits(rows, device_gpu_cores())
                        }
                        Pass::Prefill => {
                            prefill_plan::splits(mpp_pass, rows, first_pos, pages_per_split)
                        }
                    };
                    // On CUDA, `splits == 1` writes directly to `out_attn` / `lse_out` without
                    // touching `workspace`, so a 1-float placeholder avoids allocating & zeroing
                    // 25–51 MiB per chunk.
                    let floats = if crate::accelerator::cuda_ops_available() && splits_needed == 1 {
                        1
                    } else {
                        prefill_plan::workspace_floats(
                            rows,
                            splits_needed,
                            self.config.num_attention_heads as u32,
                            self.config.head_dim as u32,
                        )
                    };
                    let cached = rt
                        .persistent_mpp_workspaces
                        .first_mut()
                        .and_then(Option::take);
                    Some(take_or_alloc_mpp_workspace(cached, floats)?)
                } else {
                    None
                };
                (
                    metas,
                    rt.coordinator.kv_dtype(),
                    rt.coordinator.block_size(),
                    ws,
                )
            };

            let positions: Vec<u32> = (0..rows).map(|i| first_pos + i).collect();
            let global_tau = global_log_scale_tau_for_positions(
                &positions,
                self.config.log_scaling_n_floor,
                self.config.log_scaling_alpha,
            )?;

            let tap_visits = if self.scheduled_dspark.seq_lanes.contains_key(&seq_id) {
                self.active_draft_tap_visits()
                    .map(|taps| taps.to_vec())
                    .unwrap_or_default()
            } else if reuse_cache && let Some(ref draft) = self.dflash2 {
                draft.config.target_layers.clone()
            } else {
                Vec::new()
            };

            Ok(Inkling2PrefillRun {
                unit_start,
                unit_end,
                start,
                end,
                first_pos,
                rows,
                compute_last_logits,
                cache_salt,
                reuse_cache,
                next_visit: 0,
                blocks: Vec::new(),
                partial,
                prelude_blocks: Vec::new(),
                prelude_partial: None,
                prelude_block_count: 0,
                current_cross_pass: None,
                group_metas,
                kv_dtype,
                block_size,
                mpp_workspace,
                global_tau,
                use_mpp_prefill,
                mpp_pass,
                pages_per_split,
                int8_q_from,
                unit_initial_conv,
                captured_taps: Vec::with_capacity(tap_visits.len()),
                tap_visits,
                pending_subs,
            })
        })();
        match build_res {
            Ok(run) => Ok(run),
            Err(err) => {
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt.coordinator.rollback_last_tokens_all(seq_id, rows);
                }
                Err(err)
            }
        }
    }

    /// True when `seq_id` carries multimodal image KV lineage (either recorded per-sequence or
    /// currently installed on `self` as the active sequence).
    pub(crate) fn seq_has_image_lineage(&self, seq_id: SeqId) -> bool {
        self.paged.as_ref().is_some_and(|rt| {
            rt.seq_image_lineage.contains_key(&seq_id)
                || (rt.active_seq == seq_id
                    && (self.cached_image_key.is_some()
                        || !rt.cached_paged_image_token_positions.is_empty()))
        })
    }

    /// Clear multimodal image lineage for `seq_id` (and the active owner fields when `seq_id`
    /// is the active sequence).
    pub(crate) fn clear_seq_image_lineage(&mut self, seq_id: SeqId) {
        let is_active = self.paged.as_ref().is_none_or(|rt| rt.active_seq == seq_id);
        if is_active {
            self.cached_image_key = None;
        }
        if let Some(rt) = self.paged.as_mut() {
            rt.seq_image_lineage.remove(&seq_id);
            if rt.active_seq == seq_id {
                rt.cached_paged_image_token_positions.clear();
            }
        }
    }

    /// Install or clear multimodal image lineage for `seq_id` (and the active owner fields when
    /// `seq_id` is the active sequence).
    pub(crate) fn set_seq_image_lineage(
        &mut self,
        seq_id: SeqId,
        image_lineage: Option<(u64, &[(u32, u64)])>,
    ) {
        match image_lineage {
            Some((key, positions)) => {
                let is_active = self.paged.as_ref().is_none_or(|rt| rt.active_seq == seq_id);
                if is_active {
                    self.cached_image_key = Some(key);
                }
                if let Some(rt) = self.paged.as_mut() {
                    let owned = positions.to_vec();
                    if rt.active_seq == seq_id {
                        rt.cached_paged_image_token_positions = owned.clone();
                    }
                    rt.seq_image_lineage.insert(seq_id, (key, owned));
                }
            }
            None => self.clear_seq_image_lineage(seq_id),
        }
    }

    /// Consume any staged multimodal images for the active turn, reusing any upfront pre-encoded
    /// embeddings and running ViT ONLY as a defensive fallback for images whose `IMAGE_PAD_ID`
    /// positions extend into the uncached suffix `[cached_prefix_len..)`, slicing any leading
    /// rows already covered by the cached prefix.
    ///
    /// Returns `Ok(None)` with zero ViT calls when no pending multimodal turn is active OR when
    /// every image is completely covered by `[0..cached_prefix_len)`.
    pub(crate) fn take_and_encode_pending_multimodal_suffix(
        &mut self,
        cached_prefix_len: usize,
    ) -> Result<Option<MxArray>> {
        let Some(mut pending) = self
            .paged
            .as_mut()
            .and_then(|rt| rt.pending_multimodal.take())
        else {
            return Ok(None);
        };
        let mut needed: Vec<PendingMultimodalImage> = pending
            .images
            .drain(..)
            .filter(|img| img.pad_end > cached_prefix_len)
            .collect();
        if needed.is_empty() {
            if let Some(last_end) = pending
                .image_token_positions
                .iter()
                .map(|&(pos, _)| pos as usize + 1)
                .max()
            {
                tracing::info!(
                    target: "mlx_core::inference",
                    event = "vlm_vision_tower_skip",
                    model = "inkling2",
                    cached_prefix_tokens = cached_prefix_len,
                    last_image_exclusive = last_end,
                    "skipping Inkling2 ViT because all image spans are covered by cached prefix"
                );
            }
            return Ok(None);
        }
        let mut emb_chunks = Vec::with_capacity(needed.len());
        for mut img in needed.drain(..) {
            let expected_rows = img.pad_end.saturating_sub(img.pad_start);
            let mut emb = if let Some(pre) = img.pre_encoded.take() {
                pre
            } else {
                let vision = self
                    .vision_encoder
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Inkling2 vision encoder is not loaded"))?;
                let (encoded, grid_rows, grid_cols) = vision.encode_image_bytes(&img.bytes)?;
                let actual_rows = grid_rows.saturating_mul(grid_cols);
                if actual_rows != expected_rows {
                    return Err(Error::from_reason(format!(
                        "Inkling2 vision: probed {expected_rows} tokens but ViT produced {actual_rows} ({grid_rows}x{grid_cols})"
                    )));
                }
                MxArray::eval_arrays_with_context(&[&encoded], "inkling2::vision::encode")?;
                encoded
            };
            let skip_rows = cached_prefix_len.saturating_sub(img.pad_start);
            if skip_rows > 0 {
                let d = emb.shape()?[1];
                emb = emb.slice(&[skip_rows as i64, 0], &[expected_rows as i64, d])?;
            }
            emb_chunks.push(emb);
        }
        if emb_chunks.len() == 1 {
            Ok(emb_chunks.pop())
        } else {
            let refs: Vec<&MxArray> = emb_chunks.iter().collect();
            Ok(Some(MxArray::concatenate_many(refs, Some(0))?))
        }
    }

    pub(crate) fn maybe_capture_rolling_checkpoint(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        end: usize,
        cache_salt: u64,
    ) -> Result<()> {
        let Some(conv) = self
            .paged
            .as_ref()
            .and_then(|rt| rt.conv_states.get(&seq_id).cloned())
        else {
            return Ok(());
        };
        self.maybe_capture_rolling_checkpoint_with_conv(seq_id, source, end, &conv, cache_salt)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn maybe_capture_rolling_checkpoint_with_conv(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        end: usize,
        conv: &Inkling2ShortConvState,
        cache_salt: u64,
    ) -> Result<()> {
        self.maybe_capture_rolling_checkpoint_with_conv_inner(seq_id, source, end, conv, cache_salt)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn maybe_capture_rolling_checkpoint_with_conv(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        end: usize,
        conv: &Inkling2ShortConvState,
        cache_salt: u64,
    ) -> Result<()> {
        self.maybe_capture_rolling_checkpoint_with_conv_inner(seq_id, source, end, conv, cache_salt)
    }

    fn maybe_capture_rolling_checkpoint_with_conv_inner(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        end: usize,
        conv: &Inkling2ShortConvState,
        cache_salt: u64,
    ) -> Result<()> {
        let now = self.governor_now();
        let governor = self
            .memory_registration
            .as_ref()
            .map(|g| (g.governor(), g.model_id()));
        let Some(rt) = self.paged.as_mut() else {
            return Ok(());
        };
        let bs = rt.coordinator.block_size().max(1);
        let Ok(end_u32) = u32::try_from(end) else {
            return Ok(());
        };
        let Ok(prompt_u32) = u32::try_from(source.len()) else {
            return Ok(());
        };
        if end_u32 == 0 || end_u32 >= prompt_u32 || !end_u32.is_multiple_of(bs) {
            return Ok(());
        }
        let junction = (prompt_u32.saturating_sub(1) / bs) * bs;
        let is_prompt_junction = junction > 0 && end_u32 == junction;
        let is_extra_head = rt
            .seq_extra_capture_boundaries
            .get(&seq_id)
            .is_some_and(|set| set.contains(&end_u32));
        let class = if is_extra_head || is_prompt_junction {
            StateClass::Ordinary
        } else if planned_rolling_checkpoints(prompt_u32, 0, bs).contains(&end_u32) {
            StateClass::Checkpoint
        } else {
            return Ok(());
        };
        let extra_keys = rt.seq_extra_keys(seq_id, source.len());
        // Promote long prompt junctions (`>= 2048` tokens, matching
        // `INKLING2_WRITE_BEHIND_MIN_TOKENS` and `qwen3_5/dflash2_turn.rs::resolve_turn_heads`)
        // to `is_head = true` whenever no explicit structural breakpoint exists strictly below
        // `junction`. This applies to both root prompts AND multi-turn continuation prompt
        // junctions: once a turn finishes and captures its turn-end state deeper (including
        // `<thinking>` tokens), the turn-end state becomes a child of this junction; marking
        // the junction `is_head = true` prevents `WriteBehind` from skipping it as `Unneeded`
        // and prevents `trim_ram_to_cap` Priority 2b from evicting it as "superseded", so
        // follow-up turns after restart (which strip `<thinking>` and match up to the prompt
        // junction) hit Turn N cleanly while short `< 2048`-token prompts and explicitly
        // breakpointed prompts remain unaffected.
        let is_fallback_prompt_head = if is_prompt_junction
            && !is_extra_head
            && (junction as usize) >= super::state_disk::INKLING2_WRITE_BEHIND_MIN_TOKENS
        {
            let has_extra_below_junction = rt
                .seq_extra_capture_boundaries
                .get(&seq_id)
                .is_some_and(|set| set.iter().any(|&b| b < junction));
            !has_extra_below_junction
        } else {
            false
        };
        let draft_win = rt
            .block_boundary_draft_window
            .get(&seq_id)
            .filter(|(wb, _)| *wb == end_u32)
            .map(|(_, w)| w);
        let is_ordinary = class == StateClass::Ordinary;
        let _ = rt
            .state_store
            .capture_boundary_with_window_and_options_and_extra_keys(
                &mut rt.coordinator,
                conv,
                seq_id,
                source,
                end_u32,
                &extra_keys,
                cache_salt,
                class,
                draft_win,
                governor,
                CaptureOptions {
                    keep_prev_checkpoint: is_ordinary,
                    enqueue_write_behind: is_ordinary,
                    is_head: is_extra_head || is_fallback_prompt_head,
                    allow_staging_wait: false,
                    now,
                },
            )?;
        Ok(())
    }

    pub(crate) fn maybe_capture_rolling_checkpoint_best_effort(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        end: usize,
        cache_salt: u64,
        context: &'static str,
    ) {
        if let Err(err) = self.maybe_capture_rolling_checkpoint(seq_id, source, end, cache_salt) {
            tracing::warn!(
                target: "mlx_core::inkling2::state_disk",
                seq_id,
                end,
                context,
                error = %err,
                "Inkling2 {context}: rolling checkpoint capture failed; continuing without caching boundary"
            );
        }
    }

    fn maybe_capture_rolling_checkpoint_with_conv_best_effort(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        end: usize,
        conv: &Inkling2ShortConvState,
        cache_salt: u64,
        context: &'static str,
    ) {
        if let Err(err) =
            self.maybe_capture_rolling_checkpoint_with_conv(seq_id, source, end, conv, cache_salt)
        {
            tracing::warn!(
                target: "mlx_core::inkling2::state_disk",
                seq_id,
                end,
                context,
                error = %err,
                "Inkling2 {context}: rolling checkpoint capture failed; continuing without caching boundary"
            );
        }
    }

    /// Best-effort rolling `StateClass::Checkpoint` capture during decode whenever `seq_id`
    /// crosses a multiple of `checkpoint_interval_tokens()` (4,096 rounded up to `block_size`).
    ///
    /// CRITICAL INVARIANT: must be called AFTER `record_block_boundary_conv*` (and any draft-window
    /// snapshot) and BEFORE `prune_sliding_all` / `settle_paged_step` so the exact SWA window
    /// ending at `boundary` is still live in Group 1.
    pub(crate) fn maybe_capture_decode_rolling_checkpoint_best_effort(
        &mut self,
        seq_id: SeqId,
        prev_pos: u32,
    ) {
        let Some((boundary, conv, cache_salt, tokens)) = self.paged.as_ref().and_then(|rt| {
            if !rt.seq_reuse_cache(seq_id) {
                return None;
            }
            let bs = rt.coordinator.block_size().max(1);
            let step = super::state_disk::checkpoint_interval_tokens().next_multiple_of(bs);
            if step == 0 {
                return None;
            }
            let (boundary, conv) = rt.current_block_boundary_conv(seq_id)?;
            if boundary == 0 || !boundary.is_multiple_of(step) || prev_pos >= boundary {
                return None;
            }
            let tokens = rt
                .coordinator
                .full_adapter()
                .request_tokens_for(seq_id)
                .filter(|t| t.len() >= boundary as usize)?
                .to_vec();
            let cache_salt = rt.seq_cache_salt.get(&seq_id).copied().unwrap_or(0);
            Some((boundary, conv, cache_salt, tokens))
        }) else {
            return;
        };
        let now = self.governor_now();
        let governor = self
            .memory_registration
            .as_ref()
            .map(|g| (g.governor(), g.model_id()));
        let Some(rt) = self.paged.as_mut() else {
            return;
        };
        let extra_keys = rt.seq_extra_keys(seq_id, tokens.len());
        let draft_win = rt
            .block_boundary_draft_window
            .get(&seq_id)
            .filter(|(wb, _)| *wb == boundary)
            .map(|(_, w)| w);
        if let Err(err) = rt
            .state_store
            .capture_boundary_with_window_and_options_and_extra_keys(
                &mut rt.coordinator,
                &conv,
                seq_id,
                &tokens,
                boundary,
                &extra_keys,
                cache_salt,
                StateClass::Checkpoint,
                draft_win,
                governor,
                CaptureOptions {
                    keep_prev_checkpoint: true,
                    now,
                    ..CaptureOptions::default()
                },
            )
        {
            tracing::warn!(
                target: "mlx_core::inkling2::state_disk",
                seq_id,
                boundary,
                error = %err,
                "Inkling2 decode: rolling checkpoint capture failed; continuing without caching boundary"
            );
        }
    }

    /// Compute final output AttnRes -> `output_norm` -> optional `lm_head` + softcap.
    ///
    /// When `capture_final_norm` is true (for DSpark tap `visit == 48`), computes `normed_out`
    /// over all `t` rows (`[t, D]` BF16) and returns it as the second tuple element, then slices
    /// only the last row `[t-1..t, D]` for `lm_head` when `last_only && t > 1` so we never
    /// allocate `[2048, 201024]` logits during prefill!
    #[allow(clippy::too_many_arguments)]
    fn compute_final_norm_and_logits(
        &self,
        blocks: &[MxArray],
        partial: &MxArray,
        t: usize,
        last_only: bool,
        capture_final_norm: bool,
        compute_logits: bool,
        logits_output: LogitsOutput,
        act_dtype: DType,
    ) -> Result<(Option<MxArray>, Option<MxArray>)> {
        if !compute_logits && !capture_final_norm {
            return Ok((None, None));
        }
        let d = self.config.hidden_size as i64;
        let eps = self.config.rms_norm_eps as f32;
        let slice_before_norm = !capture_final_norm && last_only && t > 1;

        let (norm_rows, normed_out): (i64, MxArray) = if slice_before_norm {
            let last = (t - 1) as i64;
            let mut sliced = Vec::with_capacity(blocks.len() + 1);
            for b in blocks {
                sliced.push(b.slice(&[last, 0], &[t as i64, d])?);
            }
            sliced.push(partial.slice(&[last, 0], &[t as i64, d])?);
            let refs: Vec<&MxArray> = sliced.iter().collect();
            let normed = inkling2_block_attn_res(
                &refs,
                None,
                &self.output_res_query,
                Some(&self.output_norm),
                ATTN_RES_EPS,
                eps,
                true,
                act_dtype,
            )?;
            (1, normed)
        } else {
            let mut refs: Vec<&MxArray> = Vec::with_capacity(blocks.len() + 1);
            for b in blocks {
                refs.push(b);
            }
            refs.push(partial);
            let normed = inkling2_block_attn_res(
                &refs,
                None,
                &self.output_res_query,
                Some(&self.output_norm),
                ATTN_RES_EPS,
                eps,
                true,
                act_dtype,
            )?;
            (t as i64, normed)
        };
        let captured_norm = capture_final_norm.then(|| normed_out.clone());

        if !compute_logits {
            return Ok((None, captured_norm));
        }

        let lm_in = if !slice_before_norm && last_only && t > 1 {
            let last = (t - 1) as i64;
            normed_out.slice(&[last, 0], &[t as i64, d])?
        } else {
            normed_out
        };
        let _ = norm_rows;

        // Fast fused single-pass Symmetric Q8_0 `lm_head` (F16 scales, zero biases, 128-bit uint4):
        // - GreedyArgmax: zero `[M, V]` DRAM write, 1 DRAM pass of 490 MB, 0-ULP batch-size invariant!
        // - FullSoftcap: single-pass FP32 + softcap directly for `0..out_cols` (exact match to GreedyArgmax!).
        let unpadded = self.config.effective_unpadded_vocab_size();
        let cap = self.config.final_logit_softcapping as f32;
        #[cfg(target_os = "macos")]
        if let crate::models::quantized_linear::LinearProj::Quantized(ref ql) = self.lm_head
            && ql.is_symmetric_q8()
            && lm_in.dtype()? == DType::BFloat16
            && super::kernels::metal_is_available()
            && lm_in.ndim()? == 2
        {
            let m = lm_in.shape_at(0)?;
            let k = lm_in.shape_at(1)?;
            if (1..=32).contains(&m) && k > 0 && k % 32 == 0 {
                let w = ql.get_weight();
                let sc = ql.get_scales();
                let vocab_cols = w.shape_at(0)? as usize;
                let out_cols = unpadded.min(vocab_cols);
                let out = match logits_output {
                    LogitsOutput::GreedyArgmax => {
                        super::kernels::inkling2_lm_head_q8_softcap_argmax(
                            &lm_in, w, sc, out_cols, cap,
                        )?
                    }
                    LogitsOutput::FullSoftcap => super::kernels::inkling2_lm_head_q8_bf16(
                        &lm_in,
                        w,
                        sc,
                        out_cols,
                        cap,
                        DType::Float32,
                    )?,
                };
                return Ok((Some(out), captured_norm));
            }
        }
        // Fast fused single-pass BF16 `lm_head` + softcap + argmax (ZERO [M, V] DRAM write,
        // 1 DRAM pass of 926 MB for M <= 16 instead of 2+ passes in MLX `gemv_wide`, 0-ULP
        // batch-size invariant across M in 1..=32!).
        #[cfg(target_os = "macos")]
        if let crate::models::quantized_linear::LinearProj::Standard(ref lin) = self.lm_head
            && lin.bias_ref().is_none()
            && lm_in.dtype()? == DType::BFloat16
            && super::kernels::metal_is_available()
            && lm_in.ndim()? == 2
        {
            let m = lm_in.shape_at(0)?;
            let k = lm_in.shape_at(1)?;
            let w = lin.weight_ref();
            if (1..=32).contains(&m) && k > 0 && k % 4 == 0 && w.dtype()? == DType::BFloat16 {
                let vocab_cols = w.shape_at(0)? as usize;
                let out_cols = unpadded.min(vocab_cols);
                let out = match logits_output {
                    LogitsOutput::GreedyArgmax => {
                        super::kernels::inkling2_bf16_lm_head_softcap_argmax(
                            &lm_in, w, out_cols, cap,
                        )?
                    }
                    LogitsOutput::FullSoftcap => {
                        let w_sliced;
                        let w_unpadded: &MxArray = if out_cols < vocab_cols {
                            if let Some(ref cached) = self.lm_head_bf16_unpadded
                                && cached.shape_at(0)? as usize == out_cols
                                && cached.shape_at(1)? == k
                                && cached.dtype()? == DType::BFloat16
                            {
                                cached
                            } else {
                                w_sliced = w.slice_axis(0, 0, out_cols as i64)?;
                                &w_sliced
                            }
                        } else {
                            w
                        };
                        let logits_bf16 = super::kernels::inkling2_bf16_linear(&lm_in, w_unpadded)?;
                        inkling2_lm_head_softcap(&logits_bf16, None, out_cols, cap, false)?
                    }
                };
                return Ok((Some(out), captured_norm));
            }
        }

        // Fast CUDA single-pass LM head + unpadded vocab slice + softcap (or zero-DRAM argmax)
        // for M <= 32 (SymQ8 / AffineQ8 / dense BF16); returns `Ok(None)` cleanly on M > 32 or
        // off-contract shapes/quant formats so we fall through to `forward_logits_keep_f32`.
        if crate::kernels::inkling2::sm80_available()
            && lm_in.dtype()? == DType::BFloat16
            && lm_in.ndim()? == 2
        {
            let m = lm_in.shape_at(0)?;
            if (1..=32).contains(&m) {
                let out_mode = match logits_output {
                    LogitsOutput::FullSoftcap => crate::kernels::inkling2::LmHeadOutMode::LogitsF32,
                    LogitsOutput::GreedyArgmax => {
                        crate::kernels::inkling2::LmHeadOutMode::GreedyArgmax
                    }
                };
                let fast = match &self.lm_head {
                    crate::models::quantized_linear::LinearProj::Quantized(ql)
                        if ql.grouped_moe_plain_projection()
                            && ql.mode() == crate::models::quantized_linear::DEFAULT_QUANT_MODE
                            && ql.bits() == 8
                            && ql.group_size() == 32 =>
                    {
                        let vocab_cols = ql.get_weight().shape_at(0)? as usize;
                        let out_cols = unpadded.min(vocab_cols);
                        let biases = if ql.is_symmetric_q8() {
                            Some(None)
                        } else {
                            ql.get_biases().map(Some)
                        };
                        if let (Some(biases), Ok(unpadded_i32)) = (biases, i32::try_from(out_cols))
                        {
                            crate::kernels::inkling2::lm_head_softcap_cuda(
                                &lm_in,
                                ql.get_weight(),
                                Some(ql.get_scales()),
                                biases,
                                unpadded_i32,
                                cap,
                                out_mode,
                            )?
                        } else {
                            None
                        }
                    }
                    crate::models::quantized_linear::LinearProj::Standard(lin)
                        if lin.get_bias().is_none()
                            && lin.get_weight().dtype()? == DType::BFloat16 =>
                    {
                        let w = lin.get_weight();
                        let vocab_cols = w.shape_at(0)? as usize;
                        let out_cols = unpadded.min(vocab_cols);
                        if let Ok(unpadded_i32) = i32::try_from(out_cols) {
                            crate::kernels::inkling2::lm_head_softcap_cuda(
                                &lm_in,
                                &w,
                                None,
                                None,
                                unpadded_i32,
                                cap,
                                out_mode,
                            )?
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(out) = fast {
                    return Ok((Some(out), captured_norm));
                }
            }
        }

        // Keep FP32 logits directly when `lm_head` already outputs FP32, then fuse vocab slice +
        // `30.0 * tanh(x / 30.0)` softcap in 1 GPU dispatch!
        let logits_full = self.lm_head.forward_logits_keep_f32(&lm_in)?;
        let vocab_cols = logits_full.shape_at(1)? as usize;
        let out_cols = unpadded.min(vocab_cols);
        let out = match logits_output {
            LogitsOutput::FullSoftcap => {
                inkling2_lm_head_softcap(&logits_full, None, out_cols, cap, false)?
            }
            LogitsOutput::GreedyArgmax => {
                if crate::engine::persistence::paged_kv_backend_available() {
                    inkling2_lm_head_softcap_argmax(&logits_full, None, out_cols, cap, false)?
                } else {
                    inkling2_lm_head_softcap(&logits_full, None, out_cols, cap, false)?
                        .argmax(-1, Some(false))?
                }
            }
        };
        Ok((Some(out), captured_norm))
    }

    /// Run chunked in-place paged prefill (up to `prefill_chunk_size = 2048` rows/chunk) for
    /// `seq_id`, pruning expired SWA blocks after every chunk.
    ///
    /// Returns `(last_token_logits [1, unpadded_vocab_size], total_swa_blocks_pruned)`.
    pub fn paged_prefill_sequence(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
    ) -> Result<(MxArray, u32)> {
        self.paged_prefill_sequence_with_taps(seq_id, tokens, image_embeddings, &[], None)
    }

    /// Chunked in-place paged prefill with optional target hidden state tap capture (`[5, 23, 41, 48]`)
    /// delivered per chunk to `dspark_ctx` (used by Bundled DSpark speculative decoding).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_prefill_sequence_with_taps(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
        tap_visit_indices: &[usize],
        dspark_ctx: Option<&mut Inkling2DsparkContext>,
    ) -> Result<(MxArray, u32)> {
        self.paged_prefill_sequence_with_taps_and_prefix(
            seq_id,
            tokens,
            image_embeddings,
            tap_visit_indices,
            None,
            dspark_ctx,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_prefill_sequence_with_taps(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
        tap_visit_indices: &[usize],
        dspark_ctx: Option<&mut Inkling2DsparkContext>,
    ) -> Result<(MxArray, u32)> {
        self.paged_prefill_sequence_with_taps_and_prefix(
            seq_id,
            tokens,
            image_embeddings,
            tap_visit_indices,
            None,
            dspark_ctx,
        )
    }

    /// Chunked in-place paged prefill with optional target hidden state taps AND optional
    /// [`Inkling2PrefixState`] boundary splitting / durable `StateStore` checkpoint & structural
    /// prompt-head publication (mirroring `paged_prefill_dflash2_with_taps` for exclusive AR and
    /// exclusive DSpark paths).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_prefill_sequence_with_taps_and_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
        tap_visit_indices: &[usize],
        capture_prefix: Option<&Inkling2PrefixState>,
        dspark_ctx: Option<&mut Inkling2DsparkContext>,
    ) -> Result<(MxArray, u32)> {
        self.paged_prefill_sequence_with_taps_and_prefix_inner(
            seq_id,
            tokens,
            image_embeddings,
            tap_visit_indices,
            capture_prefix,
            dspark_ctx,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_prefill_sequence_with_taps_and_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
        tap_visit_indices: &[usize],
        capture_prefix: Option<&Inkling2PrefixState>,
        dspark_ctx: Option<&mut Inkling2DsparkContext>,
    ) -> Result<(MxArray, u32)> {
        self.paged_prefill_sequence_with_taps_and_prefix_inner(
            seq_id,
            tokens,
            image_embeddings,
            tap_visit_indices,
            capture_prefix,
            dspark_ctx,
        )
    }

    fn paged_prefill_sequence_with_taps_and_prefix_inner(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        image_embeddings: Option<&MxArray>,
        tap_visit_indices: &[usize],
        capture_prefix: Option<&Inkling2PrefixState>,
        mut dspark_ctx: Option<&mut Inkling2DsparkContext>,
    ) -> Result<(MxArray, u32)> {
        if tokens.is_empty() {
            return Err(Error::from_reason(
                "Inkling2Model::paged_prefill_sequence: empty tokens",
            ));
        }
        // Disable CUDA Graph capture across multi-row paged prefill chunks (avoids
        // 48x/chunk `encoder.commit()` graph breaks & dynamic-shape capture churn);
        // re-enabled automatically on drop before decode / verify runs.
        let _graphs_guard =
            (tokens.len() > 1).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let (chunk_limit, bs, existing) = {
            let rt = self.paged.as_ref().ok_or_else(|| {
                Error::from_reason("Inkling2Model: paged runtime not initialized")
            })?;
            let existing = rt.coordinator.request_token_count_all(seq_id).unwrap_or(0);
            let added = u32::try_from(tokens.len())
                .map_err(|_| Error::from_reason("Inkling2 prompt length overflows u32"))?;
            let final_total = existing
                .checked_add(added)
                .ok_or_else(|| Error::from_reason("Inkling2 prompt total length overflows u32"))?;
            if !rt.coordinator.can_fit_logical_tokens(final_total) {
                let capacity = rt.coordinator.max_capacity_tokens();
                return Err(Error::from_reason(format!(
                    "context_length_exceeded: requested {final_total} tokens, \
                     paged cache capacity is {capacity} tokens"
                )));
            }
            (
                rt.prefill_chunk_size,
                rt.coordinator.block_size().max(1),
                existing,
            )
        };

        // Validate total IMAGE_PAD count up front if image embeddings are supplied.
        let mut img_cursor = 0usize;
        if let Some(img_emb) = image_embeddings {
            let total_pads = tokens.iter().filter(|&&tok| tok == IMAGE_PAD_ID).count();
            let img_rows = img_emb.shape()?[0] as usize;
            if total_pads != img_rows {
                return Err(Error::from_reason(format!(
                    "Inkling2Model::paged_prefill_sequence: prompt has {total_pads} IMAGE_PAD tokens \
                     but image_embeddings has {img_rows} rows"
                )));
            }
        }

        let capture_prefix = capture_prefix.filter(|prefix| {
            prefix.reuse_cache
                && existing as usize == prefix.effective_cached_prefix_len
                && existing as usize + tokens.len() <= prefix.full_tokens.len()
        });
        let extra_boundaries = capture_prefix.and_then(|_| {
            self.paged
                .as_ref()
                .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq_id))
                .cloned()
        });

        let allow_draft_window = self
            .paged
            .as_ref()
            .is_some_and(|rt| rt.seq_reuse_cache(seq_id));
        let dflash2_ar_taps: Vec<usize> = if tap_visit_indices.is_empty()
            && allow_draft_window
            && let Some(ref draft) = self.dflash2
        {
            draft.config.target_layers.clone()
        } else {
            Vec::new()
        };
        let effective_tap_visits: &[usize] = if !tap_visit_indices.is_empty() {
            tap_visit_indices
        } else {
            &dflash2_ar_taps
        };

        let total_len = tokens.len();
        let abs_base = capture_prefix.map_or(existing as usize, |p| p.effective_cached_prefix_len);
        let full_prompt_len = capture_prefix.map_or(abs_base + total_len, |p| p.full_tokens.len());
        let capture_context = if tap_visit_indices.is_empty() {
            "AR prefill"
        } else {
            "DSpark prefill"
        };
        let can_fold_junction = crate::accelerator::cuda_ops_available()
            && capture_prefix.is_some()
            && self.config.sconv_kernel_size == 4
            && effective_tap_visits.is_empty()
            && self.dflash2.is_none()
            && self.dspark.is_none()
            && extra_boundaries.as_ref().is_none_or(|e| e.is_empty());
        let mut offset = 0usize;
        let mut total_pruned = 0u32;
        let mut final_logits = None;

        while offset < total_len {
            let chunk_end = (offset + chunk_limit).min(total_len);
            let abs_chunk_start = abs_base + offset;
            let abs_chunk_end = abs_base + chunk_end;
            let mut subs = if capture_prefix.is_some() {
                prefill_sub_boundaries_with_extra(
                    abs_chunk_start,
                    abs_chunk_end,
                    full_prompt_len,
                    bs,
                    extra_boundaries.as_ref(),
                )
            } else {
                vec![abs_chunk_end]
            };
            // On CUDA without draft taps or extra breakpoints, fold the final
            // `[prev..junction)` + `[junction..prompt_len)` tail split into ONE pass with
            // single-pass mid-chunk 3-row ShortConv capture (saves 48 cold MoE visits!).
            let mut folded_mid_junction: Option<usize> = None;
            if can_fold_junction && subs.len() >= 2 {
                let last = subs[subs.len() - 1];
                let prev = subs[subs.len() - 2];
                let prev_start = if subs.len() >= 3 {
                    subs[subs.len() - 3]
                } else {
                    abs_chunk_start
                };
                let bs_usize = bs as usize;
                let junction = (full_prompt_len.saturating_sub(1) / bs_usize) * bs_usize;
                if last == full_prompt_len
                    && prev == junction
                    && junction > prev_start
                    && junction < full_prompt_len
                    && last - prev_start <= chunk_limit
                {
                    subs.remove(subs.len() - 2);
                    folded_mid_junction = Some(junction);
                }
            }
            let mut abs_sub_start = abs_chunk_start;

            for abs_sub_end in subs {
                if self
                    .turn_cancel
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Relaxed))
                {
                    return Err(Error::from_reason("prefill cancelled"));
                }
                let sub_start = abs_sub_start - abs_base;
                let sub_end = abs_sub_end - abs_base;
                let chunk = &tokens[sub_start..sub_end];
                let is_final_chunk = sub_end == total_len;
                let mid_junction =
                    folded_mid_junction.filter(|&j| j > abs_sub_start && j < abs_sub_end);
                let mid_cap_off = mid_junction.map(|j| j - abs_sub_start);

                // Slice image embeddings belonging to this sub-chunk (if any).
                let chunk_img = if let Some(img_emb) = image_embeddings {
                    let pad_count = chunk.iter().filter(|&&tok| tok == IMAGE_PAD_ID).count();
                    if pad_count > 0 {
                        let d = img_emb.shape()?[1];
                        let slice = img_emb.slice(
                            &[img_cursor as i64, 0],
                            &[(img_cursor + pad_count) as i64, d],
                        )?;
                        img_cursor += pad_count;
                        Some(slice)
                    } else {
                        None
                    }
                } else {
                    None
                };

                // Current sequence cursor BEFORE recording this sub-chunk.
                let (first_pos, pre_chunk_conv) = {
                    let rt = self.paged.as_mut().ok_or_else(|| {
                        Error::from_reason("Inkling2Model: paged runtime missing")
                    })?;
                    let pos = rt
                        .coordinator
                        .request_token_count_all(seq_id)
                        .map_err(Error::from_reason)?;
                    let conv = if pos == 0 {
                        let _ = rt.ensure_conv_state(seq_id, &self.config)?;
                        None
                    } else {
                        Some(rt.ensure_conv_state(seq_id, &self.config)?.clone())
                    };
                    (pos, conv)
                };
                self.record_tokens_all_exclusive(seq_id, chunk)
                    .map_err(Error::from_reason)?;

                let chunk_res = self.forward_paged_single_chunk_with_taps_and_mid_conv(
                    seq_id,
                    chunk,
                    chunk_img.as_ref(),
                    first_pos,
                    /* compute_last_logits */ is_final_chunk,
                    effective_tap_visits,
                    mid_cap_off,
                );
                let (logits_opt, taps, mid_conv_opt) = match chunk_res {
                    Ok(out) => out,
                    Err(err) => {
                        self.rollback_prefill_unit(seq_id, first_pos as usize, pre_chunk_conv);
                        return Err(err);
                    }
                };

                // Capture the folded `junction` boundary BEFORE `settle_paged_step` prunes SWA
                // blocks past `junction` (all KV blocks `0..junction/bs` are live and untouched
                // by `[junction..prompt_len)` because `junction` is block-aligned!).
                if let (Some(j_abs), Some(mid_conv)) = (mid_junction, mid_conv_opt) {
                    if let Some(rt) = self.paged.as_mut() {
                        rt.coordinator
                            .eval_pending_pool_writes_all()
                            .map_err(Error::from_reason)?;
                    }
                    if let Ok(j_u32) = u32::try_from(j_abs) {
                        if let Some(rt) = self.paged.as_mut() {
                            rt.push_block_boundary_conv(seq_id, j_u32, mid_conv.clone());
                        }
                        if let Some(prefix) = capture_prefix
                            && j_abs <= prefix.full_tokens.len()
                        {
                            self.maybe_capture_rolling_checkpoint_with_conv_best_effort(
                                seq_id,
                                &prefix.full_tokens,
                                j_abs,
                                &mid_conv,
                                prefix.cache_salt,
                                capture_context,
                            );
                        }
                    }
                }

                // Materialize pending pool writes + ShortConv state and prune expired SWA blocks
                // before launching the next sub-chunk (keeps SWA pool usage bounded to O(window + chunk)).
                let pruned = self.settle_paged_step(seq_id)?;
                total_pruned = total_pruned.saturating_add(pruned);
                if !tap_visit_indices.is_empty()
                    && let Some(ref draft) = self.dspark
                    && let Some(ctx) = dspark_ctx.as_deref_mut()
                {
                    ctx.append_taps(draft, &taps, chunk.len())?;
                } else if allow_draft_window && !dflash2_ar_taps.is_empty() && !taps.is_empty() {
                    self.record_taps_to_draft_window_best_effort(
                        seq_id,
                        first_pos,
                        &taps,
                        chunk.len(),
                        "AR prefill",
                    );
                }
                if let Ok(pos_after) = u32::try_from(first_pos as usize + chunk.len()) {
                    if let Some(rt) = self.paged.as_mut() {
                        rt.record_block_boundary_conv(seq_id, pos_after);
                    }
                    if let Some(prefix) = capture_prefix
                        && pos_after as usize <= prefix.full_tokens.len()
                    {
                        self.maybe_capture_rolling_checkpoint_best_effort(
                            seq_id,
                            &prefix.full_tokens,
                            pos_after as usize,
                            prefix.cache_salt,
                            capture_context,
                        );
                    }
                }

                if is_final_chunk {
                    final_logits = logits_opt;
                } else if abs_sub_end == abs_chunk_end {
                    let mut flush_arrays: Vec<&MxArray> = Vec::new();
                    if let Some(ctx) = dspark_ctx.as_deref() {
                        ctx.collect_arrays(&mut flush_arrays);
                    }
                    if let Some(dw) = self
                        .paged
                        .as_ref()
                        .and_then(|rt| rt.draft_windows.get(&seq_id))
                    {
                        dw.collect_arrays(&mut flush_arrays);
                    }
                    flush_arrays.retain(|arr| !arr.is_available());
                    if !flush_arrays.is_empty() {
                        MxArray::flush_graph_barrier_with_context(
                            &flush_arrays,
                            "inkling2_prefill_chunk",
                        )?;
                    }
                    // Soft-trim excess cached buffers between chunks using
                    // backend-aware 2x hysteresis bounds (avoids WDDM trim
                    // stalls on unified-memory CUDA and preserves warm Metal
                    // freelists while keeping discrete GPUs bounded).
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                }
                abs_sub_start = abs_sub_end;
            }
            offset = chunk_end;
        }

        let logits = final_logits.ok_or_else(|| {
            Error::from_reason("Inkling2Model::paged_prefill_sequence produced no logits")
        })?;
        Ok((logits, total_pruned))
    }

    /// Run one single-sequence paged decode step (`[1, 1]`) for `seq_id`.
    /// Records `token_id` atomically across both KV groups and returns `[1, unpadded_vocab_size]`
    /// FP32 softcapped logits.
    pub fn paged_decode_step(&mut self, seq_id: SeqId, token_id: u32) -> Result<MxArray> {
        self.paged_decode_step_inner(seq_id, token_id, LogitsOutput::FullSoftcap, true)
    }

    /// Greedy variant of [`Self::paged_decode_step`]: fuses `lm_head_softcap_argmax` directly
    /// (zero `[1, V]` FP32 logits DRAM write). Returns `[1]` Int32 argmax token ID.
    pub fn paged_decode_step_greedy(&mut self, seq_id: SeqId, token_id: u32) -> Result<MxArray> {
        self.paged_decode_step_inner(seq_id, token_id, LogitsOutput::GreedyArgmax, false)
    }

    fn paged_decode_step_with_taps(
        &mut self,
        seq_id: SeqId,
        token_id: u32,
        logits_output: LogitsOutput,
        save_prev_snapshot: bool,
        tap_visits: &[usize],
    ) -> Result<(MxArray, u32, Vec<MxArray>)> {
        let (first_pos, capture_prev) = {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Inkling2Model: paged runtime not initialized")
            })?;
            rt.ensure_conv_state(seq_id, &self.config)?;
            let pos = rt
                .coordinator
                .request_token_count_all(seq_id)
                .map_err(Error::from_reason)?;
            // Drop any stale prior snapshot so reconciliation never sees an older position.
            // `forward_paged_wave_inner` stages new ShortConv states atomically without mutating
            // `rt.conv_states`, and on success moves the replaced pre-wave state into
            // `rt.prev_conv_snapshots` in O(1) when early-stop reconciliation may read it
            // (`save_prev_snapshot && reuse_cache`).
            rt.prev_conv_snapshots.remove(&seq_id);
            let capture = save_prev_snapshot && rt.seq_reuse_cache(seq_id);
            (pos, capture)
        };
        self.record_tokens_all_exclusive(seq_id, &[token_id])
            .map_err(Error::from_reason)?;
        let chunk = [token_id];
        let positions = [first_pos];
        let cu_seqlens_q = [0usize, 1];
        let seq_ids = [seq_id];
        let seq_q_lens = [(seq_id, 1u32)];
        let conv_rollback = if capture_prev {
            WaveConvRollback::CaptureSinglePrevSnapshot { seq_id, first_pos }
        } else {
            WaveConvRollback::Atomic
        };
        let forward_res = self.forward_paged_wave_inner(
            WaveTokenIds::Host(&chunk),
            None,
            &seq_ids,
            &positions,
            &cu_seqlens_q,
            &seq_q_lens,
            PagedWaveMode::Single {
                seq_id,
                first_pos,
                floor: first_pos,
                rows: 1,
                use_mpp_prefill: false,
                mpp_pass: Pass::Verify,
                pages_per_split: device_pages_per_split(),
                int8_q_from: None,
            },
            /* compute_logits */ true,
            logits_output,
            /* last_only */ true,
            tap_visits,
            None,
            None,
            conv_rollback,
        );
        let (logits, taps) = match forward_res {
            Ok((Some(l), taps, _)) => (l, taps),
            Ok((None, _, _)) => {
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt.coordinator.eval_pending_pool_writes_all();
                    crate::array::synchronize();
                    let _ = rt.coordinator.rollback_last_tokens_all(seq_id, 1);
                }
                return Err(Error::from_reason(
                    "Inkling2Model::paged_decode_step produced no logits",
                ));
            }
            Err(err) => {
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt.coordinator.eval_pending_pool_writes_all();
                    crate::array::synchronize();
                    let _ = rt.coordinator.rollback_last_tokens_all(seq_id, 1);
                }
                return Err(err);
            }
        };
        if let Some(rt) = self.paged.as_mut() {
            rt.record_block_boundary_conv(seq_id, first_pos.saturating_add(1));
        }
        Ok((logits, first_pos, taps))
    }

    fn paged_decode_step_inner(
        &mut self,
        seq_id: SeqId,
        token_id: u32,
        logits_output: LogitsOutput,
        save_prev_snapshot: bool,
    ) -> Result<MxArray> {
        let allow_draft_window = self
            .paged
            .as_ref()
            .is_some_and(|rt| rt.seq_reuse_cache(seq_id));
        let tap_visits = if allow_draft_window && let Some(ref draft) = self.dflash2 {
            draft.config.target_layers.clone()
        } else {
            Vec::new()
        };
        let (logits, first_pos, taps) = self.paged_decode_step_with_taps(
            seq_id,
            token_id,
            logits_output,
            save_prev_snapshot,
            &tap_visits,
        )?;
        if allow_draft_window && !taps.is_empty() {
            self.record_taps_to_draft_window_best_effort(
                seq_id,
                first_pos,
                &taps,
                1,
                "AR single decode",
            );
        }
        self.maybe_capture_decode_rolling_checkpoint_best_effort(seq_id, first_pos);
        Ok(logits)
    }

    /// Run one uniform batched `[N, 1]` paged decode wave across `rows = [(seq_id, token_id)]`.
    ///
    /// Atomically checks admission and records one token per sequence across both Global & SWA
    /// groups (rolling back on error), updates each sequence's ShortConv state independently,
    /// and returns `[N, unpadded_vocab_size]` FP32 softcapped logits.
    pub fn paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.paged_decode_step_batched_inner(rows, LogitsOutput::FullSoftcap)
    }

    /// Greedy variant of [`Self::paged_decode_step_batched`]: fuses `lm_head_softcap_argmax`
    /// directly and returns `[N]` Int32 argmax token IDs.
    pub fn paged_decode_step_batched_greedy(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.paged_decode_step_batched_inner(rows, LogitsOutput::GreedyArgmax)
    }

    fn paged_decode_step_batched_inner(
        &mut self,
        rows: &[(SeqId, u32)],
        logits_output: LogitsOutput,
    ) -> Result<MxArray> {
        if rows.is_empty() {
            return Err(Error::from_reason(
                "Inkling2Model::paged_decode_step_batched requires at least one row",
            ));
        }
        if let &[(seq_id, token_id)] = rows {
            return self.paged_decode_step_inner(seq_id, token_id, logits_output, false);
        }

        // 1. Validate uniqueness, gather current positions, check admission across both groups,
        //    clear any stale pre-step snapshots (batched scheduled decode never runs
        //    `reconcile_paged_request_tokens`), and record atomically.
        let planned_rows = {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Inkling2Model: paged runtime not initialized")
            })?;
            let mut seen = HashSet::with_capacity(rows.len());
            let mut planned = Vec::with_capacity(rows.len());
            for &(seq_id, _) in rows {
                if !seen.insert(seq_id) {
                    return Err(Error::from_reason(format!(
                        "paged_decode_step_batched: duplicate sequence {seq_id}"
                    )));
                }
                rt.ensure_conv_state(seq_id, &self.config)?;
                let pos = rt
                    .coordinator
                    .request_token_count_all(seq_id)
                    .map_err(Error::from_reason)?;
                rt.prev_conv_snapshots.remove(&seq_id);
                planned.push((seq_id, pos));
            }
            let wave: Vec<(SeqId, u32)> = rows.iter().map(|&(seq_id, _)| (seq_id, 1)).collect();
            rt.coordinator
                .check_wave_fits_all(&wave)
                .map_err(|e| Error::from_reason(format!("Inkling2 batched record: {e}")))?;

            let mut recorded = Vec::with_capacity(rows.len());
            for &(seq_id, token_id) in rows {
                if let Err(error) = rt.coordinator.record_tokens_all(seq_id, &[token_id]) {
                    for &prev_seq in recorded.iter().rev() {
                        let _ = rt.coordinator.rollback_last_tokens_all(prev_seq, 1);
                    }
                    return Err(Error::from_reason(format!(
                        "Inkling2 batched record failed for seq {seq_id}: {error}"
                    )));
                }
                recorded.push(seq_id);
            }
            planned
        };

        let token_ids: Vec<u32> = rows.iter().map(|&(_, tok)| tok).collect();
        let seq_ids: Vec<SeqId> = planned_rows.iter().map(|&(sid, _)| sid).collect();
        let positions: Vec<u32> = planned_rows.iter().map(|&(_, pos)| pos).collect();
        let cu_seqlens_q: Vec<usize> = (0..=rows.len()).collect();
        let seq_q_lens: Vec<(SeqId, u32)> = seq_ids.iter().map(|&sid| (sid, 1)).collect();
        let any_reuse = self
            .paged
            .as_ref()
            .is_some_and(|rt| seq_ids.iter().any(|&sid| rt.seq_reuse_cache(sid)));
        let tap_visits = if any_reuse && let Some(ref draft) = self.dflash2 {
            draft.config.target_layers.clone()
        } else {
            Vec::new()
        };

        let (logits, taps) = match self.forward_paged_wave_inner(
            WaveTokenIds::Host(&token_ids),
            None,
            &seq_ids,
            &positions,
            &cu_seqlens_q,
            &seq_q_lens,
            PagedWaveMode::BatchedDecode {
                planned_rows: &planned_rows,
            },
            /* compute_logits */ true,
            logits_output,
            /* last_only */ false,
            &tap_visits,
            None,
            None,
            WaveConvRollback::Atomic,
        ) {
            Ok((Some(logits), taps, _)) => (logits, taps),
            Ok((None, _, _)) => {
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt.coordinator.eval_pending_pool_writes_all();
                    crate::array::synchronize();
                    for &(seq_id, _pos) in &planned_rows {
                        let _ = rt.coordinator.rollback_last_tokens_all(seq_id, 1);
                    }
                }
                return Err(Error::from_reason(
                    "Inkling2Model::paged_decode_step_batched produced no logits",
                ));
            }
            Err(err) => {
                if let Some(rt) = self.paged.as_mut() {
                    let _ = rt.coordinator.eval_pending_pool_writes_all();
                    crate::array::synchronize();
                    for &(seq_id, _pos) in &planned_rows {
                        let _ = rt.coordinator.rollback_last_tokens_all(seq_id, 1);
                    }
                }
                return Err(err);
            }
        };
        if let Some(rt) = self.paged.as_mut() {
            for &(seq_id, pos) in &planned_rows {
                rt.record_block_boundary_conv(seq_id, pos.saturating_add(1));
            }
        }
        self.record_batched_taps_to_draft_windows_best_effort(&planned_rows, &taps);
        for &(seq_id, prev_pos) in &planned_rows {
            self.maybe_capture_decode_rolling_checkpoint_best_effort(seq_id, prev_pos);
        }
        Ok(logits)
    }

    /// Run one multi-row varlen verify forward (`[N * K]` rows, for Phase 5 DSpark).
    #[allow(dead_code)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_verify_ragged(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tap_visit_indices: &[usize],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let (logits, taps, _tapes) = self.paged_verify_ragged_taped(rows, tap_visit_indices)?;
        Ok((logits, taps))
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_verify_ragged(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tap_visit_indices: &[usize],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let (logits, taps, _tapes) = self.paged_verify_ragged_taped(rows, tap_visit_indices)?;
        Ok((logits, taps))
    }

    /// Run one multi-row varlen verify forward (`[N * K]` rows) WITH per-sequence 48-visit
    /// [`Inkling2ShortConvTape`] rollback recording and exact `[5, 23, 41, 48]` target taps.
    ///
    /// For `1..=4` lanes of `<= 8` tokens each, stacks `[N * 8, 2304]` rows across every dense
    /// Q8_0 and NVFP4/Q8_0 MoE projection while running ShortConv + `inkling2_paged_prefill_attention`
    /// (`Pass::Verify`) per lane so every lane is bit-exact to solo execution!
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_verify_ragged_taped(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tap_visit_indices: &[usize],
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        self.paged_verify_ragged_taped_inner(
            rows,
            None,
            tap_visit_indices,
            LogitsOutput::FullSoftcap,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_verify_ragged_taped(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tap_visit_indices: &[usize],
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        self.paged_verify_ragged_taped_inner(
            rows,
            None,
            tap_visit_indices,
            LogitsOutput::FullSoftcap,
        )
    }

    /// Greedy variant of [`Self::paged_verify_ragged_taped`]: fuses `inkling2_lm_head_softcap_argmax`
    /// directly and returns `[T]` Int32 argmax token IDs (zero `[T, V]` FP32 logits DRAM write!).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_verify_ragged_taped_greedy(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tap_visit_indices: &[usize],
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        self.paged_verify_ragged_taped_inner(
            rows,
            None,
            tap_visit_indices,
            LogitsOutput::GreedyArgmax,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_verify_ragged_taped_greedy(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tap_visit_indices: &[usize],
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        self.paged_verify_ragged_taped_inner(
            rows,
            None,
            tap_visit_indices,
            LogitsOutput::GreedyArgmax,
        )
    }

    /// Speculative verify-tree variant of [`Self::paged_verify_ragged_taped`] /
    /// [`Self::paged_verify_ragged_taped_greedy`], supporting `M <= 16` tree rows with ancestor
    /// masks, tree-aware relative bias & ShortConv taps, and tree-depth Global `tau(anchor + depth)`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_verify_ragged_taped_tree(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tree: Option<Inkling2VerifyTreeInput<'_>>,
        tap_visit_indices: &[usize],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        self.paged_verify_ragged_taped_tree_inner(rows, tree, tap_visit_indices, greedy_argmax)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_verify_ragged_taped_tree(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tree: Option<Inkling2VerifyTreeInput<'_>>,
        tap_visit_indices: &[usize],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        self.paged_verify_ragged_taped_tree_inner(rows, tree, tap_visit_indices, greedy_argmax)
    }

    fn paged_verify_ragged_taped_tree_inner(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tree: Option<Inkling2VerifyTreeInput<'_>>,
        tap_visit_indices: &[usize],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        let logits_output = if greedy_argmax {
            LogitsOutput::GreedyArgmax
        } else {
            LogitsOutput::FullSoftcap
        };
        self.paged_verify_ragged_taped_inner(rows, tree, tap_visit_indices, logits_output)
    }

    fn paged_verify_ragged_taped_inner(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        tree: Option<Inkling2VerifyTreeInput<'_>>,
        tap_visit_indices: &[usize],
        logits_output: LogitsOutput,
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        if rows.is_empty() {
            return Err(Error::from_reason(
                "Inkling2Model::paged_verify_ragged_taped requires at least one row",
            ));
        }
        let mut token_ids = Vec::new();
        let mut ragged_rows = Vec::with_capacity(rows.len());
        for (row, tokens) in rows {
            if tokens.is_empty() || tokens.len() != row.query_len as usize {
                return Err(Error::from_reason(
                    "Inkling2Model::paged_verify_ragged_taped: row token length mismatch",
                ));
            }
            ragged_rows.push(*row);
            token_ids.extend_from_slice(tokens);
        }
        self.paged_verify_ragged_taped_wave(
            &ragged_rows,
            WaveTokenIds::Host(&token_ids),
            tree,
            tap_visit_indices,
            logits_output,
        )
    }

    /// Zero-sync device-resident ragged verify forward (`[sum(query_len)]` Int32 `verify_ids`).
    /// Feeds `verify_ids` directly to `embed_tokens.forward` without GPU->CPU materialization.
    /// When `greedy_argmax` is `true`, returns `[T]` Int32 argmax via `inkling2_lm_head_softcap_argmax`;
    /// otherwise returns `[T, unpadded_vocab]` FP32 softcapped logits.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn paged_verify_ragged_taped_device(
        &mut self,
        ragged_rows: &[PagedRaggedRow],
        verify_ids: &MxArray,
        tap_visit_indices: &[usize],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        self.paged_verify_ragged_taped_device_tree(
            ragged_rows,
            verify_ids,
            None,
            tap_visit_indices,
            greedy_argmax,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_verify_ragged_taped_device(
        &mut self,
        ragged_rows: &[PagedRaggedRow],
        verify_ids: &MxArray,
        tap_visit_indices: &[usize],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        self.paged_verify_ragged_taped_device_tree(
            ragged_rows,
            verify_ids,
            None,
            tap_visit_indices,
            greedy_argmax,
        )
    }

    /// Speculative verify-tree variant of [`Self::paged_verify_ragged_taped_device`].
    pub(crate) fn paged_verify_ragged_taped_device_tree(
        &mut self,
        ragged_rows: &[PagedRaggedRow],
        verify_ids: &MxArray,
        tree: Option<Inkling2VerifyTreeInput<'_>>,
        tap_visit_indices: &[usize],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        let total_len: usize = ragged_rows.iter().map(|r| r.query_len as usize).sum();
        let arr_len = verify_ids.size()? as usize;
        if total_len == 0 || arr_len != total_len {
            return Err(Error::from_reason(format!(
                "Inkling2Model::paged_verify_ragged_taped_device: verify_ids len {arr_len} != sum(query_len) {total_len}"
            )));
        }
        let logits_output = if greedy_argmax {
            LogitsOutput::GreedyArgmax
        } else {
            LogitsOutput::FullSoftcap
        };
        self.paged_verify_ragged_taped_wave(
            ragged_rows,
            WaveTokenIds::Device {
                ids: verify_ids,
                len: total_len,
            },
            tree,
            tap_visit_indices,
            logits_output,
        )
    }

    fn paged_verify_ragged_taped_wave(
        &mut self,
        ragged_rows: &[PagedRaggedRow],
        token_ids: WaveTokenIds<'_>,
        tree: Option<Inkling2VerifyTreeInput<'_>>,
        tap_visit_indices: &[usize],
        logits_output: LogitsOutput,
    ) -> Result<(MxArray, Vec<MxArray>, Vec<Inkling2ShortConvTape>)> {
        if ragged_rows.is_empty() {
            return Err(Error::from_reason(
                "Inkling2Model::paged_verify_ragged_taped requires at least one row",
            ));
        }
        if let Some(tree_in) = tree {
            if tree_in.depths.len() != token_ids.len() {
                return Err(Error::from_reason(format!(
                    "Inkling2Model::paged_verify_ragged_taped: tree depths len {} != tokens len {}",
                    tree_in.depths.len(),
                    token_ids.len()
                )));
            }
            if tree_in.tree_rows.dtype()? != DType::Uint32
                || tree_in.tree_rows.shape()?.as_ref() != [token_ids.len() as i64, 2]
            {
                return Err(Error::from_reason(format!(
                    "Inkling2Model::paged_verify_ragged_taped: tree_rows must be Uint32 [{}, 2]",
                    token_ids.len()
                )));
            }
        }
        let mut positions = Vec::with_capacity(token_ids.len());
        let mut seq_ids = Vec::with_capacity(ragged_rows.len());
        let mut seq_q_lens = Vec::with_capacity(ragged_rows.len());
        let mut cu_seqlens_q = Vec::with_capacity(ragged_rows.len() + 1);
        cu_seqlens_q.push(0usize);

        let total_rows = token_ids.len();
        if tree.is_some() && (ragged_rows.len() > 4 || total_rows > 32) {
            return Err(Error::from_reason(format!(
                "Inkling2Model::paged_verify_ragged_taped: tree wave exceeds limits (lanes={} max 4, total_rows={total_rows} max 32)",
                ragged_rows.len()
            )));
        }
        let mut seen = HashSet::with_capacity(ragged_rows.len());
        for row in ragged_rows {
            if !seen.insert(row.seq_id) {
                return Err(Error::from_reason(format!(
                    "Inkling2Model::paged_verify_ragged_taped: duplicate seq_id {}",
                    row.seq_id
                )));
            }
            if row.query_len == 0 {
                return Err(Error::from_reason(
                    "Inkling2Model::paged_verify_ragged_taped: empty query_len",
                ));
            }
            if tree.is_some() && row.query_len > prefill_plan::INKLING2_VERIFY_ROWS {
                return Err(Error::from_reason(format!(
                    "Inkling2Model::paged_verify_ragged_taped: tree query_len {} exceeds max {}",
                    row.query_len,
                    prefill_plan::INKLING2_VERIFY_ROWS
                )));
            }
            seq_ids.push(row.seq_id);
            seq_q_lens.push((row.seq_id, row.query_len));
            for offset in 0..row.query_len {
                let depth = match tree {
                    Some(tree_in) => u32::from(tree_in.depths[positions.len()]),
                    None => offset,
                };
                positions.push(
                    row.first_logical_position
                        .checked_add(depth)
                        .ok_or_else(|| Error::from_reason("verify position overflow"))?,
                );
            }
            cu_seqlens_q.push(positions.len());
        }
        if positions.len() != token_ids.len() {
            return Err(Error::from_reason(
                "Inkling2Model::paged_verify_ragged_taped: token length mismatch",
            ));
        }

        {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Inkling2Model: paged runtime not initialized")
            })?;
            for &sid in &seq_ids {
                rt.ensure_conv_state(sid, &self.config)?;
            }
        }

        // Enable per-lane MPP verify on long-context Global layers (`first_pos >= 2048`) where
        // split-K + Apple10 `q8q` win; on all 40 SWA layers (window 1024 <= 32 pages), `Auto`
        // uses MPP verify only for solo `N == 1` waves so `N = 2..4` waves route into ONE batched
        // varlen `inkling2_paged_attention_ex_tree` launch (0 slices, 0 concats, 0 SWA workspaces),
        // while `MLX_INKLING2_SWA_MPP_VERIFY=1` (`ForceLowCtx`) still honors explicit per-lane override.
        //
        // On CUDA SM80+, `Inkling2PagedAttentionCuda` runs a batched multi-lane Tensor Core
        // FlashAttention-2 kernel (`ink2_paged_prefill_tc_cuda<..., IS_VARLEN=true, HAS_TREE>`)
        // that shares K/V DRAM reads across all query rows x GQA-3 heads for every lane in ONE
        // launch (zero per-lane slices, zero concats, zero per-lane workspaces, 48 fewer Global
        // launches for L=4) for BOTH linear multi-lane waves (`N >= 2`, `query_len >= 4`), solo
        // Chain-32 (`N == 1`, `query_len in 17..=32`, `tree.is_none()`), and multi-lane VerifyTree
        // waves (`N in 2..=4`, `total_rows <= 32`, per-lane `query_len <= 16`, `tree.is_some()`).
        //
        // On Metal (and mixed-span waves), eligibility on Global layers is decided PER LANE
        // (`any` here triggers per-lane dispatch) so pairing a long-context lane with a
        // short-context peer never alters either lane's attention kernel or INT8-query arithmetic!
        let mpp_supported = inkling2_paged_prefill_mpp_supported();
        let swa_mode = swa_mpp_verify_mode();
        let cuda_batched_varlen_tc = crate::kernels::inkling2::sm80_available()
            && self.config.head_dim == 128
            && self.config.num_attention_heads == self.config.num_key_value_heads * 3
            && self
                .paged
                .as_ref()
                .is_some_and(|rt| rt.coordinator.block_size() == 32)
            && match tree {
                None => {
                    (ragged_rows.len() >= 2 && ragged_rows.iter().all(|r| r.query_len >= 4))
                        || (ragged_rows.len() == 1
                            && ragged_rows[0].query_len > prefill_plan::INKLING2_VERIFY_ROWS
                            && ragged_rows[0].query_len <= 32)
                }
                Some(_) => {
                    ragged_rows.len() >= 2
                        && ragged_rows.len() <= 4
                        && total_rows <= 32
                        && ragged_rows
                            .iter()
                            .all(|r| r.query_len <= prefill_plan::INKLING2_VERIFY_ROWS)
                }
            };
        let use_mpp_verify = !cuda_batched_varlen_tc
            && ragged_rows
                .iter()
                .any(|r| lane_uses_mpp_verify(r, mpp_supported));
        let use_swa_mpp_verify = (!cuda_batched_varlen_tc
            || swa_mode == SwaMppVerifyMode::ForceLowCtx)
            && wave_uses_swa_mpp_verify(ragged_rows, mpp_supported, swa_mode);
        let pages_per_split = device_pages_per_split();
        let int8_q_from = if self.activations == crate::transformer::Activations::Bf16 {
            None
        } else {
            device_int8_query_from()
        };

        let num_visits = self.config.num_layer_visits();
        let mut tapes: Vec<Inkling2ShortConvTape> = (0..seq_ids.len())
            .map(|_| Inkling2ShortConvTape::new(num_visits))
            .collect();

        let (logits_opt, taps, _) = self.forward_paged_wave_inner(
            token_ids,
            None,
            &seq_ids,
            &positions,
            &cu_seqlens_q,
            &seq_q_lens,
            PagedWaveMode::RaggedVerify {
                ragged_rows,
                use_mpp_verify,
                use_swa_mpp_verify,
                pages_per_split,
                int8_q_from,
                tree_rows: tree.map(|t| t.tree_rows),
            },
            /* compute_logits */ true,
            logits_output,
            /* last_only */ false,
            tap_visit_indices,
            Some(&mut tapes),
            None,
            WaveConvRollback::Atomic,
        )?;
        let logits = logits_opt
            .ok_or_else(|| Error::from_reason("paged_verify_ragged_taped produced no logits"))?;
        Ok((logits, taps, tapes))
    }

    /// Greedy autoregressive generation over the paged path (for parity verification & benchmarking).
    pub fn generate_greedy_paged(
        &mut self,
        prompt_ids: &[u32],
        image_embeddings: Option<&MxArray>,
        max_new_tokens: usize,
        stop_token_ids: &[u32],
    ) -> Result<(Vec<u32>, Inkling2PagedPerf)> {
        let seq_id = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Inkling2Model: paged runtime not initialized"))?
            .active_seq;
        self.reset_paged_sequence(seq_id)?;

        let t_prefill = Instant::now();
        let (prefill_logits, mut total_pruned) =
            self.paged_prefill_sequence(seq_id, prompt_ids, image_embeddings)?;
        let mut next_tok = prefill_logits.argmax(-1, Some(false))?.item_at_int32(0)? as u32;
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        let mut generated = Vec::with_capacity(max_new_tokens);
        let t_decode = Instant::now();
        let mut decode_steps = 0usize;
        for step in 0..max_new_tokens {
            generated.push(next_tok);
            if stop_token_ids.contains(&next_tok) || step + 1 == max_new_tokens {
                break;
            }
            let argmax = self.paged_decode_step_greedy(seq_id, next_tok)?;
            next_tok = argmax.item_at_int32(0)? as u32;
            let pruned = self.settle_paged_step(seq_id)?;
            total_pruned = total_pruned.saturating_add(pruned);
            decode_steps += 1;
            crate::array::maybe_clear_cache_for_paged_step(step as i32);
        }
        let decode_secs = t_decode.elapsed().as_secs_f64();
        let perf = Inkling2PagedPerf {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
            prefill_secs,
            decode_secs,
            prefill_tok_per_sec: if prefill_secs > 0.0 {
                prompt_ids.len() as f64 / prefill_secs
            } else {
                0.0
            },
            decode_tok_per_sec: if decode_secs > 0.0 && decode_steps > 0 {
                decode_steps as f64 / decode_secs
            } else {
                0.0
            },
            swa_blocks_pruned: total_pruned,
        };
        Ok((generated, perf))
    }

    pub(crate) fn forward_paged_single_chunk_with_taps(
        &mut self,
        seq_id: SeqId,
        chunk: &[u32],
        chunk_img: Option<&MxArray>,
        first_pos: u32,
        compute_last_logits: bool,
        tap_visit_indices: &[usize],
    ) -> Result<(Option<MxArray>, Vec<MxArray>)> {
        let (logits_opt, taps, _) = self.forward_paged_single_chunk_with_taps_and_mid_conv(
            seq_id,
            chunk,
            chunk_img,
            first_pos,
            compute_last_logits,
            tap_visit_indices,
            None,
        )?;
        Ok((logits_opt, taps))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_single_chunk_with_taps_and_mid_conv(
        &mut self,
        seq_id: SeqId,
        chunk: &[u32],
        chunk_img: Option<&MxArray>,
        first_pos: u32,
        compute_last_logits: bool,
        tap_visit_indices: &[usize],
        mid_capture_offset: Option<usize>,
    ) -> Result<(
        Option<MxArray>,
        Vec<MxArray>,
        Option<Inkling2ShortConvState>,
    )> {
        let rows = u32::try_from(chunk.len())
            .map_err(|_| Error::from_reason("Inkling2 chunk length overflows u32"))?;
        let _graphs_guard =
            (rows > 1).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let positions: Vec<u32> = (0..rows).map(|i| first_pos + i).collect();
        let cu_seqlens_q = [0usize, chunk.len()];
        let seq_ids = [seq_id];
        let seq_q_lens = [(seq_id, rows)];

        let use_mpp_prefill = rows > 1 && inkling2_paged_prefill_mpp_supported();
        let mpp_pass = if rows <= prefill_plan::INKLING2_VERIFY_ROWS {
            Pass::Verify
        } else {
            Pass::Prefill
        };
        let pages_per_split = device_pages_per_split();
        let int8_q_from = if self.activations == crate::transformer::Activations::Bf16 {
            None
        } else {
            device_int8_query_from()
        };

        self.forward_paged_wave_inner(
            WaveTokenIds::Host(chunk),
            chunk_img,
            &seq_ids,
            &positions,
            &cu_seqlens_q,
            &seq_q_lens,
            PagedWaveMode::Single {
                seq_id,
                first_pos,
                floor: first_pos,
                rows,
                use_mpp_prefill,
                mpp_pass,
                pages_per_split,
                int8_q_from,
            },
            compute_last_logits,
            LogitsOutput::FullSoftcap,
            /* last_only */ true,
            tap_visit_indices,
            None,
            mid_capture_offset,
            WaveConvRollback::Atomic,
        )
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    fn forward_paged_wave(
        &mut self,
        token_ids: &[u32],
        image_embeddings: Option<&MxArray>,
        seq_ids: &[SeqId],
        positions: &[u32],
        cu_seqlens_q: &[usize],
        seq_q_lens: &[(SeqId, u32)],
        mode: PagedWaveMode<'_>,
        last_only: bool,
        tap_visit_indices: &[usize],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let (logits_opt, taps, _) = self.forward_paged_wave_inner(
            WaveTokenIds::Host(token_ids),
            image_embeddings,
            seq_ids,
            positions,
            cu_seqlens_q,
            seq_q_lens,
            mode,
            /* compute_logits */ true,
            LogitsOutput::FullSoftcap,
            last_only,
            tap_visit_indices,
            None,
            None,
            WaveConvRollback::Atomic,
        )?;
        let logits = logits_opt
            .ok_or_else(|| Error::from_reason("forward_paged_wave produced no logits"))?;
        Ok((logits, taps))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_wave_inner(
        &mut self,
        token_ids: WaveTokenIds<'_>,
        image_embeddings: Option<&MxArray>,
        seq_ids: &[SeqId],
        positions: &[u32],
        cu_seqlens_q: &[usize],
        seq_q_lens: &[(SeqId, u32)],
        mode: PagedWaveMode<'_>,
        compute_logits: bool,
        logits_output: LogitsOutput,
        last_only: bool,
        tap_visit_indices: &[usize],
        mut conv_tapes: Option<&mut [Inkling2ShortConvTape]>,
        mid_capture_offset: Option<usize>,
        conv_rollback: WaveConvRollback,
    ) -> Result<(
        Option<MxArray>,
        Vec<MxArray>,
        Option<Inkling2ShortConvState>,
    )> {
        let act_dtype = DType::BFloat16;
        let t = token_ids.len();
        let ids_owned;
        let ids_arr = match token_ids {
            WaveTokenIds::Host(slice) => {
                let ids_i32: Vec<i32> = slice.iter().map(|&id| id as i32).collect();
                ids_owned =
                    from_i32_cuda_pooled_guard(&ids_i32, &[t as i64], false, "inkling2_wave_ids")?;
                &ids_owned
            }
            WaveTokenIds::Device { ids, .. } => ids,
        };

        // 1. Token embeddings -> `embed_norm` -> BF16
        let mut hidden = if act_dtype == DType::BFloat16
            && let Some(fused) = super::cuda_forward::try_embed_rmsnorm_cuda(
                &self.embed_tokens,
                ids_arr,
                &self.embed_norm,
                self.config.rms_norm_eps as f32,
            )? {
            fused
        } else {
            let raw_emb = self.embed_tokens.forward(ids_arr)?;
            apply_sublayer_rms_norm(
                &raw_emb,
                &self.embed_norm,
                self.config.rms_norm_eps as f32,
                act_dtype,
            )?
        };

        // 2. Overwrite IMAGE_PAD_ID positions AFTER `embed_norm`
        if let Some(img_emb) = image_embeddings {
            let WaveTokenIds::Host(host_ids) = token_ids else {
                return Err(Error::from_reason(
                    "Inkling2 paged forward: image_embeddings require host token_ids",
                ));
            };
            let pad_positions: Vec<usize> = host_ids
                .iter()
                .enumerate()
                .filter_map(|(idx, &tok)| (tok == IMAGE_PAD_ID).then_some(idx))
                .collect();
            let img_rows = img_emb.shape()?[0] as usize;
            if pad_positions.len() != img_rows {
                return Err(Error::from_reason(format!(
                    "Inkling2 paged forward: chunk has {} IMAGE_PAD tokens but image_embeddings has {img_rows} rows",
                    pad_positions.len()
                )));
            }
            if !pad_positions.is_empty() {
                hidden = overwrite_image_pad_rows(&hidden, img_emb, &pad_positions, act_dtype)?;
            }
        }

        // 3. Build per-group attention metadata & persistent per-lane MPP workspaces ONCE per wave.
        let (group_metas, kv_dtype, block_size, mut mpp_workspaces) = {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Inkling2Model: paged runtime not initialized")
            })?;
            let num_groups = rt.coordinator.groups().len();
            let mut metas = Vec::with_capacity(num_groups);
            for gid in 0..num_groups {
                let adapter = rt
                    .coordinator
                    .adapter_mut(gid)
                    .map_err(Error::from_reason)?;
                let is_local_group = adapter.sliding_window() > 0;
                let (need_bt_1d, need_per_seq_1d, fallback_specs) = match mode {
                    PagedWaveMode::Single {
                        use_mpp_prefill, ..
                    } => (use_mpp_prefill, false, None),
                    PagedWaveMode::BatchedDecode { .. } => (false, false, None),
                    PagedWaveMode::RaggedVerify {
                        ragged_rows,
                        use_mpp_verify,
                        use_swa_mpp_verify,
                        ..
                    } => {
                        let group_uses_mpp = (!is_local_group && use_mpp_verify)
                            || (is_local_group && use_swa_mpp_verify);
                        if !group_uses_mpp {
                            (false, false, None)
                        } else if ragged_rows.len() == 1 {
                            (true, false, None)
                        } else {
                            let specs: Vec<Option<(u32, u32)>> = ragged_rows
                                .iter()
                                .map(|r| {
                                    let lane_mpp = if is_local_group {
                                        lane_uses_swa_mpp_verify(r, true)
                                    } else {
                                        lane_uses_mpp_verify(r, true)
                                    };
                                    if lane_mpp {
                                        None
                                    } else {
                                        Some((r.first_logical_position, r.query_len))
                                    }
                                })
                                .collect();
                            (false, true, Some(specs))
                        }
                    }
                };
                let mut meta = build_group_attention_meta_for_mode(
                    adapter,
                    seq_q_lens,
                    need_bt_1d,
                    need_per_seq_1d,
                    fallback_specs.as_deref(),
                )?;
                if crate::engine::persistence::paged_kv_backend_available() {
                    meta.write_slot_mapping = Some(match mode {
                        PagedWaveMode::Single {
                            seq_id,
                            first_pos,
                            floor,
                            rows,
                            ..
                        } => adapter
                            .build_single_write_slot_mapping(seq_id, first_pos, rows, floor)
                            .map_err(Error::from_reason)?,
                        PagedWaveMode::BatchedDecode { planned_rows } => adapter
                            .build_batched_decode_slot_mapping(planned_rows)
                            .map_err(Error::from_reason)?,
                        PagedWaveMode::RaggedVerify { ragged_rows, .. } => adapter
                            .build_ragged_slot_mapping(ragged_rows)
                            .map_err(Error::from_reason)?,
                    });
                }
                metas.push(meta);
            }
            let wss: Vec<Option<MxArray>> = match mode {
                PagedWaveMode::Single {
                    rows,
                    first_pos,
                    use_mpp_prefill: true,
                    mpp_pass,
                    pages_per_split,
                    ..
                } => {
                    let max_splits_needed = match mpp_pass {
                        Pass::Verify | Pass::VerifyTree => {
                            prefill_plan::inkling2_verify_most_splits(rows, device_gpu_cores())
                        }
                        Pass::Prefill => {
                            prefill_plan::splits(mpp_pass, rows, first_pos, pages_per_split)
                        }
                    };
                    // On CUDA, `splits == 1` writes directly to `out_attn` / `lse_out` without
                    // touching `workspace`, so a 1-float placeholder avoids allocating & zeroing
                    // 25–51 MiB per chunk.
                    let floats =
                        if crate::accelerator::cuda_ops_available() && max_splits_needed == 1 {
                            1
                        } else {
                            prefill_plan::workspace_floats(
                                rows,
                                max_splits_needed,
                                self.config.num_attention_heads as u32,
                                self.config.head_dim as u32,
                            )
                        };
                    let cached = rt
                        .persistent_mpp_workspaces
                        .first_mut()
                        .and_then(Option::take);
                    vec![Some(take_or_alloc_mpp_workspace(cached, floats)?)]
                }
                PagedWaveMode::RaggedVerify {
                    ragged_rows,
                    use_mpp_verify,
                    use_swa_mpp_verify,
                    ..
                } if use_mpp_verify || use_swa_mpp_verify => {
                    let cores = device_gpu_cores();
                    let mut per_lane = Vec::with_capacity(ragged_rows.len());
                    for (lane_idx, r) in ragged_rows.iter().enumerate() {
                        if lane_uses_mpp_verify(r, use_mpp_verify)
                            || lane_uses_swa_mpp_verify(r, use_swa_mpp_verify)
                        {
                            let splits_needed =
                                prefill_plan::inkling2_verify_most_splits(r.query_len, cores);
                            let lane_floats = prefill_plan::workspace_floats(
                                r.query_len,
                                splits_needed,
                                self.config.num_attention_heads as u32,
                                self.config.head_dim as u32,
                            );
                            let cached = rt
                                .persistent_mpp_workspaces
                                .get_mut(lane_idx)
                                .and_then(Option::take);
                            per_lane.push(Some(take_or_alloc_mpp_workspace(cached, lane_floats)?));
                        } else {
                            per_lane.push(None);
                        }
                    }
                    per_lane
                }
                _ => Vec::new(),
            };
            (
                metas,
                rt.coordinator.kv_dtype(),
                rt.coordinator.block_size(),
                wss,
            )
        };

        // Precompute Global `tau(p)` ONCE for the wave (None when all positions < 8192).
        let global_tau = global_log_scale_tau_for_positions(
            positions,
            self.config.log_scaling_n_floor,
            self.config.log_scaling_alpha,
        )?;

        // 4. Execute Prelude -> Core (passes 0..num_passes with raw BF16 blocks & bank) -> Coda
        let block_size_res = self.config.n_layers_per_attn_res_block;
        let num_visits = self.config.num_layer_visits();
        let is_multi_token_prefill = matches!(mode, PagedWaveMode::Single { .. }) && t > 1;
        let mut blocks: Vec<MxArray> = Vec::new();
        let mut partial = hidden;
        let mut captured_taps = Vec::with_capacity(tap_visit_indices.len());

        // Split borrows cleanly: `self.layers` / `self.config` (read-only) vs `self.paged` (mutable).
        let layers = &self.layers;
        let loop_config = self.config.loop_config.as_ref();

        // Prepare lazily stacked `[48, D]` FP32 cross-pass queries ONCE before borrowing `rt`
        // inside the visit loop (any error leaves `rt.conv_states` untouched).
        // Bound batched cross-pass `BlockAttnRes` (`[48, T, D]`) strictly to decode/verify
        // waves (`T <= 32`, `<= 13.5 MiB` FP32 / `6.75 MiB` BF16 vs `864 MiB` at `T = 2048`);
        // prefill waves (`T > 32`) use per-layer 4-query `BlockAttnRes` (`4 * T >= 132..8192` TGs).
        let batched_cross_pass_queries: Option<(MxArray, Vec<Option<usize>>)> = if let Some(lc) =
            loop_config
            && lc.num_passes > 1
            && t <= MAX_BATCHED_CROSS_PASS_TOKENS
            && (super::kernels::metal_is_available() || crate::accelerator::cuda_ops_available())
        {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Inkling2Model: paged runtime not initialized")
            })?;
            rt.ensure_batched_cross_pass_queries(layers, lc.core_start, lc.core_end)?
                .map(|(q, offs)| (q.clone(), offs.to_vec()))
        } else {
            None
        };

        let mid_cap_off = mid_capture_offset
            .filter(|&off| off > 0 && off < t && seq_ids.len() == 1 && conv_tapes.is_none());
        let mut mid_conv_visits: Vec<VisitShortConvState> = if mid_cap_off.is_some() {
            Vec::with_capacity(num_visits)
        } else {
            Vec::new()
        };
        let mut pending_mid_eval: Vec<MxArray> = Vec::new();

        // Stage newly computed per-visit ShortConv states locally while borrowing `rt.conv_states`
        // IMMUTABLY! Zero `HashMap::remove`, zero upfront 192-clone snapshots, zero `k`/`v`/`attn_post`
        // clones on the fast fused path, AND 100% untouched `rt.conv_states` if ANY visit, early
        // flush, final norm, logits projection, or subslice eval fails!
        let mut staged_convs: Vec<(SeqId, usize, Vec<VisitShortConvState>)> =
            Vec::with_capacity(seq_ids.len());
        let wave_res: Result<()> = {
            let rt = self.paged.as_mut().ok_or_else(|| {
                Error::from_reason("Inkling2Model: paged runtime not initialized")
            })?;
            let coordinator = &mut rt.coordinator;
            let conv_states = &rt.conv_states;

            (|| -> Result<()> {
                let mut pre_conv_refs: Vec<&Inkling2ShortConvState> =
                    Vec::with_capacity(seq_ids.len());
                for &sid in seq_ids {
                    let st = conv_states.get(&sid).ok_or_else(|| {
                        Error::from_reason(format!(
                            "Inkling2 paged forward: missing conv state for seq {sid}"
                        ))
                    })?;
                    if st.visits.len() < num_visits {
                        return Err(Error::from_reason(format!(
                            "Inkling2 paged forward: conv state for seq {sid} has {} visits, expected {num_visits}",
                            st.visits.len()
                        )));
                    }
                    staged_convs.push((sid, st.kernel_size, Vec::with_capacity(num_visits)));
                    pre_conv_refs.push(st);
                }

                let mut run_visit = |visit_idx: usize,
                                     layer: &Inkling2PhysicalLayer,
                                     blocks: &mut Vec<MxArray>,
                                     partial: &mut MxArray,
                                     cross_pass: Option<CrossPassInput<'_>>|
                 -> Result<()> {
                    // Target hidden state taps (`[5, 23, 41]`): capture AFTER any pass restart and
                    // BEFORE executing the layer at `visit_idx` (matches `vllm/models/inkling2/nvidia/loop.py`).
                    if tap_visit_indices.contains(&visit_idx) {
                        captured_taps.push(partial.clone());
                    }

                    let route = coordinator
                        .route_for_visit(visit_idx)
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "Inkling2 paged forward: missing KV route for visit {visit_idx}"
                            ))
                        })?
                        .clone();
                    let adapter = coordinator
                        .adapter_mut(route.group_id)
                        .map_err(Error::from_reason)?;
                    let group_meta = &group_metas[route.group_id];

                    if pre_conv_refs.len() == 1 {
                        let single_in = [&pre_conv_refs[0].visits[visit_idx]];
                        let mut single_out: [Option<VisitShortConvState>; 1] = [None];
                        match conv_tapes.as_deref_mut() {
                            Some(all_tapes) => {
                                let mut single_tape = [&mut all_tapes[0].visits[visit_idx]];
                                forward_physical_layer_paged(
                                    layer,
                                    blocks,
                                    partial,
                                    block_size_res,
                                    route.physical_layer_ordinal as u32,
                                    adapter,
                                    group_meta,
                                    kv_dtype,
                                    block_size,
                                    &mode,
                                    cu_seqlens_q,
                                    global_tau.as_ref(),
                                    &single_in,
                                    &mut single_out,
                                    Some(&mut single_tape),
                                    cross_pass,
                                    &mut mpp_workspaces,
                                    act_dtype,
                                )?;
                            }
                            None => {
                                if let Some(cap_off) = mid_cap_off {
                                    let mut visit_tape = VisitShortConvTape::empty();
                                    let mut single_tape = [&mut visit_tape];
                                    forward_physical_layer_paged(
                                        layer,
                                        blocks,
                                        partial,
                                        block_size_res,
                                        route.physical_layer_ordinal as u32,
                                        adapter,
                                        group_meta,
                                        kv_dtype,
                                        block_size,
                                        &mode,
                                        cu_seqlens_q,
                                        global_tau.as_ref(),
                                        &single_in,
                                        &mut single_out,
                                        Some(&mut single_tape),
                                        cross_pass,
                                        &mut mpp_workspaces,
                                        act_dtype,
                                    )?;
                                    // Extract 4 standalone `[3, C]` mid-chunk ShortConv slices and
                                    // drop `visit_tape` immediately; `pending_mid_eval` is flushed
                                    // at every periodic `async_eval` barrier so `[T, C]` activations
                                    // are released promptly and NEVER pinned across all 48 visits.
                                    let VisitShortConvTape {
                                        k,
                                        v,
                                        attn_post,
                                        mlp_post,
                                        ..
                                    } = visit_tape;
                                    let k_mid = detach_mid_conv_stream(k, cap_off, "k")?;
                                    let v_mid = detach_mid_conv_stream(v, cap_off, "v")?;
                                    let attn_mid =
                                        detach_mid_conv_stream(attn_post, cap_off, "attn_post")?;
                                    let mlp_mid =
                                        detach_mid_conv_stream(mlp_post, cap_off, "mlp_post")?;
                                    pending_mid_eval.push(k_mid.clone());
                                    pending_mid_eval.push(v_mid.clone());
                                    pending_mid_eval.push(attn_mid.clone());
                                    pending_mid_eval.push(mlp_mid.clone());
                                    mid_conv_visits.push(VisitShortConvState {
                                        k: k_mid,
                                        v: v_mid,
                                        attn_post: attn_mid,
                                        mlp_post: mlp_mid,
                                    });
                                } else {
                                    forward_physical_layer_paged(
                                        layer,
                                        blocks,
                                        partial,
                                        block_size_res,
                                        route.physical_layer_ordinal as u32,
                                        adapter,
                                        group_meta,
                                        kv_dtype,
                                        block_size,
                                        &mode,
                                        cu_seqlens_q,
                                        global_tau.as_ref(),
                                        &single_in,
                                        &mut single_out,
                                        None,
                                        cross_pass,
                                        &mut mpp_workspaces,
                                        act_dtype,
                                    )?;
                                }
                            }
                        }
                        let next_vc = single_out[0].take().ok_or_else(|| {
                            Error::from_reason(
                                "Inkling2 paged forward: missing staged ShortConv output",
                            )
                        })?;
                        staged_convs[0].2.push(next_vc);
                    } else {
                        let visit_in: Vec<&VisitShortConvState> = pre_conv_refs
                            .iter()
                            .map(|st| &st.visits[visit_idx])
                            .collect();
                        let mut visit_out: Vec<Option<VisitShortConvState>> =
                            (0..pre_conv_refs.len()).map(|_| None).collect();
                        let mut visit_tapes_vec: Option<Vec<&mut VisitShortConvTape>> = conv_tapes
                            .as_deref_mut()
                            .map(|all| all.iter_mut().map(|t| &mut t.visits[visit_idx]).collect());

                        forward_physical_layer_paged(
                            layer,
                            blocks,
                            partial,
                            block_size_res,
                            route.physical_layer_ordinal as u32,
                            adapter,
                            group_meta,
                            kv_dtype,
                            block_size,
                            &mode,
                            cu_seqlens_q,
                            global_tau.as_ref(),
                            &visit_in,
                            &mut visit_out,
                            visit_tapes_vec.as_deref_mut(),
                            cross_pass,
                            &mut mpp_workspaces,
                            act_dtype,
                        )?;
                        for (seq_pos, slot) in visit_out.into_iter().enumerate() {
                            let next_vc = slot.ok_or_else(|| {
                                Error::from_reason(
                                    "Inkling2 paged forward: missing staged ShortConv output",
                                )
                            })?;
                            staged_convs[seq_pos].2.push(next_vc);
                        }
                    }

                    // Multi-token prefill: non-blocking Metal/CUDA barrier every K visits (sync+clear off GPU).
                    // Decode / verify: pipeline early + periodic checked async Metal flushes so the GPU
                    // executes visits while the CPU finishes building the rest of the 48-visit graph!
                    if is_multi_token_prefill {
                        maybe_submit_inkling2_prefill_visit(
                            visit_idx,
                            num_visits,
                            partial,
                            &mut pending_mid_eval,
                        )?;
                    } else {
                        maybe_submit_paged_visit(visit_idx, num_visits, partial)?;
                    }
                    Ok(())
                };

                if let Some(lc) = loop_config {
                    let mut visit_idx = 0usize;

                    // Prelude: physical `0..core_start`, pass 0
                    for layer in &layers[..lc.core_start] {
                        run_visit(visit_idx, layer, &mut blocks, &mut partial, None)?;
                        visit_idx += 1;
                    }

                    // Save prelude state for resetting before passes 1..num_passes
                    let prelude_blocks = blocks.clone();
                    let prelude_partial = partial.clone();
                    let prelude_block_count = prelude_blocks.len();

                    enum PassCrossPass {
                        Batched(MxArray),
                        RawBank(Vec<MxArray>),
                    }

                    for pass in 0..lc.num_passes {
                        // Build cross-pass messages ONCE per pass (on Metal & CUDA: ONE batched
                        // Q=48 BlockAttnRes dispatch instead of 12 per-layer dispatches!).
                        let pass_cp: Option<PassCrossPass> = if pass > 0 {
                            let mut b = Vec::with_capacity(
                                blocks.len().saturating_sub(prelude_block_count + 1) + 1,
                            );
                            b.extend_from_slice(&blocks[prelude_block_count + 1..]);
                            b.push(partial.clone());
                            blocks = prelude_blocks.clone();
                            partial = prelude_partial.clone();
                            if let Some((ref all_q, _)) = batched_cross_pass_queries {
                                let b_refs: Vec<&MxArray> = b.iter().collect();
                                let loop_mix_dtype =
                                    if crate::kernels::inkling2::available() && t > 16 {
                                        DType::BFloat16
                                    } else {
                                        DType::Float32
                                    };
                                let msgs = inkling2_block_attn_res(
                                    &b_refs,
                                    None,
                                    all_q,
                                    None,
                                    ATTN_RES_EPS,
                                    ATTN_RES_EPS,
                                    false,
                                    loop_mix_dtype,
                                )?;
                                Some(PassCrossPass::Batched(msgs))
                            } else {
                                Some(PassCrossPass::RawBank(b))
                            }
                        } else {
                            None
                        };

                        for layer in &layers[lc.core_start..lc.core_end] {
                            let cp_in = match pass_cp.as_ref() {
                                Some(PassCrossPass::Batched(msgs)) => batched_cross_pass_queries
                                    .as_ref()
                                    .and_then(|(_, offs)| {
                                        offs.get(layer.phys_idx).copied().flatten()
                                    })
                                    .map(|stream_offset| CrossPassInput::Batched {
                                        msgs,
                                        stream_offset,
                                    }),
                                Some(PassCrossPass::RawBank(bank)) => {
                                    Some(CrossPassInput::RawBank(bank.as_slice()))
                                }
                                None => None,
                            };
                            run_visit(visit_idx, layer, &mut blocks, &mut partial, cp_in)?;
                            visit_idx += 1;
                        }
                    }

                    // Coda: physical `core_end..num_physical_layers`, continues from final core pass
                    for layer in &layers[lc.core_end..] {
                        run_visit(visit_idx, layer, &mut blocks, &mut partial, None)?;
                        visit_idx += 1;
                    }
                } else {
                    for (visit_idx, layer) in layers.iter().enumerate() {
                        run_visit(visit_idx, layer, &mut blocks, &mut partial, None)?;
                    }
                }
                Ok(())
            })()
        };

        if let Err(err) = wave_res {
            if let Some(rt) = self.paged.as_mut() {
                rt.persistent_mpp_workspaces.clear();
            }
            return Err(err);
        }

        let capture_final_norm = tap_visit_indices.contains(&num_visits);
        let post_res: Result<Option<MxArray>> = (|| {
            #[cfg(any(test, feature = "test-hooks"))]
            if INJECT_FAIL_WAVE_FINAL_LOGITS.with(|cell| cell.replace(false)) {
                return Err(Error::from_reason("injected inkling2 final logits failure"));
            }
            let (logits_opt, final_norm_opt) = self.compute_final_norm_and_logits(
                &blocks,
                &partial,
                t,
                last_only,
                capture_final_norm,
                compute_logits,
                logits_output,
                act_dtype,
            )?;
            if compute_logits && logits_opt.is_none() {
                return Err(Error::from_reason(
                    "Inkling2 paged forward: compute_logits requested but produced no logits",
                ));
            }
            if let Some(norm_all) = final_norm_opt {
                captured_taps.push(norm_all);
            }
            if logits_opt.is_none() {
                // Coalesce `partial`, all `captured_taps`, and any mid-chunk ShortConv capture
                // slices into ONE checked GPU sync.
                let mut to_eval: Vec<&MxArray> =
                    Vec::with_capacity(1 + captured_taps.len() + mid_conv_visits.len() * 4);
                to_eval.push(&partial);
                for tap in &captured_taps {
                    to_eval.push(tap);
                }
                for v in &mid_conv_visits {
                    for arr in [&v.k, &v.v, &v.attn_post, &v.mlp_post] {
                        if !arr.is_available() {
                            to_eval.push(arr);
                        }
                    }
                }
                MxArray::eval_arrays_with_context(&to_eval, "inkling2_prefill_subslice")?;
            } else if mid_cap_off.is_some() {
                // Materialize all mid-chunk ShortConv capture slices alongside `logits_opt` so
                // all remaining `[T, C]` tape tensors are freed and `mid_conv_state` is ready for
                // immediate boundary capture before SWA pruning.
                let mut to_eval: Vec<&MxArray> =
                    Vec::with_capacity(1 + captured_taps.len() + mid_conv_visits.len() * 4);
                if let Some(ref logits) = logits_opt {
                    to_eval.push(logits);
                }
                for tap in &captured_taps {
                    to_eval.push(tap);
                }
                for v in &mid_conv_visits {
                    for arr in [&v.k, &v.v, &v.attn_post, &v.mlp_post] {
                        if !arr.is_available() {
                            to_eval.push(arr);
                        }
                    }
                }
                if !to_eval.is_empty() {
                    MxArray::eval_arrays_with_context(
                        &to_eval,
                        "inkling2_prefill_mid_conv_capture",
                    )?;
                }
            }
            Ok(logits_opt)
        })();

        let logits_opt = match post_res {
            Ok(logits_opt) => logits_opt,
            Err(err) => {
                if let Some(rt) = self.paged.as_mut() {
                    rt.persistent_mpp_workspaces.clear();
                }
                return Err(err);
            }
        };

        let mid_kernel_size = staged_convs
            .first()
            .map_or(self.config.sconv_kernel_size, |&(_, ks, _)| ks);

        // Commit atomically staged ShortConv states (moving the replaced pre-wave state into
        // `prev_conv_snapshots` in O(1) when requested) and persistent verify workspaces ONLY
        // AFTER the entire wave, early flushes, final norm, logits, and subslice eval succeed.
        if let Some(rt) = self.paged.as_mut() {
            for (sid, kernel_size, visits) in staged_convs {
                let next_state = Inkling2ShortConvState {
                    visits,
                    kernel_size,
                };
                let prev_state = rt.conv_states.insert(sid, next_state);
                if let WaveConvRollback::CaptureSinglePrevSnapshot { seq_id, first_pos } =
                    conv_rollback
                    && sid == seq_id
                    && let Some(prev) = prev_state
                {
                    rt.prev_conv_snapshots.insert(seq_id, (first_pos, prev));
                }
            }
            if !mpp_workspaces.is_empty() {
                for (lane_idx, ws_opt) in mpp_workspaces.into_iter().enumerate() {
                    return_mpp_workspace_to_runtime(rt, lane_idx, ws_opt);
                }
            }
        }
        let mid_conv_state = if mid_cap_off.is_some() {
            if mid_conv_visits.len() != num_visits {
                return Err(Error::from_reason(format!(
                    "Inkling2 mid-chunk ShortConv capture produced {} visits, expected {num_visits}",
                    mid_conv_visits.len()
                )));
            }
            Some(Inkling2ShortConvState {
                visits: mid_conv_visits,
                kernel_size: mid_kernel_size,
            })
        } else {
            None
        };
        Ok((logits_opt, captured_taps, mid_conv_state))
    }
}

/// Specification for fusing Q=1 MLP `BlockAttnRes` (+ optional `ffn_norm`) directly into the
/// `o_proj + attn_post_conv + residual` kernel on Metal (`Inkling2OProjSconvAttnRes`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
struct MlpAttnResSpec<'a> {
    frozen_sources: &'a [MxArray],
    query: &'a MxArray,
    norm_weight: Option<&'a MxArray>,
    norm_eps: f32,
    out_dtype: DType,
}

/// Newly produced `(k, v, attn_post)` ShortConv states for one visit (staged without mutating
/// pre-wave `VisitShortConvState`s in-place).
enum NextAttnConvs {
    Single(MxArray, MxArray, MxArray),
    Multi(Vec<(MxArray, MxArray, MxArray)>),
}

/// Execute one logical visit of `layer` on the paged path using all Stage 2 fused Metal kernels.
#[allow(clippy::too_many_arguments)]
fn forward_physical_layer_paged(
    layer: &Inkling2PhysicalLayer,
    blocks: &mut Vec<MxArray>,
    partial: &mut MxArray,
    block_size_res: usize,
    phys_layer_ord: u32,
    adapter: &mut PagedKVCacheAdapter,
    group_meta: &GroupAttentionMeta,
    kv_dtype: Inkling2KvDtype,
    page_block_size: u32,
    mode: &PagedWaveMode<'_>,
    cu_seqlens_q: &[usize],
    global_tau: Option<&MxArray>,
    visit_convs_in: &[&VisitShortConvState],
    visit_convs_out: &mut [Option<VisitShortConvState>],
    mut visit_tapes: Option<&mut [&mut VisitShortConvTape]>,
    cross_pass: Option<CrossPassInput<'_>>,
    mpp_workspaces: &mut [Option<MxArray>],
    act_dtype: DType,
) -> Result<()> {
    if visit_convs_in.len() != visit_convs_out.len() || visit_convs_in.is_empty() {
        return Err(Error::from_reason(format!(
            "forward_physical_layer_paged: invalid visit_convs lens ({} in vs {} out)",
            visit_convs_in.len(),
            visit_convs_out.len()
        )));
    }
    let t = partial.shape_at(0)?;
    let d = partial.shape_at(1)?;

    // Optional cross-pass message read (passes 1 & 2 of looped core layers):
    // - Metal (`CrossPassInput::Batched`): already computed ONCE at pass entry across all 12 core
    //   layers (`[48, T, D]` FP32); passed slice-free via `stream_offset` into `LoopCtrlFused`!
    // - Fallback (`CrossPassInput::RawBank`): 1 per-layer `inkling2_block_attn_res` dispatch.
    // On CUDA prefill (`t > 16`), store intermediate loop `msgs`/`dest` in BF16 to halve
    // ~8.3 GB of DRAM traffic; Metal and CUDA decode/verify (`t <= 16`) stay exact FP32.
    let loop_mix_dtype = if crate::kernels::inkling2::available() && t > 16 {
        DType::BFloat16
    } else {
        DType::Float32
    };
    let mut per_layer_msgs_owned: Option<MxArray> = None;
    let messages: Option<(
        &MxArray,
        Option<usize>,
        &super::attn_res::LoopLayerControllers,
    )> = match (cross_pass, &layer.loop_ctrl) {
        (
            Some(CrossPassInput::Batched {
                msgs,
                stream_offset,
            }),
            Some(ctrl),
        ) => Some((msgs, Some(stream_offset), ctrl)),
        (Some(CrossPassInput::RawBank(bank)), Some(ctrl)) => {
            let bank_refs: Vec<&MxArray> = bank.iter().collect();
            let msgs = inkling2_block_attn_res(
                &bank_refs,
                None,
                &ctrl.msg_queries,
                None,
                ATTN_RES_EPS,
                ATTN_RES_EPS,
                false,
                loop_mix_dtype,
            )?;
            let slot = per_layer_msgs_owned.insert(msgs);
            Some((slot, None, ctrl))
        }
        _ => None,
    };

    // 1 & 2. Attention Block AttnRes + optional Q/K/V loop controllers + sublayer RMSNorm
    let mut attn_srcs: Vec<&MxArray> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter() {
        attn_srcs.push(b);
    }
    attn_srcs.push(partial);

    let (x_q, x_k_v_normed) = if let Some((msgs, msg_off, ctrl)) = messages {
        // Loop visits (passes 1 & 2): AttnRes mix -> batched Q/K/V loop controllers!
        let dest = if let Some(ref q_res) = layer.attn_res_query {
            inkling2_block_attn_res(
                &attn_srcs,
                None,
                q_res,
                None,
                ATTN_RES_EPS,
                layer.rms_norm_eps,
                layer.is_local,
                loop_mix_dtype,
            )?
        } else {
            partial.astype(loop_mix_dtype)?
        };
        let norm_w = match &layer.attn_inp_norm {
            AttnInputNorm::Local(w) => w,
            AttnInputNorm::Global { qkv_norm, .. } => qkv_norm,
        };
        let (xq, xk, xv) = match msg_off {
            Some(off) => ctrl.forward_qkv_fused_rms_norm_at(
                &dest,
                msgs,
                Some(off),
                norm_w,
                layer.rms_norm_eps,
                act_dtype,
            )?,
            None => {
                let msgs_qkv = msgs.slice(&[0, 0, 0], &[3, t, d])?;
                ctrl.forward_qkv_fused_rms_norm(
                    &dest,
                    &msgs_qkv,
                    norm_w,
                    layer.rms_norm_eps,
                    act_dtype,
                )?
            }
        };
        (xq, Some((xk, xv)))
    } else if let Some(ref q_res) = layer.attn_res_query {
        // Non-loop visits (phys > 0): fuse Block AttnRes + sublayer RMSNorm into 1 SINGLE Metal dispatch!
        match &layer.attn_inp_norm {
            AttnInputNorm::Local(w) => {
                let xq = inkling2_block_attn_res(
                    &attn_srcs,
                    None,
                    q_res,
                    Some(w),
                    ATTN_RES_EPS,
                    layer.rms_norm_eps,
                    true,
                    act_dtype,
                )?;
                (xq, None)
            }
            AttnInputNorm::Global { qkv_norm, .. } => {
                let x_qkv = inkling2_block_attn_res(
                    &attn_srcs,
                    None,
                    q_res,
                    Some(qkv_norm),
                    ATTN_RES_EPS,
                    layer.rms_norm_eps,
                    false,
                    act_dtype,
                )?;
                let xq = x_qkv.slice(&[0, 0, 0], &[1, t, d])?.squeeze(Some(&[0]))?;
                let xk = x_qkv.slice(&[1, 0, 0], &[2, t, d])?.squeeze(Some(&[0]))?;
                let xv = x_qkv.slice(&[2, 0, 0], &[3, t, d])?.squeeze(Some(&[0]))?;
                (xq, Some((xk, xv)))
            }
        }
    } else {
        // Physical layer 0: no `attn_res_query`
        match &layer.attn_inp_norm {
            AttnInputNorm::Local(w) => (
                apply_sublayer_rms_norm(partial, w, layer.rms_norm_eps, act_dtype)?,
                None,
            ),
            AttnInputNorm::Global {
                q_norm,
                k_norm,
                v_norm,
                ..
            } => (
                apply_sublayer_rms_norm(partial, q_norm, layer.rms_norm_eps, act_dtype)?,
                Some((
                    apply_sublayer_rms_norm(partial, k_norm, layer.rms_norm_eps, act_dtype)?,
                    apply_sublayer_rms_norm(partial, v_norm, layer.rms_norm_eps, act_dtype)?,
                )),
            ),
        }
    };

    // 3 & 4. Paged Self-Attention + fused `o_proj + attn_post_conv` (+ FP32 residual epilogue
    //        + fused Q=1 MLP Block AttnRes [+ optional FFN RMSNorm] on Metal!).
    let is_block_boundary = layer.phys_idx.is_multiple_of(block_size_res);
    let attn_residual = if is_block_boundary {
        None
    } else {
        Some(&*partial)
    };
    if is_block_boundary {
        blocks.push(partial.clone());
    }
    let mlp_attn_res_spec = if messages.is_some() {
        MlpAttnResSpec {
            frozen_sources: blocks.as_slice(),
            query: &layer.ffn_res_query,
            norm_weight: None,
            norm_eps: layer.rms_norm_eps,
            out_dtype: loop_mix_dtype,
        }
    } else {
        MlpAttnResSpec {
            frozen_sources: blocks.as_slice(),
            query: &layer.ffn_res_query,
            norm_weight: Some(&layer.ffn_norm),
            norm_eps: layer.rms_norm_eps,
            out_dtype: act_dtype,
        }
    };
    let (ffn_inp, fused_mlp_ar, next_attn_convs) = forward_attention_paged(
        &layer.self_attn,
        &x_q,
        x_k_v_normed.as_ref().map(|(k, v)| (k, v)),
        attn_residual,
        Some(mlp_attn_res_spec),
        phys_layer_ord,
        adapter,
        group_meta,
        kv_dtype,
        page_block_size,
        mode,
        cu_seqlens_q,
        global_tau,
        visit_convs_in,
        visit_tapes.as_deref_mut(),
        mpp_workspaces,
    )?;

    // 5, 6 & 7. MLP Block AttnRes (skipped when already fused above!) + optional MLP loop
    //           controller + Sparse MoE (+ ragged `ffn_post_conv` + FP32 residual epilogue).
    let x_mlp = if let Some((msgs, msg_off, ctrl)) = messages {
        let dest_mlp = match fused_mlp_ar {
            Some(precomputed) => precomputed,
            None => {
                let mut mlp_srcs: Vec<&MxArray> = Vec::with_capacity(blocks.len() + 1);
                for b in blocks.iter() {
                    mlp_srcs.push(b);
                }
                mlp_srcs.push(&ffn_inp);
                inkling2_block_attn_res(
                    &mlp_srcs,
                    None,
                    &layer.ffn_res_query,
                    None,
                    ATTN_RES_EPS,
                    layer.rms_norm_eps,
                    true,
                    loop_mix_dtype,
                )?
            }
        };
        match msg_off {
            Some(off) => ctrl.mlp_ctrl.forward_fused_rms_norm_at(
                &dest_mlp,
                msgs,
                Some(off + 3),
                &layer.ffn_norm,
                layer.rms_norm_eps,
                act_dtype,
            )?,
            None => {
                let msg_mlp = msgs.slice(&[3, 0, 0], &[4, t, d])?.squeeze(Some(&[0]))?;
                ctrl.mlp_ctrl.forward_fused_rms_norm(
                    &dest_mlp,
                    &msg_mlp,
                    &layer.ffn_norm,
                    layer.rms_norm_eps,
                    act_dtype,
                )?
            }
        }
    } else {
        match fused_mlp_ar {
            Some(precomputed) => precomputed,
            None => {
                let mut mlp_srcs: Vec<&MxArray> = Vec::with_capacity(blocks.len() + 1);
                for b in blocks.iter() {
                    mlp_srcs.push(b);
                }
                mlp_srcs.push(&ffn_inp);
                // Non-loop visit fallback: fuse MLP Block AttnRes + FFN RMSNorm into 1 dispatch.
                inkling2_block_attn_res(
                    &mlp_srcs,
                    None,
                    &layer.ffn_res_query,
                    Some(&layer.ffn_norm),
                    ATTN_RES_EPS,
                    layer.rms_norm_eps,
                    true,
                    act_dtype,
                )?
            }
        }
    };

    let cu_arr = Some(&group_meta.cu_seqlens_q);
    let tree_rows = mode.tree_rows();
    if visit_convs_in.len() == 1 {
        let mut new_mp = visit_convs_in[0].mlp_post.clone();
        let next_partial = {
            let mut hists = [&mut new_mp];
            match visit_tapes {
                Some(ts) => {
                    let mut tapes_arr = [ts[0].mlp_post_lazy_slot()];
                    layer.moe.forward_fused_residual_visit_tapes_tree(
                        &x_mlp,
                        Some(&ffn_inp),
                        &mut hists,
                        cu_seqlens_q,
                        cu_arr,
                        Some(&mut tapes_arr),
                        tree_rows,
                    )?
                }
                None => layer.moe.forward_fused_residual_visit_tapes_tree(
                    &x_mlp,
                    Some(&ffn_inp),
                    &mut hists,
                    cu_seqlens_q,
                    cu_arr,
                    None,
                    tree_rows,
                )?,
            }
        };
        let NextAttnConvs::Single(new_k, new_v, new_ap) = next_attn_convs else {
            return Err(Error::from_reason(
                "forward_physical_layer_paged: expected single-seq attn conv output",
            ));
        };
        *partial = next_partial;
        visit_convs_out[0] = Some(VisitShortConvState {
            k: new_k,
            v: new_v,
            attn_post: new_ap,
            mlp_post: new_mp,
        });
    } else {
        let mut new_mps: Vec<MxArray> = visit_convs_in
            .iter()
            .map(|vc| vc.mlp_post.clone())
            .collect();
        let next_partial = {
            let mut mlp_post_hists: Vec<&mut MxArray> = new_mps.iter_mut().collect();
            let mut mlp_post_tapes_vec: Option<Vec<LazyTapeSlot<'_>>> =
                visit_tapes.map(|ts| ts.iter_mut().map(|vt| vt.mlp_post_lazy_slot()).collect());
            layer.moe.forward_fused_residual_visit_tapes_tree(
                &x_mlp,
                Some(&ffn_inp),
                &mut mlp_post_hists,
                cu_seqlens_q,
                cu_arr,
                mlp_post_tapes_vec.as_deref_mut(),
                tree_rows,
            )?
        };
        let NextAttnConvs::Multi(attn_convs) = next_attn_convs else {
            return Err(Error::from_reason(
                "forward_physical_layer_paged: expected multi-seq attn conv output",
            ));
        };
        *partial = next_partial;
        for (slot, ((new_k, new_v, new_ap), new_mp)) in visit_convs_out
            .iter_mut()
            .zip(attn_convs.into_iter().zip(new_mps))
        {
            *slot = Some(VisitShortConvState {
                k: new_k,
                v: new_v,
                attn_post: new_ap,
                mlp_post: new_mp,
            });
        }
    }
    Ok(())
}

/// Dispatch Inkling2 paged attention (single prefill/decode, per-lane MPP/varlen ragged verify,
/// or varlen decode) over already-written KV pools, with optional on-the-fly `rel_bias_w`
/// (`r_for_rel @ rel_bias_w^T`) and optional fused `gate + sink` epilogue.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_paged_attention_kernel_ex(
    q_cur: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    rel_bias: &MxArray,
    rel_bias_w: Option<&MxArray>,
    gate_sink: Option<(&MxArray, &MxArray)>,
    want_lse: bool,
    group_meta: &GroupAttentionMeta,
    kv_dtype: Inkling2KvDtype,
    mode: &PagedWaveMode<'_>,
    cu_seqlens_q: &[usize],
    is_local: bool,
    sliding_window: usize,
    rel_extent: usize,
    page_block_size: u32,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    mpp_workspaces: &mut [Option<MxArray>],
) -> Result<(MxArray, Option<MxArray>)> {
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let swa_i32 = if is_local { sliding_window as i32 } else { 0 };
    let swa_u32 = if is_local { sliding_window as u32 } else { 0 };
    let rel_extent_i32 = rel_extent as i32;
    let bs_i32 = page_block_size as i32;
    let n_q_i32 = num_heads as i32;
    let n_kv_i32 = num_kv_heads as i32;
    let hd_i32 = head_dim as i32;
    let cores = device_gpu_cores();
    let block_table_validated = group_meta.validated_num_blocks > 0
        && k_pool.shape_at(0)? >= i64::from(group_meta.validated_num_blocks);

    match mode {
        PagedWaveMode::Single {
            first_pos,
            rows,
            use_mpp_prefill: true,
            mpp_pass,
            pages_per_split,
            int8_q_from,
            ..
        } if mpp_workspaces.first().is_some_and(Option::is_some) => {
            let ws = mpp_workspaces
                .first_mut()
                .and_then(Option::as_mut)
                .ok_or_else(|| {
                    Error::from_reason("Inkling2 paged prefill: missing MPP workspace")
                })?;
            let bt_1d = group_meta.block_table_1d.as_ref().ok_or_else(|| {
                Error::from_reason("Inkling2 paged prefill: missing 1D block_table")
            })?;
            let splits = match *mpp_pass {
                Pass::Verify | Pass::VerifyTree => {
                    inkling2_verify_split_count(*rows, *first_pos, swa_u32, page_block_size, cores)
                }
                Pass::Prefill => {
                    let active_history = if is_local {
                        (*first_pos).min((sliding_window as u32).saturating_sub(1))
                    } else {
                        *first_pos
                    };
                    prefill_plan::splits(*mpp_pass, *rows, active_history, *pages_per_split)
                }
            };
            let use_int8_q = inkling2_use_int8_queries(
                kv_dtype,
                *int8_q_from,
                *rows,
                *first_pos,
                swa_u32,
                page_block_size,
                splits,
            );
            let (out, lse, ws_next) = inkling2_paged_prefill_attention_ex_tree_validated(
                q_cur,
                k_pool,
                v_pool,
                k_scale,
                v_scale,
                bt_1d,
                ws,
                Some(rel_bias),
                rel_bias_w,
                gate_sink,
                want_lse,
                *first_pos as i32,
                splits as i32,
                mpp_pass.max_splits() as i32,
                bs_i32,
                n_q_i32,
                n_kv_i32,
                hd_i32,
                swa_i32,
                rel_extent_i32,
                kv_dtype,
                use_int8_q,
                scale,
                None,
                Some(group_meta.live_blocks),
                block_table_validated,
            )?;
            *ws = ws_next;
            Ok((out, lse))
        }
        PagedWaveMode::RaggedVerify {
            ragged_rows,
            use_mpp_verify,
            use_swa_mpp_verify,
            int8_q_from,
            tree_rows,
            ..
        } if ((!is_local && *use_mpp_verify) || (is_local && *use_swa_mpp_verify))
            && !mpp_workspaces.is_empty() =>
        {
            if ragged_rows.len() == 1 {
                let ws = mpp_workspaces
                    .first_mut()
                    .and_then(Option::as_mut)
                    .ok_or_else(|| {
                        Error::from_reason(
                            "Inkling2 paged verify: missing MPP workspace for lane 0",
                        )
                    })?;
                let bt_1d = group_meta.block_table_1d.as_ref().ok_or_else(|| {
                    Error::from_reason("Inkling2 paged verify: missing 1D block_table")
                })?;
                let r0 = ragged_rows[0];
                let splits = inkling2_verify_split_count(
                    r0.query_len,
                    r0.first_logical_position,
                    swa_u32,
                    page_block_size,
                    cores,
                );
                let use_int8_q = inkling2_use_int8_queries(
                    kv_dtype,
                    *int8_q_from,
                    r0.query_len,
                    r0.first_logical_position,
                    swa_u32,
                    page_block_size,
                    splits,
                );
                let (out, lse, ws_next) = inkling2_paged_prefill_attention_ex_tree_validated(
                    q_cur,
                    k_pool,
                    v_pool,
                    k_scale,
                    v_scale,
                    bt_1d,
                    ws,
                    Some(rel_bias),
                    rel_bias_w,
                    gate_sink,
                    want_lse,
                    r0.first_logical_position as i32,
                    splits as i32,
                    Pass::Verify.max_splits() as i32,
                    bs_i32,
                    n_q_i32,
                    n_kv_i32,
                    hd_i32,
                    swa_i32,
                    rel_extent_i32,
                    kv_dtype,
                    use_int8_q,
                    scale,
                    *tree_rows,
                    Some(group_meta.live_blocks),
                    block_table_validated,
                )?;
                *ws = ws_next;
                Ok((out, lse))
            } else {
                // Dispatch each lane independently using its persistent per-lane MPP workspace
                // (ZERO `MxArray::zeros` inside the 48-visit loop!) so MPP-eligible lanes run the
                // exact same `inkling2_paged_prefill_attention` (`Pass::Verify`, including
                // `use_int8_q`) as when solo, while non-MPP peer lanes run `inkling2_paged_attention`
                // identically to solo execution without forcing long-context peers onto fallback!
                let mut lane_outs = Vec::with_capacity(ragged_rows.len());
                let mut lane_lses =
                    Vec::with_capacity(if want_lse { ragged_rows.len() } else { 0 });
                let rb_ext = rel_bias.shape_at(2)?;
                let q_dim = (num_heads * head_dim) as i64;
                for (lane_idx, r) in ragged_rows.iter().enumerate() {
                    let row_start = cu_seqlens_q[lane_idx] as i64;
                    let row_end = cu_seqlens_q[lane_idx + 1] as i64;
                    let q_lane = q_cur.slice(
                        &[row_start, 0, 0],
                        &[row_end, num_heads as i64, head_dim as i64],
                    )?;
                    let rb_lane =
                        rel_bias.slice(&[row_start, 0, 0], &[row_end, num_heads as i64, rb_ext])?;
                    let tree_lane_owned = tree_rows
                        .map(|tr| tr.slice(&[row_start, 0], &[row_end, 2]))
                        .transpose()?;
                    let tree_lane = tree_lane_owned.as_ref();
                    let lane_live_blocks = Some(group_meta.per_seq_live_blocks[lane_idx]);
                    let gs_lane_owned = match gate_sink {
                        Some((g, s)) => {
                            let g_lane = if g.ndim()? == 2 {
                                g.slice(&[row_start, 0], &[row_end, q_dim])?
                            } else {
                                g.slice(
                                    &[row_start, 0, 0],
                                    &[row_end, num_heads as i64, head_dim as i64],
                                )?
                            };
                            let s_lane = s.slice(&[row_start, 0], &[row_end, num_heads as i64])?;
                            Some((g_lane, s_lane))
                        }
                        None => None,
                    };
                    let gs_lane = gs_lane_owned.as_ref().map(|(g, s)| (g, s));
                    let lane_mpp = if is_local {
                        lane_uses_swa_mpp_verify(r, true)
                    } else {
                        lane_uses_mpp_verify(r, true)
                    };
                    let (out_l, lse_l) = if lane_mpp {
                        let bt_1d = &group_meta.per_seq_block_tables_1d[lane_idx];
                        let splits = inkling2_verify_split_count(
                            r.query_len,
                            r.first_logical_position,
                            swa_u32,
                            page_block_size,
                            cores,
                        );
                        let use_int8_q = inkling2_use_int8_queries(
                            kv_dtype,
                            *int8_q_from,
                            r.query_len,
                            r.first_logical_position,
                            swa_u32,
                            page_block_size,
                            splits,
                        );
                        let ws = mpp_workspaces
                            .get_mut(lane_idx)
                            .and_then(Option::as_mut)
                            .ok_or_else(|| {
                                Error::from_reason(format!(
                                    "Inkling2 paged verify: missing persistent MPP workspace for lane {lane_idx}"
                                ))
                            })?;
                        let (out_l, lse_l, ws_next) =
                            inkling2_paged_prefill_attention_ex_tree_validated(
                                &q_lane,
                                k_pool,
                                v_pool,
                                k_scale,
                                v_scale,
                                bt_1d,
                                ws,
                                Some(&rb_lane),
                                rel_bias_w,
                                gs_lane,
                                want_lse,
                                r.first_logical_position as i32,
                                splits as i32,
                                Pass::Verify.max_splits() as i32,
                                bs_i32,
                                n_q_i32,
                                n_kv_i32,
                                hd_i32,
                                swa_i32,
                                rel_extent_i32,
                                kv_dtype,
                                use_int8_q,
                                scale,
                                tree_lane,
                                lane_live_blocks,
                                block_table_validated,
                            )?;
                        *ws = ws_next;
                        (out_l, lse_l)
                    } else {
                        let owned_fallback;
                        let (bt_lane, sl_lane, cu_lane) = if let Some((bt, sl, cu)) = group_meta
                            .per_seq_fallback_meta
                            .get(lane_idx)
                            .and_then(Option::as_ref)
                        {
                            (bt, sl, cu)
                        } else {
                            let bt_1d = &group_meta.per_seq_block_tables_1d[lane_idx];
                            owned_fallback = (
                                bt_1d.reshape(&[1, bt_1d.shape_at(0)?])?,
                                MxArray::from_int32(
                                    &[(r.first_logical_position + r.query_len) as i32],
                                    &[1],
                                )?,
                                MxArray::from_int32(&[0, r.query_len as i32], &[2])?,
                            );
                            (&owned_fallback.0, &owned_fallback.1, &owned_fallback.2)
                        };
                        inkling2_paged_attention_ex_tree_validated(
                            &q_lane,
                            k_pool,
                            v_pool,
                            bt_lane,
                            sl_lane,
                            cu_lane,
                            k_scale,
                            v_scale,
                            Some(&rb_lane),
                            rel_bias_w,
                            gs_lane,
                            want_lse,
                            scale,
                            swa_i32,
                            rel_extent_i32,
                            bs_i32,
                            n_q_i32,
                            n_kv_i32,
                            hd_i32,
                            kv_dtype,
                            None,
                            tree_lane,
                            lane_live_blocks,
                            block_table_validated,
                        )?
                    };
                    lane_outs.push(out_l);
                    if let Some(l) = lse_l {
                        lane_lses.push(l);
                    }
                }
                let out_refs: Vec<&MxArray> = lane_outs.iter().collect();
                let out_cat = MxArray::concatenate_many(out_refs, Some(0))?;
                let lse_cat = if want_lse {
                    let lse_refs: Vec<&MxArray> = lane_lses.iter().collect();
                    Some(MxArray::concatenate_many(lse_refs, Some(0))?)
                } else {
                    None
                };
                Ok((out_cat, lse_cat))
            }
        }
        _ => inkling2_paged_attention_ex_tree_validated(
            q_cur,
            k_pool,
            v_pool,
            &group_meta.block_table_2d,
            &group_meta.seq_lens,
            &group_meta.cu_seqlens_q,
            k_scale,
            v_scale,
            Some(rel_bias),
            rel_bias_w,
            gate_sink,
            want_lse,
            scale,
            swa_i32,
            rel_extent_i32,
            bs_i32,
            n_q_i32,
            n_kv_i32,
            hd_i32,
            kv_dtype,
            None,
            mode.tree_rows(),
            Some(group_meta.live_blocks),
            block_table_validated,
        ),
    }
}

/// Legacy wrapper returning `(attn_o, lse)` without fused gate/sink or on-the-fly rel_bias
/// (used by unit parity tests).
#[cfg(feature = "test-hooks")]
#[allow(clippy::too_many_arguments)]
pub fn dispatch_paged_attention_kernel(
    q_cur: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    rel_bias: &MxArray,
    group_meta: &GroupAttentionMeta,
    kv_dtype: Inkling2KvDtype,
    mode: &PagedWaveMode<'_>,
    cu_seqlens_q: &[usize],
    is_local: bool,
    sliding_window: usize,
    rel_extent: usize,
    page_block_size: u32,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    mpp_workspaces: &mut [Option<MxArray>],
) -> Result<(MxArray, MxArray)> {
    let (out, lse) = dispatch_paged_attention_kernel_ex(
        q_cur,
        k_pool,
        v_pool,
        k_scale,
        v_scale,
        rel_bias,
        None,
        None,
        true,
        group_meta,
        kv_dtype,
        mode,
        cu_seqlens_q,
        is_local,
        sliding_window,
        rel_extent,
        page_block_size,
        num_heads,
        num_kv_heads,
        head_dim,
        mpp_workspaces,
    )?;
    let lse =
        lse.ok_or_else(|| Error::from_reason("dispatch_paged_attention_kernel missing lse"))?;
    Ok((out, lse))
}

/// Paged self-attention using Pass 3 fused Metal kernels (`inkling2_qr_clip`,
/// `inkling2_sconv_k4_kv_prep_paged` fusing ShortConv + L2-clip/RMSNorm + PagedKVWrite,
/// `inkling2_paged_prefill_attention` / `inkling2_paged_attention` with on-the-fly `rel_bias` dot
/// and fused strided `gate_sink` epilogue, and `inkling2_oproj_sconv_k4_ragged_attn_res_tree`
/// fusing `o_proj` + `attn_post_conv` + FP32 residual + Q=1 MLP Block AttnRes [+ FFN RMSNorm]!).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn forward_attention_paged(
    attn: &super::attention::Inkling2Attention,
    x_q: &MxArray,
    x_k_v: Option<(&MxArray, &MxArray)>,
    residual: Option<&MxArray>,
    mlp_attn_res: Option<MlpAttnResSpec<'_>>,
    phys_layer_ord: u32,
    adapter: &mut PagedKVCacheAdapter,
    group_meta: &GroupAttentionMeta,
    kv_dtype: Inkling2KvDtype,
    page_block_size: u32,
    mode: &PagedWaveMode<'_>,
    cu_seqlens_q: &[usize],
    global_tau: Option<&MxArray>,
    visit_convs_in: &[&VisitShortConvState],
    mut visit_tapes: Option<&mut [&mut VisitShortConvTape]>,
    mpp_workspaces: &mut [Option<MxArray>],
) -> Result<(MxArray, Option<MxArray>, NextAttnConvs)> {
    let t_i64 = x_q.shape_at(0)?;
    let act_dtype = x_q.dtype()?;
    let q_dim = (attn.num_heads * attn.head_dim) as i64;
    let num_seqs = visit_convs_in.len();

    // 1 & 2. Projections (fused `QRGKV`/`QRG` + `sink_proj` + Global dynamic ShortConv tap projections!)
    let (q_raw, r_raw, gate_raw, k_raw, v_raw, sink_raw, dyn_k, dyn_v) =
        attn.project_qrgkv_sink_and_dyn_conv(x_q, x_k_v)?;

    let tau_opt = if !attn.is_local { global_tau } else { None };
    let cu_arr = Some(&group_meta.cu_seqlens_q);
    let tree_rows = mode.tree_rows();
    let mut next_kv_single: Option<(MxArray, MxArray)> = None;
    let mut next_kv_multi: Vec<(MxArray, MxArray)> = Vec::new();

    // 3, 4, 5, 6, 7 & 8. 40-core parallel QR+KV+Write fusion + Paged Attention:
    // On the fused path, dispatch attention DIRECTLY on `(&kp_out, &vp_out, ks_attn, vs_attn)`
    // BEFORE moving them into `adapter.commit_native_fused_write(...)`, eliminating 4 pool
    // handle clones + 4 drops (384 FFI calls/step) with zero extra adapter overhead!
    let mut fused_y_3d: Option<MxArray> = None;
    {
        let all_non_empty = num_seqs > 0
            && cu_seqlens_q.len() == num_seqs + 1
            && (0..num_seqs).all(|s| cu_seqlens_q[s + 1] > cu_seqlens_q[s]);
        if act_dtype == DType::BFloat16
            && all_non_empty
            && crate::engine::persistence::paged_kv_backend_available()
            && k_raw.dtype()? == DType::BFloat16
            && v_raw.dtype()? == DType::BFloat16
            && attn.k_conv.shape_at(1)? == 4
            && attn.v_conv.shape_at(1)? == 4
            && let Some((ref slot_mapping, total_queries)) = group_meta.write_slot_mapping
            && i64::from(total_queries) == t_i64
            && let Ok((k_pool_in, v_pool_in, k_scale_in, v_scale_in, kv_mode)) =
                adapter.native_fused_write_pool_arrays(phys_layer_ord)
        {
            let kv_dim = (attn.num_kv_heads * attn.head_dim) as i64;
            if let Some(ts) = visit_tapes.as_deref_mut() {
                if num_seqs == 1 {
                    ts[0].set_k_full(visit_convs_in[0].k.clone(), k_raw.clone());
                    ts[0].set_v_full(visit_convs_in[0].v.clone(), v_raw.clone());
                } else {
                    for (seq_idx, (vc, vt)) in visit_convs_in.iter().zip(ts.iter_mut()).enumerate()
                    {
                        let start = cu_seqlens_q[seq_idx] as i64;
                        let end = cu_seqlens_q[seq_idx + 1] as i64;
                        vt.set_k_lazy(vc.k.clone(), k_raw.clone(), start, end);
                        vt.set_v_lazy(vc.v.clone(), v_raw.clone(), start, end);
                    }
                }
            }
            let cu_opt = if num_seqs > 1 { cu_arr } else { None };
            let (q_out, r_out, kp_out, vp_out, ks_out, vs_out, kh_out, vh_out) = if num_seqs <= 4 {
                let kh_refs: Vec<&MxArray> = visit_convs_in.iter().map(|vc| &vc.k).collect();
                let vh_refs: Vec<&MxArray> = visit_convs_in.iter().map(|vc| &vc.v).collect();
                inkling2_qr_clip_sconv_k4_kv_prep_paged_tree(
                    &q_raw,
                    &r_raw,
                    &attn.q_clip,
                    &attn.rel_clip,
                    tau_opt,
                    &k_raw,
                    &v_raw,
                    &attn.k_conv,
                    &attn.v_conv,
                    dyn_k.as_ref(),
                    dyn_v.as_ref(),
                    cu_opt,
                    &kh_refs,
                    &vh_refs,
                    &k_pool_in,
                    &v_pool_in,
                    &k_scale_in,
                    &v_scale_in,
                    slot_mapping,
                    num_seqs,
                    false,
                    attn.num_heads,
                    attn.num_kv_heads,
                    attn.head_dim,
                    attn.d_rel,
                    page_block_size as usize,
                    kv_mode,
                    attn.qk_l2_clip_threshold as f32,
                    attn.rel_l2_clip_threshold as f32,
                    attn.rms_norm_eps,
                    1e-6,
                    true,
                    tree_rows,
                )?
            } else {
                let kh_refs: Vec<&MxArray> = visit_convs_in.iter().map(|vc| &vc.k).collect();
                let vh_refs: Vec<&MxArray> = visit_convs_in.iter().map(|vc| &vc.v).collect();
                let kh_p = MxArray::stack(kh_refs, Some(0))?;
                let vh_p = MxArray::stack(vh_refs, Some(0))?;
                inkling2_qr_clip_sconv_k4_kv_prep_paged_tree(
                    &q_raw,
                    &r_raw,
                    &attn.q_clip,
                    &attn.rel_clip,
                    tau_opt,
                    &k_raw,
                    &v_raw,
                    &attn.k_conv,
                    &attn.v_conv,
                    dyn_k.as_ref(),
                    dyn_v.as_ref(),
                    cu_opt,
                    &[&kh_p],
                    &[&vh_p],
                    &k_pool_in,
                    &v_pool_in,
                    &k_scale_in,
                    &v_scale_in,
                    slot_mapping,
                    num_seqs,
                    true,
                    attn.num_heads,
                    attn.num_kv_heads,
                    attn.head_dim,
                    attn.d_rel,
                    page_block_size as usize,
                    kv_mode,
                    attn.qk_l2_clip_threshold as f32,
                    attn.rel_l2_clip_threshold as f32,
                    attn.rms_norm_eps,
                    1e-6,
                    true,
                    tree_rows,
                )?
            };

            let precomp_rel_bias;
            let (rel_arg, rel_w_arg) = if attn.d_rel == 16 && attn.rel_extent > 0 {
                (&r_out, Some(&attn.rel_bias_w))
            } else {
                precomp_rel_bias = r_out.matmul(&attn.rel_bias_t)?;
                (&precomp_rel_bias, None)
            };
            let (ks_attn, vs_attn) = if kv_mode == 0 {
                (&ks_out, &vs_out)
            } else {
                (&k_scale_in, &v_scale_in)
            };
            let (y_3d, _) = dispatch_paged_attention_kernel_ex(
                &q_out,
                &kp_out,
                &vp_out,
                ks_attn,
                vs_attn,
                rel_arg,
                rel_w_arg,
                Some((&gate_raw, &sink_raw)),
                false,
                group_meta,
                kv_dtype,
                mode,
                cu_seqlens_q,
                attn.is_local,
                attn.sliding_window,
                attn.rel_extent,
                page_block_size,
                attn.num_heads,
                attn.num_kv_heads,
                attn.head_dim,
                mpp_workspaces,
            )?;
            adapter
                .commit_native_fused_write(phys_layer_ord, kp_out, vp_out, ks_out, vs_out)
                .map_err(Error::from_reason)?;
            if num_seqs == 1 {
                next_kv_single = Some((kh_out, vh_out));
            } else {
                next_kv_multi.reserve(num_seqs);
                for seq_idx in 0..num_seqs {
                    let s_i64 = seq_idx as i64;
                    let k_s = kh_out
                        .slice(&[s_i64, 0, 0], &[s_i64 + 1, 3, kv_dim])?
                        .squeeze(Some(&[0]))?;
                    let v_s = vh_out
                        .slice(&[s_i64, 0, 0], &[s_i64 + 1, 3, kv_dim])?
                        .squeeze(Some(&[0]))?;
                    next_kv_multi.push((k_s, v_s));
                }
            }
            fused_y_3d = Some(y_3d);
        }
    }

    let y_3d = if let Some(y_3d) = fused_y_3d {
        y_3d
    } else {
        let (q_cur, r_for_rel) = inkling2_qr_clip(
            &q_raw,
            &r_raw,
            &attn.q_clip,
            &attn.rel_clip,
            tau_opt,
            attn.num_heads,
            attn.head_dim,
            attn.d_rel,
            attn.qk_l2_clip_threshold as f32,
            attn.rel_l2_clip_threshold as f32,
            1e-6,
            DType::BFloat16,
            act_dtype == DType::BFloat16,
        )?;
        let (k_cur, v_cur) = if num_seqs == 1 {
            let mut new_k = visit_convs_in[0].k.clone();
            let mut new_v = visit_convs_in[0].v.clone();
            let kv_pair = {
                let mut kh = [&mut new_k];
                let mut vh = [&mut new_v];
                match visit_tapes.as_deref_mut() {
                    Some(ts) => {
                        let (ks, vs) = ts[0].kv_lazy_slots();
                        let mut kt = [ks];
                        let mut vt = [vs];
                        fused_short_conv_kv_prep_taped_tree_targets(
                            &k_raw,
                            &v_raw,
                            &attn.k_conv,
                            &attn.v_conv,
                            dyn_k.as_ref(),
                            dyn_v.as_ref(),
                            &mut kh,
                            &mut vh,
                            cu_seqlens_q,
                            cu_arr,
                            Some(TapeTargets::Lazy(&mut kt)),
                            Some(TapeTargets::Lazy(&mut vt)),
                            attn.num_kv_heads,
                            attn.head_dim,
                            attn.qk_l2_clip_threshold as f32,
                            attn.rms_norm_eps,
                            tree_rows,
                        )?
                    }
                    None => fused_short_conv_kv_prep_taped_tree_targets(
                        &k_raw,
                        &v_raw,
                        &attn.k_conv,
                        &attn.v_conv,
                        dyn_k.as_ref(),
                        dyn_v.as_ref(),
                        &mut kh,
                        &mut vh,
                        cu_seqlens_q,
                        cu_arr,
                        None,
                        None,
                        attn.num_kv_heads,
                        attn.head_dim,
                        attn.qk_l2_clip_threshold as f32,
                        attn.rms_norm_eps,
                        tree_rows,
                    )?,
                }
            };
            next_kv_single = Some((new_k, new_v));
            kv_pair
        } else {
            let mut new_ks: Vec<MxArray> = visit_convs_in.iter().map(|vc| vc.k.clone()).collect();
            let mut new_vs: Vec<MxArray> = visit_convs_in.iter().map(|vc| vc.v.clone()).collect();
            let kv_pair = {
                let mut kh: Vec<&mut MxArray> = new_ks.iter_mut().collect();
                let mut vh: Vec<&mut MxArray> = new_vs.iter_mut().collect();
                match visit_tapes.as_deref_mut() {
                    Some(ts) => {
                        let mut kt: Vec<LazyTapeSlot<'_>> = Vec::with_capacity(ts.len());
                        let mut vt: Vec<LazyTapeSlot<'_>> = Vec::with_capacity(ts.len());
                        for t_slot in ts.iter_mut() {
                            let (ks, vs) = t_slot.kv_lazy_slots();
                            kt.push(ks);
                            vt.push(vs);
                        }
                        fused_short_conv_kv_prep_taped_tree_targets(
                            &k_raw,
                            &v_raw,
                            &attn.k_conv,
                            &attn.v_conv,
                            dyn_k.as_ref(),
                            dyn_v.as_ref(),
                            &mut kh,
                            &mut vh,
                            cu_seqlens_q,
                            cu_arr,
                            Some(TapeTargets::Lazy(&mut kt)),
                            Some(TapeTargets::Lazy(&mut vt)),
                            attn.num_kv_heads,
                            attn.head_dim,
                            attn.qk_l2_clip_threshold as f32,
                            attn.rms_norm_eps,
                            tree_rows,
                        )?
                    }
                    None => fused_short_conv_kv_prep_taped_tree_targets(
                        &k_raw,
                        &v_raw,
                        &attn.k_conv,
                        &attn.v_conv,
                        dyn_k.as_ref(),
                        dyn_v.as_ref(),
                        &mut kh,
                        &mut vh,
                        cu_seqlens_q,
                        cu_arr,
                        None,
                        None,
                        attn.num_kv_heads,
                        attn.head_dim,
                        attn.qk_l2_clip_threshold as f32,
                        attn.rms_norm_eps,
                        tree_rows,
                    )?,
                }
            };
            next_kv_multi = new_ks.into_iter().zip(new_vs).collect();
            kv_pair
        };

        match mode {
            PagedWaveMode::Single {
                seq_id,
                first_pos,
                floor,
                ..
            } => {
                adapter
                    .activate_request(*seq_id)
                    .map_err(Error::from_reason)?;
                adapter
                    .update_keys_values_native_recorded(
                        phys_layer_ord,
                        &k_cur,
                        &v_cur,
                        *first_pos,
                        *floor,
                    )
                    .map_err(Error::from_reason)?;
            }
            PagedWaveMode::BatchedDecode { planned_rows } => {
                adapter
                    .update_keys_values_native_batched(phys_layer_ord, &k_cur, &v_cur, planned_rows)
                    .map_err(Error::from_reason)?;
            }
            PagedWaveMode::RaggedVerify { ragged_rows, .. } => {
                if let Some((ref slot_mapping, total_queries)) = group_meta.write_slot_mapping {
                    adapter
                        .update_keys_values_native_with_slot_mapping(
                            phys_layer_ord,
                            &k_cur,
                            &v_cur,
                            slot_mapping,
                            total_queries,
                        )
                        .map_err(Error::from_reason)?;
                } else {
                    adapter
                        .update_keys_values_native_ragged(
                            phys_layer_ord,
                            &k_cur,
                            &v_cur,
                            ragged_rows,
                        )
                        .map_err(Error::from_reason)?;
                }
            }
        }

        let k_pool = adapter
            .key_pool_array(phys_layer_ord)
            .map_err(Error::from_reason)?;
        let v_pool = adapter
            .value_pool_array(phys_layer_ord)
            .map_err(Error::from_reason)?;
        let (k_scale, v_scale) = adapter
            .scale_pool_arrays(phys_layer_ord)
            .map_err(Error::from_reason)?;

        let precomp_rel_bias;
        let (rel_arg, rel_w_arg) = if attn.d_rel == 16 && attn.rel_extent > 0 {
            (&r_for_rel, Some(&attn.rel_bias_w))
        } else {
            precomp_rel_bias = r_for_rel.matmul(&attn.rel_bias_t)?;
            (&precomp_rel_bias, None)
        };

        let (y_3d, _) = dispatch_paged_attention_kernel_ex(
            &q_cur,
            &k_pool,
            &v_pool,
            &k_scale,
            &v_scale,
            rel_arg,
            rel_w_arg,
            Some((&gate_raw, &sink_raw)),
            false,
            group_meta,
            kv_dtype,
            mode,
            cu_seqlens_q,
            attn.is_local,
            attn.sliding_window,
            attn.rel_extent,
            page_block_size,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            mpp_workspaces,
        )?;
        y_3d
    };

    // 9. Fused `o_proj` (Sym-Q8_0 or BF16) + static `attn_post_conv` (+ optional FP32 residual
    //    + Q=1 MLP Block AttnRes [+ optional FFN RMSNorm] on Metal + optional rollback tape) in
    //    1 MLX primitive directly on 3D `y_3d`!
    //    On CUDA SM80+ (`T <= 32`, `num_seqs in 1..=4`, `q_dim == 3072`, `post_conv[0] == 2304`,
    //    linear & tree), dispatches `inkling2_oproj_sconv_k4_ragged_tree` (`mlp_attn_res = None`)
    //    with clean fallback if native returns false, saving 48 launches & 48 `[T, 2304]` DRAM
    //    round-trips per wave!
    #[cfg(not(target_os = "macos"))]
    let _ = mlp_attn_res;
    {
        use crate::models::quantized_linear::LinearProj;
        let all_non_empty = num_seqs > 0
            && cu_seqlens_q.len() == num_seqs + 1
            && (0..num_seqs).all(|s| cu_seqlens_q[s + 1] > cu_seqlens_q[s]);
        if crate::kernels::inkling2::sm80_available()
            && !crate::accelerator::host_has_metal()
            && all_non_empty
            && (1..=4).contains(&num_seqs)
            && t_i64 >= 1
            && t_i64 <= 32
            && q_dim == 3072
            && y_3d.dtype()? == DType::BFloat16
            && attn.post_conv.dtype()? == DType::Float32
            && attn.post_conv.shape()?.as_ref() == [2304, 4]
            && visit_convs_in.iter().all(|vc| {
                vc.attn_post.dtype().ok() == Some(DType::BFloat16)
                    && vc.attn_post.shape().ok().as_deref() == Some(&[3, 2304])
            })
            && residual.is_none_or(|r| {
                r.dtype().ok() == Some(DType::BFloat16)
                    && r.shape().ok().as_deref() == Some(&[t_i64, 2304])
            })
        {
            let oproj_w_sc: Option<(&MxArray, Option<&MxArray>)> = match &attn.o_proj {
                LinearProj::Quantized(ql) if ql.is_symmetric_q8() && ql.get_biases().is_none() => {
                    Some((ql.get_weight(), Some(ql.get_scales())))
                }
                LinearProj::Standard(lin) if lin.bias_ref().is_none() => {
                    let w = lin.weight_ref();
                    if w.dtype()? == DType::BFloat16 && w.shape()?.as_ref() == [2304, 3072] {
                        Some((w, None))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((w_o, sc_o)) = oproj_w_sc {
                let emit_tape = visit_tapes.is_some();
                let h_refs: Vec<&MxArray> = visit_convs_in.iter().map(|vc| &vc.attn_post).collect();
                let cu_opt = if num_seqs > 1 { cu_arr } else { None };
                if let Ok((out_y, hist_out, tape_out)) = inkling2_oproj_sconv_k4_ragged_tree(
                    &y_3d,
                    w_o,
                    sc_o,
                    &attn.post_conv,
                    cu_opt,
                    residual,
                    &h_refs,
                    num_seqs,
                    false,
                    tree_rows,
                    emit_tape,
                ) {
                    if num_seqs == 1 {
                        if let (Some(ts), Some(rows)) = (visit_tapes.as_deref_mut(), tape_out) {
                            ts[0].set_attn_post_full(visit_convs_in[0].attn_post.clone(), rows);
                        }
                        let (new_k, new_v) = next_kv_single.take().ok_or_else(|| {
                            Error::from_reason(
                                "forward_attention_paged: missing single-seq kv state",
                            )
                        })?;
                        return Ok((out_y, None, NextAttnConvs::Single(new_k, new_v, hist_out)));
                    } else {
                        let d_out = 2304i64;
                        let mut combined = Vec::with_capacity(num_seqs);
                        for (seq_idx, (new_k, new_v)) in next_kv_multi.into_iter().enumerate() {
                            let s_i64 = seq_idx as i64;
                            let new_ap = hist_out
                                .slice(&[s_i64, 0, 0], &[s_i64 + 1, 3, d_out])?
                                .squeeze(Some(&[0]))?;
                            combined.push((new_k, new_v, new_ap));
                        }
                        if let (Some(ts), Some(rows_all)) = (visit_tapes.as_deref_mut(), tape_out) {
                            for (seq_idx, (vc, vt)) in
                                visit_convs_in.iter().zip(ts.iter_mut()).enumerate()
                            {
                                let start = cu_seqlens_q[seq_idx] as i64;
                                let end = cu_seqlens_q[seq_idx + 1] as i64;
                                vt.set_attn_post_lazy(
                                    vc.attn_post.clone(),
                                    rows_all.clone(),
                                    start,
                                    end,
                                );
                            }
                        }
                        return Ok((out_y, None, NextAttnConvs::Multi(combined)));
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        use crate::models::quantized_linear::LinearProj;
        let all_non_empty = num_seqs > 0
            && cu_seqlens_q.len() == num_seqs + 1
            && (0..num_seqs).all(|s| cu_seqlens_q[s + 1] > cu_seqlens_q[s]);
        if all_non_empty
            && y_3d.dtype()? == DType::BFloat16
            && super::kernels::metal_is_available()
            && attn.post_conv.shape_at(1)? == 4
        {
            let is_nax = super::kernels::metal_is_nax_available();
            let oproj_w_sc: Option<(&MxArray, Option<&MxArray>)> = match &attn.o_proj {
                LinearProj::Quantized(ql)
                    if ql.is_symmetric_q8()
                        && q_dim % 32 == 0
                        && t_i64 >= 1
                        && t_i64 <= if is_nax { 2048 } else { 32 } =>
                {
                    Some((ql.get_weight(), Some(ql.get_scales())))
                }
                LinearProj::Standard(lin)
                    if lin.bias_ref().is_none()
                        && q_dim % 4 == 0
                        && t_i64 >= 1
                        && t_i64 <= if is_nax { 1024 } else { 32 } =>
                {
                    let w = lin.weight_ref();
                    if w.dtype()? == DType::BFloat16 && w.shape_at(0)? >= 256 {
                        Some((w, None))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((w_o, sc_o)) = oproj_w_sc {
                let emit_tape = visit_tapes.is_some();
                let fuse_mlp_ar = mlp_attn_res.filter(|spec| spec.frozen_sources.len() <= 7);
                if num_seqs == 1 {
                    let hist_before = if emit_tape {
                        Some(visit_convs_in[0].attn_post.clone())
                    } else {
                        None
                    };
                    let h_refs = [&visit_convs_in[0].attn_post];
                    let (out_y, hist_out, ar_out_opt, tape_out) = if let Some(spec) = fuse_mlp_ar {
                        let mut frozen_arr = [&y_3d; 7];
                        for (i, s) in spec.frozen_sources.iter().enumerate() {
                            frozen_arr[i] = s;
                        }
                        let (y, h, ar, tape) = inkling2_oproj_sconv_k4_ragged_attn_res_tree(
                            &y_3d,
                            w_o,
                            sc_o,
                            &attn.post_conv,
                            None,
                            residual,
                            &h_refs,
                            1,
                            false,
                            tree_rows,
                            &frozen_arr[..spec.frozen_sources.len()],
                            spec.query,
                            spec.norm_weight,
                            ATTN_RES_EPS,
                            spec.norm_eps,
                            spec.out_dtype,
                            emit_tape,
                        )?;
                        (y, h, Some(ar), tape)
                    } else {
                        let (y, h, tape) = inkling2_oproj_sconv_k4_ragged_tree(
                            &y_3d,
                            w_o,
                            sc_o,
                            &attn.post_conv,
                            None,
                            residual,
                            &h_refs,
                            1,
                            false,
                            tree_rows,
                            emit_tape,
                        )?;
                        (y, h, None, tape)
                    };
                    if let (Some(ts), Some(hb), Some(rows)) = (visit_tapes, hist_before, tape_out) {
                        ts[0].set_attn_post_full(hb, rows);
                    }
                    let (new_k, new_v) = next_kv_single.take().ok_or_else(|| {
                        Error::from_reason("forward_attention_paged: missing single-seq kv state")
                    })?;
                    return Ok((
                        out_y,
                        ar_out_opt,
                        NextAttnConvs::Single(new_k, new_v, hist_out),
                    ));
                } else {
                    let hist_befores: Vec<MxArray> = if emit_tape {
                        visit_convs_in
                            .iter()
                            .map(|vc| vc.attn_post.clone())
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let d_out = attn.post_conv.shape_at(0)?;
                    let (out_y, hist_out, ar_out_opt, tape_out) = if let Some(spec) = fuse_mlp_ar {
                        let mut frozen_arr = [&y_3d; 7];
                        for (i, s) in spec.frozen_sources.iter().enumerate() {
                            frozen_arr[i] = s;
                        }
                        let frozen_refs = &frozen_arr[..spec.frozen_sources.len()];
                        let (y, h, ar, tape) = if num_seqs <= 4 {
                            let h_refs: Vec<&MxArray> =
                                visit_convs_in.iter().map(|vc| &vc.attn_post).collect();
                            inkling2_oproj_sconv_k4_ragged_attn_res_tree(
                                &y_3d,
                                w_o,
                                sc_o,
                                &attn.post_conv,
                                cu_arr,
                                residual,
                                &h_refs,
                                num_seqs,
                                false,
                                tree_rows,
                                frozen_refs,
                                spec.query,
                                spec.norm_weight,
                                ATTN_RES_EPS,
                                spec.norm_eps,
                                spec.out_dtype,
                                emit_tape,
                            )?
                        } else {
                            let h_refs: Vec<&MxArray> =
                                visit_convs_in.iter().map(|vc| &vc.attn_post).collect();
                            let packed = MxArray::stack(h_refs, Some(0))?;
                            inkling2_oproj_sconv_k4_ragged_attn_res_tree(
                                &y_3d,
                                w_o,
                                sc_o,
                                &attn.post_conv,
                                cu_arr,
                                residual,
                                &[&packed],
                                num_seqs,
                                true,
                                tree_rows,
                                frozen_refs,
                                spec.query,
                                spec.norm_weight,
                                ATTN_RES_EPS,
                                spec.norm_eps,
                                spec.out_dtype,
                                emit_tape,
                            )?
                        };
                        (y, h, Some(ar), tape)
                    } else {
                        let (y, h, tape) = if num_seqs <= 4 {
                            let h_refs: Vec<&MxArray> =
                                visit_convs_in.iter().map(|vc| &vc.attn_post).collect();
                            inkling2_oproj_sconv_k4_ragged_tree(
                                &y_3d,
                                w_o,
                                sc_o,
                                &attn.post_conv,
                                cu_arr,
                                residual,
                                &h_refs,
                                num_seqs,
                                false,
                                tree_rows,
                                emit_tape,
                            )?
                        } else {
                            let h_refs: Vec<&MxArray> =
                                visit_convs_in.iter().map(|vc| &vc.attn_post).collect();
                            let packed = MxArray::stack(h_refs, Some(0))?;
                            inkling2_oproj_sconv_k4_ragged_tree(
                                &y_3d,
                                w_o,
                                sc_o,
                                &attn.post_conv,
                                cu_arr,
                                residual,
                                &[&packed],
                                num_seqs,
                                true,
                                tree_rows,
                                emit_tape,
                            )?
                        };
                        (y, h, None, tape)
                    };
                    let mut combined = Vec::with_capacity(num_seqs);
                    for (seq_idx, (new_k, new_v)) in next_kv_multi.into_iter().enumerate() {
                        let s_i64 = seq_idx as i64;
                        let new_ap = hist_out
                            .slice(&[s_i64, 0, 0], &[s_i64 + 1, 3, d_out])?
                            .squeeze(Some(&[0]))?;
                        combined.push((new_k, new_v, new_ap));
                    }
                    if let (Some(ts), Some(rows_all)) = (visit_tapes, tape_out) {
                        for (seq_idx, (hb, vt)) in
                            hist_befores.into_iter().zip(ts.iter_mut()).enumerate()
                        {
                            let start = cu_seqlens_q[seq_idx] as i64;
                            let end = cu_seqlens_q[seq_idx + 1] as i64;
                            vt.set_attn_post_lazy(hb, rows_all.clone(), start, end);
                        }
                    }
                    return Ok((out_y, ar_out_opt, NextAttnConvs::Multi(combined)));
                }
            }
        }
    }

    let y = y_3d.reshape(&[t_i64, q_dim])?;

    // 9 (fallback). Output projection + fused static `attn_post_conv` (+ optional FP32 residual)
    let proj_out = super::attention::forward_linear_proj_fast(&attn.o_proj, &y)?;
    if num_seqs == 1 {
        let mut new_ap = visit_convs_in[0].attn_post.clone();
        let out_y = {
            let mut hists = [&mut new_ap];
            match visit_tapes {
                Some(ts) => {
                    let mut tapes_arr = [ts[0].attn_post_lazy_slot()];
                    fused_short_conv_ragged_residual_taped_tree_targets(
                        &proj_out,
                        &attn.post_conv,
                        None,
                        residual,
                        None,
                        &mut hists,
                        cu_seqlens_q,
                        cu_arr,
                        Some(TapeTargets::Lazy(&mut tapes_arr)),
                        tree_rows,
                    )?
                }
                None => fused_short_conv_ragged_residual_taped_tree_targets(
                    &proj_out,
                    &attn.post_conv,
                    None,
                    residual,
                    None,
                    &mut hists,
                    cu_seqlens_q,
                    cu_arr,
                    None,
                    tree_rows,
                )?,
            }
        };
        let (new_k, new_v) = next_kv_single.take().ok_or_else(|| {
            Error::from_reason("forward_attention_paged: missing single-seq kv state")
        })?;
        Ok((out_y, None, NextAttnConvs::Single(new_k, new_v, new_ap)))
    } else {
        let mut new_aps: Vec<MxArray> = visit_convs_in
            .iter()
            .map(|vc| vc.attn_post.clone())
            .collect();
        let out_y = {
            let mut post_hists: Vec<&mut MxArray> = new_aps.iter_mut().collect();
            let mut post_tapes_vec: Option<Vec<LazyTapeSlot<'_>>> =
                visit_tapes.map(|ts| ts.iter_mut().map(|vt| vt.attn_post_lazy_slot()).collect());
            fused_short_conv_ragged_residual_taped_tree_targets(
                &proj_out,
                &attn.post_conv,
                None,
                residual,
                None,
                &mut post_hists,
                cu_seqlens_q,
                cu_arr,
                post_tapes_vec.as_deref_mut().map(TapeTargets::Lazy),
                tree_rows,
            )?
        };
        let combined = next_kv_multi
            .into_iter()
            .zip(new_aps)
            .map(|((k, v), ap)| (k, v, ap))
            .collect();
        Ok((out_y, None, NextAttnConvs::Multi(combined)))
    }
}

// ============================================================================
// Engine Trait Wiring: `ChatBackend` + `PagedBackend` for `Inkling2Inner`
// ============================================================================

/// Flat decode stepper for [`ChatBackend::begin_decode`].
pub struct Inkling2FlatDecode<'a> {
    model: &'a mut Inkling2Inner,
}

impl DecodeStep for Inkling2FlatDecode<'_> {
    fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
        if self.model.use_cuda_fast() {
            let mut cache = self
                .model
                .cuda_cache
                .take()
                .ok_or_else(|| Error::from_reason("Inkling2 CUDA decode: cache missing"))?;
            let res = self.model.forward_cuda_ids(
                input_ids,
                None,
                &mut cache,
                None,
                None,
                false,
                super::cuda_forward::CudaLmHeadMode::LogitsF32,
            );
            self.model.cuda_cache = Some(cache);
            let out = res?;
            let logits = out
                .logits_or_tokens
                .ok_or_else(|| Error::from_reason("Inkling2 CUDA decode: missing logits"))?;
            return Ok((logits, false));
        }
        let tok = input_ids.item_at_int32(0)? as u32;
        let mut cache = self
            .model
            .flat_cache
            .take()
            .ok_or_else(|| Error::from_reason("Inkling2 flat decode: cache missing"))?;
        let res = self.model.forward_tokens(&[tok], None, &mut cache);
        self.model.flat_cache = Some(cache);
        let logits = res?;
        Ok((logits, false))
    }

    fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
        if let Some(ref cache) = self.model.cuda_cache {
            let mut pending: Vec<&MxArray> = Vec::with_capacity(cache.visits.len() * 8 + 2);
            pending.push(next_token);
            if budget_forced {
                pending.push(logits);
            }
            cache.collect_pending_state_arrays(&mut pending);
            MxArray::async_eval_arrays(&pending);
            return;
        }
        if budget_forced {
            MxArray::async_eval_arrays(&[next_token, logits]);
        } else {
            MxArray::async_eval_arrays(&[next_token]);
        }
    }

    fn maintain_cache(&mut self, step: i32) {
        if (step + 1) % 256 == 0 {
            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Decode);
        }
    }

    fn end_decode(&mut self) -> Result<()> {
        if let Some(ref cache) = self.model.cuda_cache {
            cache.eval_pending_state()?;
        }
        Ok(())
    }

    fn materialize_final(&mut self, token_id: u32) -> Result<()> {
        if self.model.use_cuda_fast() {
            let mut cache = self.model.cuda_cache.take().ok_or_else(|| {
                Error::from_reason("Inkling2 CUDA materialize_final: cache missing")
            })?;
            let ids = MxArray::from_int32(&[token_id as i32], &[1])?;
            let res = self.model.forward_cuda_ids(
                &ids,
                None,
                &mut cache,
                None,
                None,
                false,
                super::cuda_forward::CudaLmHeadMode::Skip,
            );
            let eval_res = if res.is_ok() {
                cache.eval_pending_state()
            } else {
                Ok(())
            };
            self.model.cuda_cache = Some(cache);
            let _ = res?;
            eval_res?;
            return Ok(());
        }
        let mut cache =
            self.model.flat_cache.take().ok_or_else(|| {
                Error::from_reason("Inkling2 flat materialize_final: cache missing")
            })?;
        let res = self.model.forward_tokens(&[token_id], None, &mut cache);
        self.model.flat_cache = Some(cache);
        let _ = res?;
        Ok(())
    }
}

/// Paged decode stepper for [`PagedBackend::begin_paged_decode`].
pub struct Inkling2PagedDecode<'a> {
    model: &'a mut Inkling2Inner,
    pending_cache_error: Option<String>,
}

#[cfg(any(test, feature = "test-hooks"))]
impl<'a> Inkling2PagedDecode<'a> {
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn new(model: &'a mut Inkling2Inner) -> Self {
        Self {
            model,
            pending_cache_error: None,
        }
    }
}

impl PagedStepModel for Inkling2PagedDecode<'_> {
    const EVAL: EvalPolicy = EvalPolicy::AsyncToken;
    const FINAL_TOKEN_POLICY: FinalTokenPolicy = FinalTokenPolicy::KeepAllOnLength;

    fn paged_step(&mut self, token_id: u32) -> Result<MxArray> {
        let seq_id = self
            .model
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Inkling2 paged decode: runtime missing"))?
            .active_seq;
        let logits_2d = self.model.paged_decode_step(seq_id, token_id)?;
        let vocab = logits_2d.shape()?[1];
        logits_2d.reshape(&[1, 1, vocab])
    }

    fn maintain_cache(&mut self, step: i32) {
        if self.pending_cache_error.is_none()
            && let Some(seq_id) = self.model.paged.as_ref().map(|r| r.active_seq)
            && let Err(e) = self.model.settle_paged_step(seq_id)
        {
            self.pending_cache_error = Some(e.reason);
        }
        crate::array::maybe_clear_cache_for_paged_step(step);
    }

    fn end_decode(&mut self) -> Result<()> {
        if self.pending_cache_error.is_none()
            && let Some(seq_id) = self.model.paged.as_ref().map(|r| r.active_seq)
            && let Err(e) = self.model.settle_paged_step(seq_id)
        {
            self.pending_cache_error = Some(e.reason);
        }
        self.pending_cache_error
            .take()
            .map_or(Ok(()), |e| Err(Error::from_reason(e)))
    }

    fn materialize_final_token(&mut self, token_id: u32) -> Result<()> {
        let (seq_id, first_pos) = {
            let rt = self.model.paged.as_ref().ok_or_else(|| {
                Error::from_reason("Inkling2 paged materialize_final: runtime missing")
            })?;
            let seq_id = rt.active_seq;
            let pos = rt
                .coordinator
                .request_token_count_all(seq_id)
                .map_err(Error::from_reason)?;
            (seq_id, pos)
        };
        let reuse_cache = self
            .model
            .paged
            .as_ref()
            .is_some_and(|rt| rt.seq_reuse_cache(seq_id));
        let has_matching_dflash2 = self.model.dflash2.is_some()
            && matches!(
                self.model.dspark_turn_contexts.get(&seq_id),
                Some(Inkling2DraftContext::Dflash2(dctx))
                    if dctx.committed_len() as u32 == first_pos
            );
        let has_matching_dspark = self.model.cached_image_key.is_none()
            && self.model.dspark.is_some()
            && matches!(
                self.model.dspark_turn_contexts.get(&seq_id),
                Some(Inkling2DraftContext::Dspark(dctx))
                    if dctx.committed_len as u32 == first_pos
            );
        let tap_visits = if has_matching_dflash2 || (reuse_cache && self.model.dflash2.is_some()) {
            self.model
                .dflash2
                .as_ref()
                .map(|d| d.config.target_layers.clone())
                .unwrap_or_default()
        } else if has_matching_dspark {
            self.model
                .dspark
                .as_ref()
                .map(|d| d.config.target_layer_ids.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let (_, step_pos, taps) = self.model.paged_decode_step_with_taps(
            seq_id,
            token_id,
            LogitsOutput::FullSoftcap,
            true,
            &tap_visits,
        )?;
        let _ = self.model.settle_paged_step(seq_id)?;

        // Target KV & ShortConv have already committed `first_pos + 1`: all optional draft-side
        // updates below are strictly best-effort so a draft-only failure never aborts completed
        // generation. On any failure (or missing taps), drop the parked draft context and
        // invalidate the sequence's draft window so no desynchronized draft state survives.
        let drop_draft_state = |model: &mut Inkling2Inner, seq: SeqId| {
            model.dspark_turn_contexts.remove(&seq);
            if let Some(rt) = model.paged.as_mut() {
                rt.invalidate_draft_window(seq);
            }
        };

        if has_matching_dflash2 {
            if taps.is_empty() {
                tracing::warn!(
                    target: "mlx_core::inkling2::paged",
                    seq_id,
                    step_pos,
                    "Inkling2 materialize_final_token: missing DFlash2 taps after target commit; dropping parked draft context and invalidating draft window"
                );
                drop_draft_state(self.model, seq_id);
            } else {
                let draft_res: Result<Option<MxArray>> = (|| {
                    let draft = self.model.dflash2.as_ref().ok_or_else(|| {
                        Error::from_reason("Inkling2 materialize_final: DFlash2 model missing")
                    })?;
                    let Some(Inkling2DraftContext::Dflash2(dctx)) =
                        self.model.dspark_turn_contexts.get_mut(&seq_id)
                    else {
                        return Err(Error::from_reason(
                            "Inkling2 materialize_final: DFlash2 context missing",
                        ));
                    };
                    let fused = dctx.append_taps(draft, &taps, &[token_id])?;
                    dctx.eval_state()?;
                    Ok(fused)
                })();
                match draft_res {
                    Ok(Some(fused)) => {
                        if reuse_cache {
                            self.model
                                .record_fused_to_draft_window_best_effort(seq_id, step_pos, &fused);
                        }
                    }
                    Ok(None) => {
                        if reuse_cache && let Some(rt) = self.model.paged.as_mut() {
                            rt.invalidate_draft_window(seq_id);
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            target: "mlx_core::inkling2::paged",
                            seq_id,
                            step_pos,
                            error = %err,
                            "Inkling2 materialize_final_token: optional DFlash2 draft update failed after target commit; dropping parked draft context and invalidating draft window"
                        );
                        drop_draft_state(self.model, seq_id);
                    }
                }
            }
        } else if has_matching_dspark {
            if taps.is_empty() {
                tracing::warn!(
                    target: "mlx_core::inkling2::paged",
                    seq_id,
                    step_pos,
                    "Inkling2 materialize_final_token: missing DSpark taps after target commit; dropping parked draft context and invalidating draft window"
                );
                drop_draft_state(self.model, seq_id);
            } else {
                let draft_res: Result<()> = (|| {
                    let draft = self.model.dspark.as_ref().ok_or_else(|| {
                        Error::from_reason("Inkling2 materialize_final: DSpark model missing")
                    })?;
                    let Some(Inkling2DraftContext::Dspark(dctx)) =
                        self.model.dspark_turn_contexts.get_mut(&seq_id)
                    else {
                        return Err(Error::from_reason(
                            "Inkling2 materialize_final: DSpark context missing",
                        ));
                    };
                    dctx.append_taps(draft, &taps, 1)?;
                    dctx.eval_state()?;
                    Ok(())
                })();
                if let Err(err) = draft_res {
                    tracing::warn!(
                        target: "mlx_core::inkling2::paged",
                        seq_id,
                        step_pos,
                        error = %err,
                        "Inkling2 materialize_final_token: optional DSpark draft update failed after target commit; dropping parked draft context and invalidating draft window"
                    );
                    drop_draft_state(self.model, seq_id);
                }
            }
        } else if reuse_cache && self.model.dflash2.is_some() {
            if taps.is_empty() {
                if let Some(rt) = self.model.paged.as_mut() {
                    rt.invalidate_draft_window(seq_id);
                }
            } else {
                self.model.record_taps_to_draft_window_best_effort(
                    seq_id,
                    step_pos,
                    &taps,
                    1,
                    "AR materialize_final_token",
                );
            }
        }
        Ok(())
    }
}

/// Prefix priming metadata returned by [`PagedBackend::prime_prefix_state`].
pub struct Inkling2PrefixState {
    pub effective_cached_prefix_len: usize,
    pub suffix_len: usize,
    #[allow(dead_code)]
    pub full_tokens: Vec<u32>,
    pub cache_salt: u64,
    /// `true` only when `prepare_prefix_sync` continued a live in-memory sequence on `seq_id`
    /// (never `true` for cold starts or RAM/SSD `StateStore` restores).
    pub live_continuation: bool,
    /// Whether this turn is allowed to publish checkpoints/states into the shared `StateStore`.
    pub reuse_cache: bool,
    /// `"warm_live"`, `"ram_state"`, `"ssd_state"`, or `"none"`.
    pub match_source: &'static str,
}

impl PagedPrefix for Inkling2PrefixState {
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

/// Inkling2's [`StreamEmitter`]: routes committed token text through
/// [`InklingStreamParser`] so reasoning deltas (`is_reasoning = true`, gated by
/// Per-run stateful detokenizer for token-ID Inkling2 streaming.
///
/// Decodes each contiguous non-marker token run with a fresh
/// `skip_special_tokens = true` decode stream and flushes/resets at every real
/// Inkling2 output marker token ID (resolved via `token_to_id`), so:
/// - ordinary tokens spelling `<|end_message|>` / `<|content_thinking|>` / etc.
///   remain literal payload text with zero `<|` hold-back latency, and
/// - incomplete multi-byte UTF-8 sequences flush within their own block and
///   cannot bleed across marker boundaries into the next block.
struct TokenRunDecoder {
    tokenizer: Arc<mlx_tokenizer::Tokenizer>,
    marker_ids: InklingOutputMarkerIds,
    run_tokens: Vec<u32>,
    run_emitted: String,
    decode_ids: Vec<u32>,
    decode_prefix: String,
    decode_prefix_index: usize,
    stream_broken: bool,
}

impl TokenRunDecoder {
    fn new(tokenizer: Arc<mlx_tokenizer::Tokenizer>) -> Self {
        let marker_ids = InklingOutputMarkerIds::from_hf_tokenizer(&tokenizer);
        Self {
            tokenizer,
            marker_ids,
            run_tokens: Vec::new(),
            run_emitted: String::new(),
            decode_ids: Vec::new(),
            decode_prefix: String::new(),
            decode_prefix_index: 0,
            stream_broken: false,
        }
    }

    fn push_non_marker(&mut self, token_id: u32) -> String {
        self.run_tokens.push(token_id);
        if self.stream_broken {
            return String::new();
        }
        match self.tokenizer.step_decode_stream(
            token_id,
            true,
            &mut self.decode_ids,
            &mut self.decode_prefix,
            &mut self.decode_prefix_index,
        ) {
            Ok(Some(piece)) => {
                if !piece.is_empty() {
                    self.run_emitted.push_str(&piece);
                }
                piece
            }
            Ok(None) => String::new(),
            Err(_) => {
                // Defer remaining run bytes to run-end full decode.
                self.stream_broken = true;
                String::new()
            }
        }
    }

    fn flush_and_reset(&mut self) -> String {
        let tail = if self.run_tokens.is_empty() {
            String::new()
        } else {
            match self.tokenizer.decode(&self.run_tokens, true) {
                Ok(full) => {
                    if let Some(rest) = full.strip_prefix(&self.run_emitted) {
                        rest.to_string()
                    } else {
                        let mut common = 0usize;
                        for (a, b) in self.run_emitted.chars().zip(full.chars()) {
                            if a != b {
                                break;
                            }
                            common += a.len_utf8();
                        }
                        let mut start = common.max(self.run_emitted.len().min(full.len()));
                        while start < full.len() && !full.is_char_boundary(start) {
                            start += 1;
                        }
                        full[start..].to_string()
                    }
                }
                Err(e) => {
                    tracing::warn!("Inkling2StreamEmitter run decode failed: {e}");
                    String::new()
                }
            }
        };
        self.run_tokens.clear();
        self.run_emitted.clear();
        self.decode_ids.clear();
        self.decode_prefix.clear();
        self.decode_prefix_index = 0;
        self.stream_broken = false;
        tail
    }
}

/// `include_reasoning`) and visible content deltas (`is_reasoning = false`) are
/// separated cleanly, while Inkling2 framing markers (`<|message_model|>`,
/// `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`,
/// `<|end_message|>`, `<|content_model_end_sampling|>`), tool-name headers,
/// and raw JSON tool-call payloads are never leaked into streamed chunks.
pub struct Inkling2StreamEmitter {
    parser: InklingStreamParser,
    /// Latched from the turn's `include_reasoning` flag so [`Self::finish`]
    /// applies the same suppression gate to any reasoning tail flushed at EOS.
    include_reasoning: bool,
    /// When `Some`, `on_token_id` matches real output markers by token ID and
    /// decodes non-marker runs with per-run `skip_special_tokens = true`.
    token_decoder: Option<TokenRunDecoder>,
}

impl Inkling2StreamEmitter {
    pub fn new() -> Self {
        Self::with_initial_state(InklingParserState::MessageHeader)
    }

    pub fn with_initial_state(initial_state: InklingParserState) -> Self {
        Self {
            parser: InklingStreamParser::with_initial_state(initial_state),
            include_reasoning: true,
            token_decoder: None,
        }
    }

    pub fn with_tokenizer(tokenizer: Arc<mlx_tokenizer::Tokenizer>) -> Self {
        Self::with_tokenizer_and_state(tokenizer, InklingParserState::MessageHeader)
    }

    pub fn with_tokenizer_and_state(
        tokenizer: Arc<mlx_tokenizer::Tokenizer>,
        initial_state: InklingParserState,
    ) -> Self {
        Self {
            parser: InklingStreamParser::with_initial_state(initial_state),
            include_reasoning: true,
            token_decoder: Some(TokenRunDecoder::new(tokenizer)),
        }
    }

    #[cfg(feature = "test-hooks")]
    pub fn from_prompt_tokens(prompt_tokens: &[u32]) -> Self {
        Self {
            parser: InklingStreamParser::from_prompt_tokens(prompt_tokens),
            include_reasoning: true,
            token_decoder: None,
        }
    }

    fn emit_delta(text: String, is_reasoning: bool, sink: &dyn ChunkSink) {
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
            is_reasoning: Some(is_reasoning),
            prompt_parts: None,
        }));
    }

    fn emit_deltas(
        &self,
        content_delta: String,
        reasoning_delta: String,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        if include_reasoning && !reasoning_delta.is_empty() {
            Self::emit_delta(reasoning_delta, true, sink);
        }
        if !content_delta.is_empty() {
            Self::emit_delta(content_delta, false, sink);
        }
    }
}

impl Default for Inkling2StreamEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamEmitter for Inkling2StreamEmitter {
    fn on_token_id(
        &mut self,
        token_id: u32,
        token_text: &str,
        _is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.include_reasoning = include_reasoning;
        if let Some(ref mut decoder) = self.token_decoder {
            if let Some(marker) = decoder.marker_ids.marker_for(token_id) {
                let tail = decoder.flush_and_reset();
                if !tail.is_empty() {
                    let (content, reasoning, _) = self.parser.push_literal_text(&tail);
                    self.emit_deltas(content, reasoning, include_reasoning, sink);
                }
                let (content, reasoning, _) = self.parser.push_marker(marker);
                self.emit_deltas(content, reasoning, include_reasoning, sink);
            } else {
                let piece = decoder.push_non_marker(token_id);
                if !piece.is_empty() {
                    let (content, reasoning, _) = self.parser.push_literal_text(&piece);
                    self.emit_deltas(content, reasoning, include_reasoning, sink);
                }
            }
            return;
        }
        if let Some(marker) = output_marker_for_token_id(token_id)
            && !token_text.contains(marker)
        {
            if !token_text.is_empty() {
                let (content, reasoning, _) = self.parser.push_text(token_text);
                self.emit_deltas(content, reasoning, include_reasoning, sink);
            }
            let (content, reasoning, _) = self.parser.push_token(token_id, "");
            self.emit_deltas(content, reasoning, include_reasoning, sink);
            return;
        }
        if !token_text.is_empty() {
            let (content, reasoning, _) = self.parser.push_text(token_text);
            self.emit_deltas(content, reasoning, include_reasoning, sink);
        }
    }

    fn on_token_text(
        &mut self,
        token_text: &str,
        _is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.include_reasoning = include_reasoning;
        if token_text.is_empty() {
            return;
        }
        let (content, reasoning, _) = self.parser.push_text(token_text);
        self.emit_deltas(content, reasoning, include_reasoning, sink);
    }

    fn on_residual(
        &mut self,
        residual: &str,
        _is_reasoning: bool,
        include_reasoning: bool,
        sink: &dyn ChunkSink,
    ) {
        self.include_reasoning = include_reasoning;
        if self.token_decoder.is_some() || residual.is_empty() {
            return;
        }
        let (content, reasoning, _) = self.parser.push_text(residual);
        self.emit_deltas(content, reasoning, include_reasoning, sink);
    }

    fn finish(&mut self, result: &ChatResult, sink: &dyn ChunkSink) {
        if let Some(ref mut decoder) = self.token_decoder {
            let tail = decoder.flush_and_reset();
            if !tail.is_empty() {
                let (content, reasoning, _) = self.parser.push_literal_text(&tail);
                self.emit_deltas(content, reasoning, self.include_reasoning, sink);
            }
        }
        let (content_tail, reasoning_tail, _) = self.parser.flush();
        self.emit_deltas(content_tail, reasoning_tail, self.include_reasoning, sink);

        sink.send(Ok(ChatStreamChunk {
            text: result.text.clone(),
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
            text_authoritative: Some(true),
            cached_tokens: Some(result.cached_tokens),
            performance: result.performance.clone(),
            is_reasoning: None,
            prompt_parts: None,
        }));
    }
}

pub fn finalize_inkling2_turn(args: FinalizeArgs<'_>) -> Result<ChatResult> {
    let raw_text = args.tokenizer.decode_sync(args.generated_tokens, false)?;
    let parsed = parse_inkling2_tokens(
        args.generated_tokens,
        args.tokenizer,
        InklingParserState::MessageHeader,
    )?;
    let marker_ids = InklingOutputMarkerIds::from_tokenizer(args.tokenizer);
    let reasoning_tokens =
        count_inkling2_reasoning_tokens_with_ids(args.generated_tokens, &marker_ids) as u32;
    let finish_reason =
        if args.finish_reason == "stop" && parsed.tool_calls.iter().any(|tc| tc.status == "ok") {
            "tool_calls".to_string()
        } else {
            args.finish_reason.to_string()
        };
    Ok(ChatResult {
        text: parsed.text,
        tool_calls: parsed.tool_calls,
        thinking: if args.include_reasoning {
            parsed.thinking
        } else {
            None
        },
        thinking_enabled: args.thinking_enabled,
        num_tokens: args.generated_tokens.len() as u32,
        prompt_tokens: args.prompt_tokens,
        reasoning_tokens,
        reasoning_close: args.reasoning.close_name(),
        reasoning_cut_at: args.reasoning.cut_at,
        reasoning_cycle_period: args.reasoning.cycle_period,
        reasoning_stray_closes: args.reasoning.reported_stray_closes(),
        finish_reason,
        raw_text,
        public_raw_text: None,
        cached_tokens: 0,
        performance: args.performance,
        prompt_parts: None,
    })
}

/// Resolve the effective Inkling2 numeric reasoning effort in `[0.0, 0.99]`.
pub fn resolve_inkling2_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<f64> {
    if let Some(raw_effort) = reasoning_effort {
        parse_reasoning_effort(raw_effort)
            .map_err(|e| Error::from_reason(format!("Inkling2 invalid reasoning_effort: {e}")))
    } else if enable_thinking == Some(false) {
        Ok(0.0)
    } else {
        Ok(crate::tools::inkling::DEFAULT_REASONING_EFFORT)
    }
}

/// Resolve the effective Inkling2 numeric reasoning effort for a turn [`ChatConfig`].
///
/// Validates any explicit `reasoning_effort` first, then clamps to `0.0` when
/// `thinking_token_budget <= 0` so zero-budget requests (e.g. `thinkingBudget = 0`
/// without `reasoning_effort = "none"`, or a server-wide zero budget alongside an
/// explicit effort) render `"Thinking effort level: 0"` instead of prompting Inkling2
/// to emit `<|content_thinking|>` into an immediate `budget = 0` cut loop.
pub fn resolve_inkling2_effort_for_config(config: &ChatConfig) -> Result<f64> {
    let effort = resolve_inkling2_effort(
        crate::engine::resolve_enable_thinking(config),
        config.reasoning_effort.as_deref(),
    )?;
    if config.thinking_token_budget.is_some_and(|b| b <= 0) {
        Ok(0.0)
    } else {
        Ok(effort)
    }
}

/// Whether thinking is enabled for an Inkling2 turn (resolved effort `> 0.0`).
pub fn resolve_inkling2_thinking_enabled(config: &ChatConfig) -> Result<bool> {
    Ok(resolve_inkling2_effort_for_config(config)? > 0.0)
}

fn build_inkling2_render_options_with_effort(
    tools: Option<&[ToolDefinition]>,
    effort: f64,
    cache_salt: Option<u64>,
) -> Result<Inkling2RenderOptions> {
    let specs = match tools {
        Some(defs) => defs
            .iter()
            .map(InklingToolSpec::from_tool_definition)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| {
                Error::from_reason(format!("Inkling2 tool spec conversion failed: {e}"))
            })?,
        None => Vec::new(),
    };
    Ok(Inkling2RenderOptions {
        reasoning_effort: effort,
        tools: specs,
        cache_salt,
        ..Default::default()
    })
}

fn build_inkling2_render_options(
    tools: Option<&[ToolDefinition]>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    cache_salt: Option<u64>,
) -> Result<Inkling2RenderOptions> {
    let effort = resolve_inkling2_effort(enable_thinking, reasoning_effort)?;
    build_inkling2_render_options_with_effort(tools, effort, cache_salt)
}

/// Render `messages` to Inkling2 native wire token IDs matching [`Inkling2Inner::render_prompt`].
///
/// Shared by both [`ChatBackend::render_prompt`] and [`super::model::Inkling2Model::apply_chat_template`]
/// so preflight context sizing, `/v1/messages/count_tokens`, and GPU inference agree identically.
pub fn render_inkling2_prompt(
    tok: &Qwen3Tokenizer,
    messages: &[ChatMessage],
    tools: Option<&[ToolDefinition]>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<Vec<u32>> {
    let opts = build_inkling2_render_options(tools, enable_thinking, reasoning_effort, None)?;
    render_inkling2_chat_messages_to_ids(messages, tok, &opts)
        .map_err(|e| Error::from_reason(format!("Inkling2 prompt render failed: {e}")))
}

/// Render `messages` to Inkling2 native wire token IDs along with structural
/// static-prefix breakpoint offsets matching [`Inkling2Inner::render_prompt_with_breakpoints`].
#[cfg(feature = "test-hooks")]
pub fn render_inkling2_prompt_with_breakpoints(
    tok: &Qwen3Tokenizer,
    messages: &[ChatMessage],
    tools: Option<&[ToolDefinition]>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let opts = build_inkling2_render_options(tools, enable_thinking, reasoning_effort, None)?;
    render_inkling2_chat_messages_to_ids_with_boundaries_and_hints(messages, tok, &opts, &[])
        .map_err(|e| Error::from_reason(format!("Inkling2 prompt render failed: {e}")))
}

/// [`Inkling2Inner::render_prompt_with_breakpoints`] plus the prompt's parts,
/// tallied block by block as the wire is written.
pub(crate) fn render_inkling2_prompt_counted_with_effort(
    tok: &Qwen3Tokenizer,
    messages: &[ChatMessage],
    tools: Option<&[ToolDefinition]>,
    effort: f64,
    hints: Option<&[PrefixBreakpointHint]>,
    cache_salt: Option<u64>,
) -> Result<(
    Vec<u32>,
    Vec<u32>,
    Option<crate::engine::prompt_parts::PendingPromptParts>,
)> {
    use crate::engine::prompt_parts::{PendingPromptParts, PromptRole};
    let opts = build_inkling2_render_options_with_effort(tools, effort, cache_salt)?;
    let (ids, breakpoints, count) =
        crate::tools::inkling::render_inkling2_chat_messages_counted_with_hints(
            messages,
            tok,
            &opts,
            hints.unwrap_or(&[]),
        )
        .map_err(|e| Error::from_reason(format!("Inkling2 prompt render failed: {e}")))?;
    let parts = count.and_then(|(tallies, tool_tokens)| {
        let roles = messages
            .iter()
            .map(|message| PromptRole::of(&message.role))
            .collect();
        let image_messages = messages
            .iter()
            .enumerate()
            .filter(|(_, message)| {
                message
                    .images
                    .as_ref()
                    .is_some_and(|images| !images.is_empty())
            })
            .map(|(index, _)| index)
            .collect();
        PendingPromptParts::new(roles, tallies, image_messages, tool_tokens, 0)
            .filter(|parts| parts.rendered() as usize == ids.len())
    });
    Ok((ids, breakpoints, parts))
}

impl ChatBackend for Inkling2Inner {
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        self.tokenizer
            .clone()
            .ok_or_else(|| Error::from_reason("Inkling2 tokenizer not loaded"))
    }

    fn family_name(&self) -> &'static str {
        "inkling2"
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

    fn has_live_session(&self) -> bool {
        if let Some(ref rt) = self.paged {
            !self.cached_token_history.is_empty()
                || (rt.coordinator.is_live_all(rt.active_seq)
                    && rt.conv_states.contains_key(&rt.active_seq))
        } else {
            self.flat_cache.is_some() || self.cuda_cache.is_some()
        }
    }

    fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
        Ok(CONTENT_MODEL_END_SAMPLING_ID)
    }

    fn policy(&self) -> crate::engine::ThinkingPolicy {
        crate::engine::ThinkingPolicy::OpenTokenHonoring
    }

    fn think_end_for_turn(
        &self,
        config: &ChatConfig,
        tok: &Qwen3Tokenizer,
    ) -> crate::engine::backend::ThinkEndResolution {
        let markers = InklingOutputMarkerIds::from_tokenizer(tok);
        let open_id = markers.content_thinking.unwrap_or(CONTENT_THINKING_ID);
        let close_id = markers.end_message.unwrap_or(END_MESSAGE_ID);
        if crate::engine::params::is_open_token_thinking_disabled(config) {
            return crate::engine::backend::ThinkEndResolution::with_open_token(
                open_id,
                Arc::from([close_id]),
            );
        }
        let mut end = match config.thinking_end_text.as_deref() {
            Some(text) if !text.is_empty() => {
                tok.encode_sync(text, Some(false)).unwrap_or_default()
            }
            _ => Vec::new(),
        };
        if end.last().copied() != Some(close_id) {
            end.push(close_id);
        }
        crate::engine::backend::ThinkEndResolution::with_open_token(open_id, Arc::from(end))
    }

    fn render_prompt(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        let effort = resolve_inkling2_effort_for_config(config)?;
        let cache_salt =
            preserve_thinking.then(|| crate::engine::cache_salt(config.cache_salt.as_deref()));
        let opts =
            build_inkling2_render_options_with_effort(config.tools.as_deref(), effort, cache_salt)?;
        render_inkling2_chat_messages_to_ids(messages, tok, &opts)
            .map_err(|e| Error::from_reason(format!("Inkling2 prompt render failed: {e}")))
    }

    fn render_prompt_with_breakpoints(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let effort = resolve_inkling2_effort_for_config(config)?;
        let cache_salt =
            preserve_thinking.then(|| crate::engine::cache_salt(config.cache_salt.as_deref()));
        let opts =
            build_inkling2_render_options_with_effort(config.tools.as_deref(), effort, cache_salt)?;
        render_inkling2_chat_messages_to_ids_with_boundaries_and_hints(
            messages,
            tok,
            &opts,
            config.prefix_breakpoint_hints.as_deref().unwrap_or(&[]),
        )
        .map_err(|e| Error::from_reason(format!("Inkling2 prompt render failed: {e}")))
    }

    fn render_prompt_counted(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        let effort = resolve_inkling2_effort_for_config(config)?;
        let cache_salt =
            preserve_thinking.then(|| crate::engine::cache_salt(config.cache_salt.as_deref()));
        render_inkling2_prompt_counted_with_effort(
            tok,
            messages,
            config.tools.as_deref(),
            effort,
            config.prefix_breakpoint_hints.as_deref(),
            cache_salt,
        )
    }

    fn prompt_prerenderer(&self) -> Option<crate::engine::prerender::PromptPrerenderer> {
        let tok = self.tokenizer().ok()?;
        Some(crate::engine::prerender::PromptPrerenderer::new(
            tok,
            crate::engine::prerender::PromptDialect::Inkling2,
            self.uses_jinja_continuation(),
            Self::REASONING_CLOSE_TAG,
        ))
    }

    fn set_pending_prefix_breakpoints(&mut self, prompt_tokens: u32, breakpoints: &[u32]) {
        if let Some(seq_id) = self.paged.as_ref().map(|rt| rt.active_seq) {
            self.set_seq_prefix_breakpoints_inner(seq_id, prompt_tokens, breakpoints);
        }
    }

    /// Inkling2 renders chat prompts natively in Rust (`tools/inkling.rs`) rather than through a
    /// Jinja template, so Jinja continuation splicing is disabled. `ChatCmd::SessionContinue` on
    /// image sessions routes directly through `run_paged_multimodal_turn`, where header-only
    /// `probe_image_grid_bytes` + live/`StateStore` `extra_keys` prefix hits skip ViT cleanly and
    /// any history/image divergence falls back to full-media replay.
    fn uses_jinja_continuation(&self) -> bool {
        false
    }

    fn template_history_comparison_tokens<'a>(
        &self,
        tokens: &'a [u32],
    ) -> std::borrow::Cow<'a, [u32]> {
        let Some(ref rt) = self.paged else {
            return std::borrow::Cow::Borrowed(tokens);
        };
        let positions = rt.seq_image_lineage_positions(rt.active_seq);
        if positions.is_empty() {
            return std::borrow::Cow::Borrowed(tokens);
        }
        let pad_positions: HashSet<usize> =
            positions.iter().map(|&(pos, _)| pos as usize).collect();
        let mut collapsed = Vec::with_capacity(tokens.len());
        for (idx, &tok) in tokens.iter().enumerate() {
            if tok == IMAGE_PAD_ID && pad_positions.contains(&idx) {
                continue;
            }
            collapsed.push(tok);
        }
        std::borrow::Cow::Owned(collapsed)
    }

    fn cached_token_history(&self) -> &[u32] {
        &self.cached_token_history
    }

    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        self.prefill_runs.clear();
        self.flat_cache = None;
        self.cuda_cache = None;
        if let Some(ref mut ctx) = self.cuda_dflash2_ctx {
            ctx.reset();
        }
        self.cuda_dspark_ctx = None;
        self.cached_token_history.clear();
        self.cached_image_key = None;
        let _ = self.retract_open_dspark_wave();
        if let Some(ref mut rt) = self.paged {
            rt.cached_paged_image_token_positions.clear();
            rt.pending_multimodal = None;
            if scope == ResetScope::Command {
                self.dspark_turn_contexts.clear();
                self.scheduled_dspark.clear();
                rt.state_store.clear_ram_and_checkpoints();
                rt.coordinator
                    .release_all_and_purge()
                    .map_err(Error::from_reason)?;
                rt.conv_states.clear();
                rt.prev_conv_snapshots.clear();
                rt.block_boundary_conv.clear();
                rt.draft_windows.clear();
                rt.block_boundary_draft_window.clear();
                rt.restored_draft_windows.clear();
                rt.seq_reuse_cache.clear();
                rt.seq_cache_salt.clear();
                rt.seq_image_lineage.clear();
                rt.seq_extra_capture_boundaries.clear();
                rt.dspark_ar_fallback_seqs.clear();
                rt.persistent_mpp_workspaces.clear();
            } else {
                let seq = rt.active_seq;
                self.dspark_turn_contexts.remove(&seq);
                self.scheduled_dspark.seq_lanes.remove(&seq);
                self.scheduled_dspark.peer_tapes.remove(&seq);
                self.scheduled_dspark.sync_decode_limit();
                rt.state_store.clear_seq_checkpoint(seq);
                rt.release_sequence(seq);
            }
        } else {
            self.dspark_turn_contexts.clear();
            self.scheduled_dspark.clear();
        }
        Ok(())
    }

    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        if !reuse_cache {
            return 0;
        }
        let cached = &self.cached_token_history;
        if cached.is_empty() || tokens.len() <= cached.len() || tokens[..cached.len()] != cached[..]
        {
            return 0;
        }
        if let Some(ref rt) = self.paged {
            if rt.coordinator.can_continue_all(rt.active_seq, tokens)
                && rt.conv_states.contains_key(&rt.active_seq)
            {
                return cached.len();
            }
            return 0;
        }
        if self.cached_image_key.is_some() {
            return 0;
        }
        let cache_matches = if self.use_cuda_fast() {
            self.cuda_cache
                .as_ref()
                .is_some_and(|c| c.pos_offset == cached.len())
        } else if let Some(ref cache) = self.flat_cache {
            cache.pos_offset == cached.len()
        } else {
            self.cuda_cache
                .as_ref()
                .is_some_and(|c| c.pos_offset == cached.len())
        };
        if cache_matches { cached.len() } else { 0 }
    }

    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        if self.paged.is_none() {
            if let Some(ref mut ctx) = self.cuda_dflash2_ctx {
                ctx.reset();
            }
            self.cuda_dspark_ctx = None;
            if !args.is_delta {
                self.cached_image_key = None;
            }
        }
        if !crate::models::forward::save_flat_token_history(
            args.save_tokens,
            args.generated_tokens,
            args.finish_reason == "length",
            args.reuse_cache,
            FinalTokenPolicy::KeepAllOnLength,
            &mut self.cached_token_history,
        ) && self.paged.is_none()
        {
            self.flat_cache = None;
            self.cuda_cache = None;
            self.cached_image_key = None;
        }
    }

    fn eval_caches(&self) -> Result<()> {
        if let Some(ref cache) = self.flat_cache {
            cache.eval_state()?;
        }
        if let Some(ref cache) = self.cuda_cache {
            cache.eval_pending_state()?;
        }
        Ok(())
    }

    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        let _ctx = StreamContext::new(stream);
        if self.use_cuda_fast() {
            return self.prefill_cuda_flat(prompt_tokens);
        }
        let mut cache = match self.flat_cache.take() {
            Some(c) => c,
            None => self.new_cache()?,
        };
        let logits_res = self.forward_tokens(prompt_tokens, None, &mut cache);
        self.flat_cache = Some(cache);
        let logits = logits_res?;
        let t = logits.shape()?[0];
        let vocab = logits.shape()?[1];
        logits.slice(&[t - 1, 0], &[t, vocab])
    }

    type Decode<'a>
        = Inkling2FlatDecode<'a>
    where
        Self: 'a;

    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        Ok(Inkling2FlatDecode { model: self })
    }

    fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
        finalize_inkling2_turn(args)
    }

    fn resolve_params(&self, config: &ChatConfig) -> crate::engine::params::ChatParams {
        let mut p = crate::engine::extract_chat_params(config);
        if self.paged.is_some() || self.use_cuda_fast() {
            if let Some(ref draft) = self.dflash2 {
                let max_draft = draft.config.block_size.max(1);
                p.mtp_depth = match config.mtp_depth {
                    Some(d) => (d.max(1) as usize).min(max_draft),
                    None => max_draft,
                };
                p.mtp_adaptive_depth = config.mtp_adaptive_depth.unwrap_or(false);
            } else if let Some(ref draft) = self.dspark {
                let max_draft = if self.paged.is_some() {
                    draft.config.num_draft_tokens()
                } else {
                    super::cuda_spec::clamp_cuda_dspark_max_draft(draft.config.num_draft_tokens())
                };
                p.mtp_depth = match config.mtp_depth {
                    Some(d) => (d.max(1) as usize).min(max_draft),
                    None => max_draft,
                };
                p.mtp_adaptive_depth = match config.mtp_adaptive_depth {
                    Some(enabled) => enabled,
                    None => config.mtp_depth.is_none(),
                };
            }
        }
        p
    }

    fn execution_plan(&self) -> ExecutionPlan {
        let media = if self.vision_encoder.is_some() {
            MediaPlan::with_backend_validation(MediaCapabilities::IMAGES, MediaCapabilities::IMAGES)
        } else {
            MediaPlan::NONE
        };
        let paged_spec = self.paged.is_some() && self.has_speculative_draft();
        let paged_dflash2 = self.paged.is_some() && self.dflash2.is_some();
        let cuda_spec =
            self.paged.is_none() && self.use_cuda_fast() && self.has_speculative_draft();
        let speculative_media = if paged_dflash2 {
            MediaCapabilities::IMAGES
        } else {
            MediaCapabilities::NONE
        };
        let speculative = if paged_spec || cuda_spec {
            Some(SpeculativePlan {
                kind: SpeculativeKind::DraftModel,
                supported_input_media: speculative_media,
                supported_context_media: MediaCapabilities::NONE,
                supports_paged_attention: paged_spec,
                supports_streaming: true,
            })
        } else {
            None
        };
        ExecutionPlan {
            media,
            paged_attention: self.paged.as_ref().map(|_| PagedAttentionPlan {
                supports_delta: true,
            }),
            speculative,
        }
    }

    fn stream_skip_special_tokens(&self) -> bool {
        false
    }

    fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
        match self.tokenizer.as_ref() {
            Some(tok) => Box::new(Inkling2StreamEmitter::with_tokenizer(tok.inner_arc())),
            None => Box::new(Inkling2StreamEmitter::new()),
        }
    }

    fn run_paged_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        match args.plan.decoder {
            crate::engine::plan::DecoderPlan::Speculative(_) => {
                crate::engine::dspark_turn::run_paged_dspark_turn(self, args)
            }
            crate::engine::plan::DecoderPlan::Autoregressive => run_paged_turn(self, args),
        }
    }

    fn run_speculative_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if self.paged.is_some() && self.has_speculative_draft() {
            crate::engine::dspark_turn::run_paged_dspark_turn(self, args)
        } else if self.paged.is_none() && self.use_cuda_fast() && self.has_speculative_draft() {
            crate::engine::dspark_turn::run_flat_dspark_turn(self, args)
        } else {
            Err(Error::from_reason(
                "Inkling2 speculative turn requires paged Metal runtime or CUDA fast path with a loaded draft model",
            ))
        }
    }

    /// Execute an image-bearing turn on the exclusive barrier lane:
    /// - Paged path: header-only grid probe -> `expand_image_tokens_with_spans` -> image-keyed
    ///   `StateStore` / `PrefixRegistry` lookup (`extra_keys`) -> ViT ONLY for images extending
    ///   past `cached_prefix_len` (zero ViT on multi-turn hits!) -> shared `run_paged_dspark_turn`
    ///   (DFlash2) or `run_paged_turn` (AR fallback).
    /// - Flat/CUDA fallback: encodes all images with the PE-Lang ViT, expands `IMAGE_PAD_ID`
    ///   placeholders, prefills on flat/CUDA cache, runs the shared decode loop, and finalizes.
    fn run_multimodal_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if self.paged.is_some() {
            return self.run_paged_multimodal_turn(args);
        }
        let vision = self
            .vision_encoder
            .as_ref()
            .ok_or_else(|| Error::from_reason("Inkling2 vision encoder is not loaded"))?;
        let mut emb_chunks = Vec::with_capacity(args.media.images.len());
        let mut grids = Vec::with_capacity(args.media.images.len());
        for img_bytes in args.media.images {
            let (emb, grid_rows, grid_cols) = vision.encode_image_bytes(img_bytes)?;
            MxArray::eval_arrays_with_context(&[&emb], "inkling2::vision::encode")?;
            emb_chunks.push(emb);
            grids.push((grid_rows, grid_cols));
        }
        let all_emb = if emb_chunks.is_empty() {
            None
        } else if emb_chunks.len() == 1 {
            emb_chunks.pop()
        } else {
            let refs: Vec<&MxArray> = emb_chunks.iter().collect();
            Some(MxArray::concatenate_many(refs, Some(0))?)
        };
        let image_token_counts: Vec<usize> = grids.iter().map(|(r, c)| r * c).collect();
        let expanded_tokens = expand_image_tokens(args.tokens, &image_token_counts)?;
        let (image_key, per_image_digests) =
            crate::engine::compute_image_cache_keys(args.media.images);
        let image_token_positions = crate::engine::map_expanded_image_token_positions(
            &expanded_tokens,
            IMAGE_PAD_ID,
            &image_token_counts,
            &per_image_digests,
        )
        .map_err(Error::from_reason)?;
        let prompt_len = expanded_tokens.len();

        let report_perf = args.params.report_performance || args.params.perf_metrics;
        let mut profiler = crate::decode_profiler::DecodeProfiler::new_for_turn(
            if args.sink.is_some() {
                "chat_vision_stream"
            } else {
                "chat_vision"
            },
            "inkling2",
            args.params.perf_metrics,
            report_perf,
        );
        let generation_stream = Stream::generation();
        let gen_start = if report_perf {
            Some(Instant::now())
        } else {
            None
        };
        let mut first_token_instant: Option<Instant> = None;

        let has_paged = self.paged.is_some();
        let turn_res: Result<TurnOutput> = (|| {
            let first_logits = if let Some(ref mut rt) = self.paged {
                let seq_id = rt.active_seq;
                rt.reset_sequence(seq_id, &self.config)?;
                let _ctx = StreamContext::new(generation_stream);
                let (logits_2d, _) =
                    self.paged_prefill_sequence(seq_id, &expanded_tokens, all_emb.as_ref())?;
                logits_2d.squeeze(Some(&[0]))?
            } else if self.use_cuda_fast() {
                let _ctx = StreamContext::new(generation_stream);
                // Release any prior flat/CUDA KV cache and stale draft context BEFORE allocating
                // the replacement GPU cache to avoid doubling peak KV VRAM.
                self.flat_cache = None;
                self.cuda_cache = None;
                if let Some(ref mut ctx) = self.cuda_dflash2_ctx {
                    ctx.reset();
                }
                self.cuda_dspark_ctx = None;
                self.cached_token_history.clear();
                self.cached_image_key = None;
                let mut cache = self.new_cuda_cache()?;
                let (logits_2d, _) = self.prefill_cuda_tokens(
                    &expanded_tokens,
                    all_emb.as_ref(),
                    &mut cache,
                    None,
                    None,
                )?;
                self.cuda_cache = Some(cache);
                logits_2d.squeeze(Some(&[0]))?
            } else {
                let _ctx = StreamContext::new(generation_stream);
                self.flat_cache = None;
                self.cuda_cache = None;
                if let Some(ref mut ctx) = self.cuda_dflash2_ctx {
                    ctx.reset();
                }
                self.cuda_dspark_ctx = None;
                self.cached_token_history.clear();
                self.cached_image_key = None;
                let mut cache = self.new_cache()?;
                let logits_2d =
                    self.forward_tokens(&expanded_tokens, all_emb.as_ref(), &mut cache)?;
                self.flat_cache = Some(cache);
                let t = logits_2d.shape()?[0];
                let vocab = logits_2d.shape()?[1];
                logits_2d
                    .slice(&[t - 1, 0], &[t, vocab])?
                    .squeeze(Some(&[0]))?
            };

            let close = self.think_end_for_turn(args.config, args.tokenizer);
            let mut reasoning_tracker =
                crate::engine::penalties::ReasoningTracker::from_setup(&args.thinking, &close);
            let first_logits = crate::engine::penalties::apply_suppressed_open_token(
                first_logits,
                &reasoning_tracker,
            )?;
            let y = crate::sampling::sample(&first_logits, args.params.sampling_config)?;
            y.eval();
            crate::array::synchronize();
            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
            let mut turn_streaming = args.sink.map(|_| {
                crate::engine::decode::TurnStreaming::new(
                    self,
                    args.tokenizer.inner(),
                    args.thinking.enabled,
                    self.stream_skip_special_tokens(),
                )
            });
            let mut generated_tokens: Vec<u32> = Vec::new();
            let mut token_history: Vec<u32> = expanded_tokens.clone();
            let mut finish_reason = String::from("length");
            let extra_eos_ids = self.extra_eos_ids();
            let eos_before_emit = self.eos_before_emit();
            let turn_token_observer = self.turn_token_observer();
            let streaming_ctx = turn_streaming
                .as_mut()
                .and_then(|ts| ts.ctx(args.sink, args.cancelled));

            if self.paged.is_some() {
                let mut stepper = self.begin_paged_decode()?;
                crate::engine::decode::run_decode_loop(
                    &mut stepper,
                    crate::engine::decode::DecodeLoopArgs {
                        y,
                        params: args.params,
                        reasoning_tracker: &mut reasoning_tracker,
                        profiler: &mut profiler,
                        max_new_tokens: args.params.max_new_tokens,
                        eos_id: args.eos_id,
                        extra_eos_ids: &extra_eos_ids,
                        eos_before_emit,
                        generated_tokens: &mut generated_tokens,
                        token_history: &mut token_history,
                        finish_reason: &mut finish_reason,
                        first_token_instant: &mut first_token_instant,
                        report_perf,
                        generation_stream,
                        cancel_flag: args.cancelled,
                        turn_token_observer,
                    },
                    streaming_ctx,
                )?;
                if finish_reason == "length"
                    && let Some(&last_tok) = generated_tokens.last()
                {
                    stepper.materialize_final(last_tok)?;
                }
                stepper.end_decode()?;
            } else {
                let turn_setup = TurnSetup {
                    params: args.params,
                    total_seq_len: prompt_len,
                    is_delta: false,
                };
                let mut stepper = self.begin_decode(&turn_setup)?;
                crate::engine::decode::run_decode_loop(
                    &mut stepper,
                    crate::engine::decode::DecodeLoopArgs {
                        y,
                        params: args.params,
                        reasoning_tracker: &mut reasoning_tracker,
                        profiler: &mut profiler,
                        max_new_tokens: args.params.max_new_tokens,
                        eos_id: args.eos_id,
                        extra_eos_ids: &extra_eos_ids,
                        eos_before_emit,
                        generated_tokens: &mut generated_tokens,
                        token_history: &mut token_history,
                        finish_reason: &mut finish_reason,
                        first_token_instant: &mut first_token_instant,
                        report_perf,
                        generation_stream,
                        cancel_flag: args.cancelled,
                        turn_token_observer,
                    },
                    streaming_ctx,
                )?;
                stepper.end_decode()?;
            }

            if self.paged.is_some() {
                if let Some(ref rt) = self.paged {
                    let seq_id = rt.active_seq;
                    self.dspark_turn_contexts.remove(&seq_id);
                    self.scheduled_dspark.seq_lanes.remove(&seq_id);
                }
                if args.params.reuse_cache {
                    let finalize_res = if let Some(ref mut rt) = self.paged {
                        let seq_id = rt.active_seq;
                        let total_tokens = rt
                            .coordinator
                            .full_adapter()
                            .request_tokens_for(seq_id)
                            .map_or(expanded_tokens.len(), |t| t.len());
                        let bs = rt.coordinator.block_size();
                        let extra_keys = crate::engine::build_paged_extra_keys(
                            total_tokens,
                            bs,
                            &image_token_positions,
                        );
                        rt.coordinator
                            .eval_pending_pool_writes_all()
                            .and_then(|()| {
                                rt.coordinator.finalize_keep_live_all(
                                    seq_id,
                                    &extra_keys,
                                    args.params.cache_salt,
                                )
                            })
                    } else {
                        Ok(())
                    };
                    if let Err(error) = finalize_res {
                        tracing::warn!(
                            target: "mlx_core::inkling2::paged",
                            "Inkling2 multimodal paged finalize failed: {error}"
                        );
                        self.abort_paged_turn();
                    } else {
                        let hist_tokens = FinalTokenPolicy::KeepAllOnLength
                            .history_tokens(&generated_tokens, finish_reason == "length");
                        self.cached_token_history = expanded_tokens;
                        self.cached_token_history.extend_from_slice(hist_tokens);
                        self.cached_image_key = Some(image_key);
                        if let Some(ref mut rt) = self.paged {
                            let seq_id = rt.active_seq;
                            rt.cached_paged_image_token_positions = image_token_positions.clone();
                            rt.seq_image_lineage
                                .insert(seq_id, (image_key, image_token_positions));
                        }
                    }
                } else {
                    self.abort_paged_turn();
                }
            } else {
                self.cached_image_key = Some(image_key);
                self.cached_token_history = expanded_tokens;
                self.cached_token_history
                    .extend_from_slice(&generated_tokens);
            }

            if let (Some(sink), Some(ts)) = (args.sink, turn_streaming.as_mut()) {
                let full_text = args
                    .tokenizer
                    .decode_sync(&generated_tokens, self.stream_skip_special_tokens())
                    .unwrap_or_else(|e| {
                        tracing::warn!("Failed to decode generated tokens: {}", e);
                        String::new()
                    });
                ts.flush_residual(&full_text, args.params.include_reasoning, sink);
            }
            let performance = crate::engine::finalize::compute_performance_metrics(
                gen_start,
                first_token_instant,
                prompt_len,
                generated_tokens.len(),
            )
            .map(|mut m| {
                profiler.fill_request_perf_metrics(&mut m);
                m
            });
            let thinking_enabled = resolve_inkling2_thinking_enabled(args.config)?;
            let pre_finalize_finish_reason = finish_reason.clone();
            let result = self.finalize_turn(FinalizeArgs {
                tokenizer: args.tokenizer,
                generated_tokens: &generated_tokens,
                finish_reason,
                think_end_id: close.think_end_id,
                think_end_str: close.think_end_str.as_deref(),
                think_end_extra_ids: &close.think_end_extra_ids,
                prompt_tokens: prompt_len as u32,
                include_reasoning: args.params.include_reasoning,
                thinking_enabled,
                performance,
                reasoning: reasoning_tracker.outcome(),
            })?;
            if args.params.reuse_cache {
                args.tokenizer.record_turn_token_history(
                    args.params.cache_salt,
                    args.tokens,
                    &generated_tokens,
                    &pre_finalize_finish_reason,
                    args.eos_id,
                    &extra_eos_ids,
                    true,
                );
            }
            if let (Some(sink), Some(ts)) = (args.sink, turn_streaming.as_mut()) {
                ts.emitter.finish(&result, sink);
                Ok(TurnOutput::Streamed)
            } else {
                Ok(TurnOutput::Complete(Box::new(result)))
            }
        })();
        if turn_res.is_err() {
            if has_paged {
                self.abort_paged_turn();
            } else {
                self.flat_cache = None;
                self.cuda_cache = None;
                if let Some(ref mut ctx) = self.cuda_dflash2_ctx {
                    ctx.reset();
                }
                self.cuda_dspark_ctx = None;
                self.cached_token_history.clear();
                self.cached_image_key = None;
            }
        }
        turn_res
    }
}

impl Inkling2Inner {
    /// Paged multimodal whole-turn driver:
    /// 1. Probe `(grid_rows, grid_cols)` from image headers (zero pixel decode / zero ViT),
    ///    expand `IMAGE_PAD_ID` tokens, compute `(image_key, image_token_positions, extra_keys)`.
    /// 2. Perform a read-only prefix probe (live continuation + salted `StateStore` lookup) BEFORE
    ///    mutating `seq_id`, and upfront-encode ONLY uncached images (`pad_end > candidate_cached_len`).
    ///    If pixel decode or ViT fails, return `Err` immediately without touching `seq_id` or calling
    ///    `abort_paged_turn`, leaving any established live session 100% intact.
    /// 3. Stage `pending_multimodal` on `Inkling2PagedRuntime` and route through the shared
    ///    `run_paged_dspark_turn` (when `enable_mtp && self.dflash2.is_some()`) or
    ///    `run_paged_turn` (AR fallback). `paged_prefill*` reuses pre-encoded embeddings and skips
    ///    ViT completely for images covered by `[0..cached_prefix_len)`.
    fn run_paged_multimodal_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        let vision_cfg = self
            .vision_encoder
            .as_ref()
            .ok_or_else(|| Error::from_reason("Inkling2 vision encoder is not loaded"))?
            .config
            .clone();
        let mut grids = Vec::with_capacity(args.media.images.len());
        for img_bytes in args.media.images {
            grids.push(probe_image_grid_bytes(img_bytes, &vision_cfg)?);
        }
        let image_token_counts: Vec<usize> = grids.iter().map(|(r, c)| r * c).collect();
        let (expanded_tokens, pad_spans) =
            expand_image_tokens_with_spans(args.tokens, &image_token_counts)?;
        let pending = if args.media.images.is_empty() {
            None
        } else {
            let (image_key, per_image_digests) =
                crate::engine::compute_image_cache_keys(args.media.images);
            let image_token_positions = crate::engine::map_expanded_image_token_positions(
                &expanded_tokens,
                IMAGE_PAD_ID,
                &image_token_counts,
                &per_image_digests,
            )
            .map_err(Error::from_reason)?;
            let (seq_id, bs) = {
                let rt = self
                    .paged
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?;
                (rt.active_seq, rt.coordinator.block_size())
            };
            let extra_keys = crate::engine::build_paged_extra_keys(
                expanded_tokens.len(),
                bs,
                &image_token_positions,
            );
            let reuse_cache = if args.plan.is_delta {
                true
            } else {
                args.params.reuse_cache
            };
            let candidate_cached_len = self.probe_prefix_cached_len_readonly(
                seq_id,
                &expanded_tokens,
                reuse_cache,
                args.params.cache_salt,
                Some((image_key, image_token_positions.as_slice())),
                &extra_keys,
            );
            let vision = self
                .vision_encoder
                .as_ref()
                .ok_or_else(|| Error::from_reason("Inkling2 vision encoder is not loaded"))?;
            let mut images = Vec::with_capacity(args.media.images.len());
            for (bytes, (pad_start, pad_end)) in args.media.images.iter().zip(pad_spans) {
                let pre_encoded = if pad_end > candidate_cached_len {
                    let (emb, grid_rows, grid_cols) = vision.encode_image_bytes(bytes)?;
                    let expected_rows = pad_end.saturating_sub(pad_start);
                    let actual_rows = grid_rows.saturating_mul(grid_cols);
                    if actual_rows != expected_rows {
                        return Err(Error::from_reason(format!(
                            "Inkling2 vision: probed {expected_rows} tokens but ViT produced {actual_rows} ({grid_rows}x{grid_cols})"
                        )));
                    }
                    MxArray::eval_arrays_with_context(&[&emb], "inkling2::vision::encode")?;
                    Some(emb)
                } else {
                    None
                };
                images.push(PendingMultimodalImage {
                    bytes: bytes.clone(),
                    pad_start,
                    pad_end,
                    pre_encoded,
                });
            }
            Some(PendingMultimodalTurn {
                image_key,
                image_token_positions,
                extra_keys,
                images,
            })
        };

        if let Some(rt) = self.paged.as_mut() {
            rt.pending_multimodal = pending;
        }
        let mut mm_args = WholeTurnArgs {
            tokens: &expanded_tokens,
            config: args.config,
            params: args.params,
            tokenizer: args.tokenizer,
            eos_id: args.eos_id,
            thinking: args.thinking,
            plan: args.plan,
            media: crate::engine::plan::MediaInputs {
                images: args.media.images,
                audio: args.media.audio,
            },
            sink: args.sink,
            cancelled: args.cancelled,
        };
        let use_dflash2 = matches!(
            args.plan.decoder,
            crate::engine::plan::DecoderPlan::Speculative(_)
        ) && self.dflash2.is_some();
        let res = if use_dflash2 {
            crate::engine::dspark_turn::run_paged_dspark_turn(self, &mut mm_args)
        } else {
            run_paged_turn(self, &mut mm_args)
        };
        if let Some(rt) = self.paged.as_mut() {
            rt.pending_multimodal = None;
        }
        res
    }
}

impl PagedBackend for Inkling2Inner {
    type PagedDecode<'a>
        = PagedStepper<Inkling2PagedDecode<'a>>
    where
        Self: 'a;
    type PrefixState = Inkling2PrefixState;

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        reuse_cache: bool,
        _block_size: usize,
        _extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        let seq_id = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?
            .active_seq;
        let (image_lineage, extra_keys): (Option<(u64, Vec<(u32, u64)>)>, Vec<Vec<u64>>) =
            if let Some(mm) = self
                .paged
                .as_ref()
                .and_then(|rt| rt.pending_multimodal.as_ref())
            {
                (
                    Some((mm.image_key, mm.image_token_positions.clone())),
                    mm.extra_keys.clone(),
                )
            } else {
                (None, Vec::new())
            };
        let lineage_ref = image_lineage.as_ref().map(|(k, pos)| (*k, pos.as_slice()));
        let prefix = self.prepare_prefix_sync_with_extra_keys(
            seq_id,
            plan,
            reuse_cache,
            cache_salt,
            lineage_ref,
            &extra_keys,
        )?;
        if let Some(rt) = self.paged.as_mut() {
            rt.seq_reuse_cache.insert(seq_id, prefix.reuse_cache);
            rt.seq_cache_salt.insert(seq_id, prefix.cache_salt);
        }
        Ok(prefix)
    }

    fn paged_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        stream: Stream,
    ) -> Result<MxArray> {
        let _ctx = StreamContext::new(stream);
        let seq_id = self
            .paged
            .as_ref()
            .ok_or_else(|| Error::from_reason("Inkling2 paged runtime missing"))?
            .active_seq;
        // AR prefill advances target KV without tapping DSpark hidden states; drop any stale
        // draft context on `seq_id` so a future DSpark turn cannot attach to it.
        self.dspark_turn_contexts.remove(&seq_id);
        self.scheduled_dspark.seq_lanes.remove(&seq_id);
        self.scheduled_dspark.sync_decode_limit();
        let suffix_emb =
            self.take_and_encode_pending_multimodal_suffix(prefix.effective_cached_prefix_len)?;
        let (logits, _) = self.paged_prefill_sequence_with_taps_and_prefix(
            seq_id,
            suffix_tokens,
            suffix_emb.as_ref(),
            &[],
            Some(prefix),
            None,
        )?;
        // `run_paged_turn` expects `[vocab]` (or `[1, vocab]`; `squeeze([0])` matches gemma4).
        logits.squeeze(Some(&[0]))
    }

    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        Ok(PagedStepper(Inkling2PagedDecode {
            model: self,
            pending_cache_error: None,
        }))
    }

    fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64) {
        let Some(seq_id) = self.paged.as_ref().map(|rt| rt.active_seq) else {
            return;
        };
        let now = self.governor_now();
        let governor = self
            .memory_registration
            .as_ref()
            .map(|g| (g.governor(), g.model_id()));
        let res = if let Some(ref mut rt) = self.paged {
            rt.paged_finalize_error = None;
            rt.restored_draft_windows.remove(&seq_id);
            let res = (|| -> std::result::Result<(), String> {
                rt.coordinator.activate_request_all(seq_id)?;
                rt.coordinator.eval_pending_pool_writes_all()?;
                if reuse_cache {
                    let total_tokens = rt
                        .coordinator
                        .full_adapter()
                        .request_tokens_for(seq_id)
                        .map_or(0, |t| t.len());
                    let extra_keys = rt.seq_extra_keys(seq_id, total_tokens);
                    rt.coordinator
                        .finalize_keep_live_all(seq_id, &extra_keys, cache_salt)?;

                    // Capture turn-end ordinary state (`StateClass::Ordinary`) into the hybrid
                    // StateStore (40 SWA trailing blocks + 48 ShortConv states + optional DFlash2
                    // 4-bit DraftContextWindow) anchored on the exact deepest complete `block_size`
                    // boundary where ShortConv was snapshotted (isolated via `extra_keys` for
                    // image-bearing sessions).
                    let recorded = rt.coordinator.request_token_count_all(seq_id).unwrap_or(0);
                    let bs = rt.coordinator.block_size().max(1);
                    if let Some((boundary, conv)) = rt.current_block_boundary_conv(seq_id)
                        && boundary > 0
                        && boundary <= recorded
                        && boundary.is_multiple_of(bs)
                        && let Some(tokens) = rt
                            .coordinator
                            .full_adapter()
                            .request_tokens_for(seq_id)
                            .map(|t| t.to_vec())
                        && tokens.len() >= boundary as usize
                    {
                        let capture_extra_keys = rt.seq_extra_keys(seq_id, tokens.len());
                        let draft_win = rt
                            .block_boundary_draft_window
                            .get(&seq_id)
                            .filter(|(wb, _)| *wb == boundary)
                            .map(|(_, w)| w);
                        let allow_staging_wait =
                            rt.active_scheduled_seqs.iter().all(|&id| id == seq_id);
                        if let Err(err) = rt
                            .state_store
                            .capture_boundary_with_window_and_options_and_extra_keys(
                                &mut rt.coordinator,
                                &conv,
                                seq_id,
                                &tokens,
                                boundary,
                                &capture_extra_keys,
                                cache_salt,
                                StateClass::Ordinary,
                                draft_win,
                                governor,
                                CaptureOptions {
                                    keep_prev_checkpoint: true,
                                    enqueue_write_behind: true,
                                    is_head: false,
                                    allow_staging_wait,
                                    now,
                                },
                            )
                        {
                            tracing::warn!(
                                target: "mlx_core::inkling2::paged",
                                "Inkling2 finalize StateStore capture at boundary={boundary} failed: {err}"
                            );
                        }
                    }
                } else {
                    rt.state_store.clear_seq_checkpoint(seq_id);
                    rt.coordinator.release_request_all(seq_id)?;
                    rt.conv_states.remove(&seq_id);
                    rt.prev_conv_snapshots.remove(&seq_id);
                    rt.block_boundary_conv.remove(&seq_id);
                    rt.draft_windows.remove(&seq_id);
                    rt.block_boundary_draft_window.remove(&seq_id);
                    rt.restored_draft_windows.remove(&seq_id);
                    rt.seq_reuse_cache.remove(&seq_id);
                    rt.seq_cache_salt.remove(&seq_id);
                }
                Ok(())
            })();
            rt.state_store.end_seq_use(seq_id);
            rt.seq_extra_capture_boundaries.remove(&seq_id);
            res
        } else {
            return;
        };
        if !reuse_cache {
            self.dspark_turn_contexts.remove(&seq_id);
            self.scheduled_dspark.seq_lanes.remove(&seq_id);
            self.scheduled_dspark.sync_decode_limit();
            self.clear_seq_image_lineage(seq_id);
        } else if res.is_ok()
            && let Some(ctx) = self.dspark_turn_contexts.get(&seq_id)
        {
            let mut arrays = Vec::new();
            ctx.collect_arrays(&mut arrays);
            arrays.retain(|arr| !arr.is_available());
            if !arrays.is_empty()
                && let Err(err) = MxArray::flush_graph_barrier_with_context(
                    &arrays,
                    "inkling2_finalize_draft_ctx",
                )
            {
                tracing::warn!(
                    target: "mlx_core::inkling2::paged",
                    seq_id,
                    error = %err,
                    "Inkling2 finalize: flushing parked draft context failed; dropping parked draft context"
                );
                self.dspark_turn_contexts.remove(&seq_id);
            }
        }
        if let Err(error) = res {
            tracing::warn!(
                target: "mlx_core::inkling2::paged",
                "Inkling2 paged finalize failed: {error}"
            );
            if let Some(ref mut rt) = self.paged {
                rt.paged_finalize_error = Some(error);
                rt.release_sequence(seq_id);
            }
            self.dspark_turn_contexts.remove(&seq_id);
            self.scheduled_dspark.seq_lanes.remove(&seq_id);
            self.scheduled_dspark.sync_decode_limit();
            self.clear_seq_image_lineage(seq_id);
        }
    }

    fn save_paged_history(
        &mut self,
        save_tokens: &[u32],
        generated: &[u32],
        keep_all: bool,
        reuse_cache: bool,
    ) -> Result<()> {
        if let Some(reason) = self
            .paged
            .as_ref()
            .and_then(|rt| rt.paged_finalize_error.as_deref())
        {
            self.cached_token_history.clear();
            return Err(Error::from_reason(format!(
                "Inkling2 paged finalize failed ({reason}); refusing to publish reusable history"
            )));
        }
        if reuse_cache {
            let mut full_history = save_tokens.to_vec();
            let hist_tokens = FinalTokenPolicy::KeepAllOnLength.history_tokens(generated, keep_all);
            full_history.extend_from_slice(hist_tokens);
            self.cached_token_history = full_history;
        } else {
            self.cached_token_history.clear();
        }
        Ok(())
    }

    fn reconcile_paged_request_tokens(
        &mut self,
        prompt_len: usize,
        generated: &[u32],
        keep_all: bool,
    ) -> bool {
        let Some(ref mut rt) = self.paged else {
            return true;
        };
        let seq_id = rt.active_seq;
        if rt.coordinator.activate_request_all(seq_id).is_err() {
            return false;
        }
        let recorded_len = rt.coordinator.full_adapter().request_tokens().len();
        let target_len = prompt_len
            + FinalTokenPolicy::KeepAllOnLength
                .history_tokens(generated, keep_all)
                .len();
        let surplus = recorded_len.saturating_sub(target_len);
        if surplus == 0 {
            return true;
        }
        // Only roll back if we can also restore the exact ShortConv snapshot at `target_len`.
        let conv_snap = rt
            .prev_conv_snapshots
            .get(&seq_id)
            .and_then(|(snap_pos, st)| (*snap_pos as usize == target_len).then(|| st.clone()));
        let Some(snap) = conv_snap else {
            return false;
        };
        let rollback_res = reconcile_paged_surplus(
            recorded_len,
            prompt_len,
            generated.len(),
            keep_all,
            FinalTokenPolicy::KeepAllOnLength,
            |n| rt.coordinator.rollback_last_tokens_all(seq_id, n),
        );
        if rollback_res.is_ok() {
            rt.conv_states.insert(seq_id, snap);
            rt.rewind_block_boundary_conv(seq_id, u32::try_from(target_len).unwrap_or(u32::MAX));
            true
        } else {
            false
        }
    }

    fn abort_paged_turn(&mut self) {
        if let Some(ref mut rt) = self.paged {
            let seq = rt.active_seq;
            rt.state_store.clear_seq_checkpoint(seq);
            rt.cached_paged_image_token_positions.clear();
            rt.pending_multimodal = None;
            rt.dspark_ar_fallback_seqs.remove(&seq);
            rt.release_sequence(seq);
            self.dspark_turn_contexts.remove(&seq);
            self.scheduled_dspark.seq_lanes.remove(&seq);
            self.scheduled_dspark.sync_decode_limit();
        }
        self.cached_token_history.clear();
        self.cached_image_key = None;
    }
}

#[cfg(test)]
mod batch1_cuda_tests {
    use super::*;
    use crate::models::inkling2::kernels::{
        inkling2_paged_attention, inkling2_paged_prefill_attention,
    };

    #[test]
    fn submit_schedule_defaults_to_none_on_cuda_and_honors_overrides() {
        assert_eq!(
            resolve_paged_submit_schedule(None, true),
            SubmitSchedule::None
        );
        assert_eq!(
            resolve_paged_submit_schedule(None, false),
            SubmitSchedule::Early2_16_32
        );
        assert_eq!(
            resolve_paged_submit_schedule(Some("none"), true),
            SubmitSchedule::None
        );
        assert_eq!(
            resolve_paged_submit_schedule(Some("0"), true),
            SubmitSchedule::None
        );
        assert_eq!(
            resolve_paged_submit_schedule(Some("2_16_32"), true),
            SubmitSchedule::Early2_16_32
        );
        assert_eq!(
            resolve_paged_submit_schedule(Some("16_32"), true),
            SubmitSchedule::Mid16_32
        );
        assert_eq!(
            resolve_paged_submit_schedule(Some("none"), false),
            SubmitSchedule::None
        );
        assert_eq!(
            resolve_paged_submit_schedule(Some("0"), false),
            SubmitSchedule::None
        );
    }

    #[test]
    fn host_block_table_validation_enforces_bounds() {
        assert!(validate_host_block_table(&[0, 1, 7], 8, "test").is_ok());
        assert!(validate_host_block_table(&[], 0, "test").is_ok());
        assert!(validate_host_block_table(&[0, 8], 8, "test").is_err());
        assert!(validate_host_block_table(&[-1, 0], 8, "test").is_err());
        assert!(validate_host_block_table(&[0], 0, "test").is_err());
    }

    #[test]
    fn public_paged_attention_rejects_oob_device_resident_block_table() {
        if !(crate::accelerator::cuda_ops_available() && !crate::accelerator::host_has_metal()) {
            return;
        }
        let num_blocks = 2i64;
        let num_kv_heads = 1i64;
        let num_q_heads = 3i64;
        let head_dim = 128i64;
        let block_size = 32i64;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let q1 = MxArray::zeros(&[1, num_q_heads, head_dim], Some(DType::BFloat16)).expect("q1");
        let q4 = MxArray::zeros(&[4, num_q_heads, head_dim], Some(DType::BFloat16)).expect("q4");
        let k_pool = MxArray::zeros(
            &[num_blocks, num_kv_heads, block_size, head_dim],
            Some(DType::Int8),
        )
        .expect("k_pool");
        let v_pool = MxArray::zeros(
            &[num_blocks, num_kv_heads, head_dim, block_size],
            Some(DType::Int8),
        )
        .expect("v_pool");
        let k_scale = MxArray::ones(
            &[num_blocks, num_kv_heads, block_size],
            Some(DType::Float32),
        )
        .expect("k_scale");
        let v_scale = MxArray::ones(
            &[num_blocks, num_kv_heads, block_size],
            Some(DType::Float32),
        )
        .expect("v_scale");
        let seq_lens = MxArray::from_int32(&[32], &[1]).expect("seq_lens");
        let cu_seqlens_q = MxArray::from_int32(&[0, 1], &[2]).expect("cu_seqlens_q");
        let workspace = MxArray::zeros(&[1], Some(DType::Float32)).expect("ws");

        // >= 16 KiB host payload routes through `mlx_array_from_host_bytes_cuda_pooled`
        // into a device-resident CUDA buffer (`cbuf->device >= 0`).
        let mut oob_bt = vec![0i32; 4096];
        oob_bt[0] = 99;
        let bt_2d_oob = from_i32_cuda_pooled_guard(&oob_bt, &[1, 4096], false, "test_oob_2d")
            .expect("bt_2d_oob");
        let (attn_2d, _lse_2d) = inkling2_paged_attention(
            &q1,
            &k_pool,
            &v_pool,
            &bt_2d_oob,
            &seq_lens,
            &cu_seqlens_q,
            &k_scale,
            &v_scale,
            None,
            scale,
            0,
            0,
            block_size as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            Inkling2KvDtype::Int8,
            None,
        )
        .expect("build public 2d attention");
        assert!(
            MxArray::eval_arrays_with_context(&[&attn_2d], "test_oob_2d").is_err(),
            "public inkling2_paged_attention must reject OOB device-resident block_table"
        );

        let bt_1d_oob =
            from_i32_cuda_pooled_guard(&oob_bt, &[4096], false, "test_oob_1d").expect("bt_1d_oob");
        let (attn_1d, _lse_1d, _ws_1d) = inkling2_paged_prefill_attention(
            &q4,
            &k_pool,
            &v_pool,
            &k_scale,
            &v_scale,
            &bt_1d_oob,
            &workspace,
            None,
            0,
            1,
            32,
            block_size as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            0,
            0,
            Inkling2KvDtype::Int8,
            false,
            scale,
        )
        .expect("build public 1d prefill attention");
        assert!(
            MxArray::eval_arrays_with_context(&[&attn_1d], "test_oob_1d").is_err(),
            "public inkling2_paged_prefill_attention must reject OOB device-resident block_table"
        );

        // Valid host-checked device-resident table succeeds on the validated scheduler path.
        let mut valid_bt = vec![0i32; 4096];
        valid_bt[0] = 1;
        validate_host_block_table(&valid_bt, num_blocks as u32, "test_valid_2d")
            .expect("host validation passes");
        let bt_2d_ok = from_i32_cuda_pooled_guard(&valid_bt, &[1, 4096], true, "test_valid_2d")
            .expect("bt_2d_ok");
        let (attn_ok, _lse_ok) = inkling2_paged_attention_ex_tree_validated(
            &q1,
            &k_pool,
            &v_pool,
            &bt_2d_ok,
            &seq_lens,
            &cu_seqlens_q,
            &k_scale,
            &v_scale,
            None,
            None,
            None,
            false,
            scale,
            0,
            0,
            block_size as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            Inkling2KvDtype::Int8,
            None,
            None,
            Some(1),
            true,
        )
        .expect("build validated 2d attention");
        MxArray::eval_arrays_with_context(&[&attn_ok], "test_valid_2d")
            .expect("validated device-resident block_table must succeed");
    }

    #[test]
    fn paged_prefill_attention_cuda_accepts_nonzero_offset_tree_rows_slice() {
        use crate::models::inkling2::kernels::{
            inkling2_paged_attention_ex_tree, inkling2_paged_prefill_attention_ex_tree,
        };
        if !(crate::accelerator::cuda_ops_available() && !crate::accelerator::host_has_metal()) {
            return;
        }
        let num_blocks = 8i64;
        let block_size = 32i64;
        let num_kv_heads = 2i64;
        let num_q_heads = 6i64; // group = 3 -> hits fast Inkling2PagedPrefillAttentionCuda
        let head_dim = 128i64;
        let rows = 4i64;
        let committed_tokens = 12i32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q_vals: Vec<f32> = (0..(rows * num_q_heads * head_dim) as usize)
            .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let q = MxArray::from_float32(&q_vals, &[rows, num_q_heads, head_dim])
            .expect("q")
            .astype(DType::BFloat16)
            .expect("q bf16");
        let k_vals: Vec<i8> = (0..(num_blocks * num_kv_heads * block_size * head_dim) as usize)
            .map(|i| (((i * 13) % 101) as i32 - 50) as i8)
            .collect();
        let v_vals: Vec<i8> = (0..(num_blocks * num_kv_heads * head_dim * block_size) as usize)
            .map(|i| (((i * 7) % 101) as i32 - 50) as i8)
            .collect();
        let k_pool = MxArray::from_int8(&k_vals, &[num_blocks, num_kv_heads, block_size, head_dim])
            .expect("k_pool");
        let v_pool = MxArray::from_int8(&v_vals, &[num_blocks, num_kv_heads, head_dim, block_size])
            .expect("v_pool");
        let scale_vals = vec![0.02f32; (num_blocks * num_kv_heads * block_size) as usize];
        let k_scale = MxArray::from_float32(&scale_vals, &[num_blocks, num_kv_heads, block_size])
            .expect("k_scale");
        let v_scale = MxArray::from_float32(&scale_vals, &[num_blocks, num_kv_heads, block_size])
            .expect("v_scale");
        let block_table = MxArray::from_int32(&[0, 1], &[2]).expect("block_table");
        let ws_len = (rows * num_q_heads * (head_dim + 2)) as i64;
        let ws_ref = MxArray::zeros(&[ws_len], Some(DType::Float32)).expect("ws_ref");
        let ws_slice = MxArray::zeros(&[ws_len], Some(DType::Float32)).expect("ws_slice");

        // 4-node branching tree: root 0, child 1 of 0, child 2 of 0, child 3 of 1.
        // Packed as [ancestors_mask, parent | (depth << 16)].
        let packed_target: [u32; 8] = [
            0b0001,
            u32::from(u16::MAX),
            0b0011,
            0 | (1 << 16),
            0b0101,
            0 | (1 << 16),
            0b1011,
            1 | (2 << 16),
        ];
        // Prepend 3 dummy rows so slicing [3..7, :] yields a row-contiguous view
        // with non-zero byte offset (3 * 2 * 4 = 24 bytes).
        let mut packed_with_prefix = vec![0xDEAD_BEEFu32; 6];
        packed_with_prefix.extend_from_slice(&packed_target);
        let full_tree = MxArray::from_uint32(&packed_with_prefix, &[7, 2]).expect("full_tree");
        MxArray::eval_arrays_with_context(&[&full_tree], "eval_full_tree").expect("eval full_tree");

        let tree_zero_offset =
            MxArray::from_uint32(&packed_target, &[rows, 2]).expect("tree_zero_offset");
        let tree_nonzero_slice = full_tree
            .slice(&[3, 0], &[3 + rows, 2])
            .expect("tree_nonzero_slice");

        let (out_ref, _, _) = inkling2_paged_prefill_attention_ex_tree(
            &q,
            &k_pool,
            &v_pool,
            &k_scale,
            &v_scale,
            &block_table,
            &ws_ref,
            None,
            None,
            None,
            false,
            committed_tokens,
            1,
            32,
            block_size as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            0,
            0,
            Inkling2KvDtype::Int8,
            false,
            scale,
            Some(&tree_zero_offset),
            Some(num_blocks as i32),
        )
        .expect("prefill zero-offset tree_rows");

        let (out_sliced, _, _) = inkling2_paged_prefill_attention_ex_tree(
            &q,
            &k_pool,
            &v_pool,
            &k_scale,
            &v_scale,
            &block_table,
            &ws_slice,
            None,
            None,
            None,
            false,
            committed_tokens,
            1,
            32,
            block_size as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            0,
            0,
            Inkling2KvDtype::Int8,
            false,
            scale,
            Some(&tree_nonzero_slice),
            Some(num_blocks as i32),
        )
        .expect("prefill non-zero-offset tree_rows slice");

        MxArray::eval_arrays_with_context(&[&out_ref, &out_sliced], "eval_tree_rows_offset_test")
            .expect("eval both prefill outputs");
        let ref_f32 = out_ref
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let slc_f32 = out_sliced
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(ref_f32.as_ref(), slc_f32.as_ref());

        // Helper: exact CPU FP32 reference for paged INT8 tree attention with
        // on-the-fly relative bias `r_for_rel @ rel_bias_w^T` and optional SWA.
        let cpu_tree_ref = |q_f32: &[f32],
                            r_f32: &[f32],
                            w_f32: &[f32],
                            tree_packed: &[u32],
                            bt: &[i32],
                            seq_committed: usize,
                            seq_rows: usize,
                            sliding_window: usize,
                            rel_extent: usize|
         -> Vec<f32> {
            let hq = num_q_heads as usize;
            let hkv = num_kv_heads as usize;
            let bs = block_size as usize;
            let d = head_dim as usize;
            let total_k = seq_committed + seq_rows;
            let mut out = vec![0.0f32; seq_rows * hq * d];
            for row in 0..seq_rows {
                let anc = tree_packed[row * 2];
                let depth = (tree_packed[row * 2 + 1] >> 16) as usize;
                let q_pos = seq_committed + depth;
                for qh in 0..hq {
                    let kvh = qh / 3;
                    let q_off = (row * hq + qh) * d;
                    let r_off = (row * hq + qh) * 16;
                    let mut logits = Vec::with_capacity(total_k);
                    let mut vis_keys = Vec::with_capacity(total_k);
                    let mut max_l = f32::NEG_INFINITY;
                    for k_idx in 0..total_k {
                        let visible = if k_idx < seq_committed {
                            true
                        } else {
                            let rel = k_idx - seq_committed;
                            rel < 32 && ((anc >> rel) & 1) != 0
                        };
                        if !visible {
                            continue;
                        }
                        let dist = if k_idx < seq_committed {
                            q_pos - k_idx
                        } else {
                            let rel = k_idx - seq_committed;
                            let mask = (1u32 << rel) - 1;
                            depth - (anc & mask).count_ones() as usize
                        };
                        if sliding_window > 0 && dist >= sliding_window {
                            continue;
                        }
                        let blk = bt[k_idx / bs] as usize;
                        let off = k_idx % bs;
                        let k_base = ((blk * hkv + kvh) * bs + off) * d;
                        let k_sc = scale_vals[(blk * hkv + kvh) * bs + off];
                        let mut dot = 0.0f32;
                        for dim in 0..d {
                            dot += q_f32[q_off + dim] * (k_vals[k_base + dim] as f32 * k_sc);
                        }
                        let mut score = dot * scale;
                        if dist < rel_extent {
                            let mut rb = 0.0f32;
                            for j in 0..16 {
                                rb += r_f32[r_off + j] * w_f32[dist * 16 + j];
                            }
                            score += rb;
                        }
                        if score > max_l {
                            max_l = score;
                        }
                        logits.push(score);
                        vis_keys.push(k_idx);
                    }
                    let mut denom = 0.0f32;
                    let mut acc = vec![0.0f32; d];
                    for (&l, &k_idx) in logits.iter().zip(vis_keys.iter()) {
                        let p = (l - max_l).exp();
                        denom += p;
                        let blk = bt[k_idx / bs] as usize;
                        let off = k_idx % bs;
                        let v_sc = scale_vals[(blk * hkv + kvh) * bs + off];
                        for dim in 0..d {
                            let v_idx = ((blk * hkv + kvh) * d + dim) * bs + off;
                            acc[dim] += p * (v_vals[v_idx] as f32 * v_sc);
                        }
                    }
                    for dim in 0..d {
                        out[q_off + dim] = if denom > 0.0 { acc[dim] / denom } else { 0.0 };
                    }
                }
            }
            out
        };

        // Part 2: Non-chain branching tree with committed history > 128 tokens and
        // `HAS_REL_W = true`, exercising BOTH `!tile_has_tree` TC `sW_rel` MMA tiles
        // and `tile_has_tree` scalar tiles across Global (swa=0) and Local SWA (swa=96).
        let long_rows = 8i64;
        let long_committed = 136i32;
        let rel_extent = 160i32;
        let q_long_vals: Vec<f32> = (0..(long_rows * num_q_heads * head_dim) as usize)
            .map(|i| (((i * 23) % 31) as f32 - 15.0) * 0.025)
            .collect();
        let q_long = MxArray::from_float32(&q_long_vals, &[long_rows, num_q_heads, head_dim])
            .expect("q_long")
            .astype(DType::BFloat16)
            .expect("q_long bf16");
        let q_long_f32 = q_long
            .astype(DType::Float32)
            .expect("q_long f32")
            .to_float32()
            .expect("q_long host");
        let r_long_vals: Vec<f32> = (0..(long_rows * num_q_heads * 16) as usize)
            .map(|i| (((i * 11) % 23) as f32 - 11.0) * 0.04)
            .collect();
        let w_rel_vals: Vec<f32> = (0..(rel_extent as usize * 16))
            .map(|i| (((i * 19) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let r_long =
            MxArray::from_float32(&r_long_vals, &[long_rows, num_q_heads, 16]).expect("r_long");
        let w_rel = MxArray::from_float32(&w_rel_vals, &[rel_extent as i64, 16]).expect("w_rel");
        // 8-node multi-branch tree: chain 0->1->2->3->7 plus branches 0->4->5 and 1->6.
        let packed_long: [u32; 16] = [
            0b0000_0001,
            u32::from(u16::MAX),
            0b0000_0011,
            0 | (1 << 16),
            0b0000_0111,
            1 | (2 << 16),
            0b0000_1111,
            2 | (3 << 16),
            0b0001_0001,
            0 | (1 << 16),
            0b0011_0001,
            4 | (2 << 16),
            0b0100_0011,
            1 | (2 << 16),
            0b1000_1111,
            3 | (4 << 16),
        ];
        let tree_long = MxArray::from_uint32(&packed_long, &[long_rows, 2]).expect("tree_long");
        let bt_long_host = [0i32, 1, 2, 3, 4];
        let bt_long = MxArray::from_int32(&bt_long_host, &[5]).expect("bt_long");
        let ws_long_len = (long_rows * num_q_heads * (head_dim + 2)) as i64;
        for swa in [0i32, 96i32] {
            let ws_long = MxArray::zeros(&[ws_long_len], Some(DType::Float32)).expect("ws_long");
            let (out_long, _, _) = inkling2_paged_prefill_attention_ex_tree(
                &q_long,
                &k_pool,
                &v_pool,
                &k_scale,
                &v_scale,
                &bt_long,
                &ws_long,
                Some(&r_long),
                Some(&w_rel),
                None,
                false,
                long_committed,
                1,
                32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                swa,
                rel_extent,
                Inkling2KvDtype::Int8,
                false,
                scale,
                Some(&tree_long),
                Some(num_blocks as i32),
            )
            .expect("prefill long branching tree");
            MxArray::eval_arrays_with_context(&[&out_long], "eval_long_branching_tree")
                .expect("eval long branching tree");
            let got = out_long
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let expected = cpu_tree_ref(
                q_long_f32.as_ref(),
                &r_long_vals,
                &w_rel_vals,
                &packed_long,
                &bt_long_host,
                long_committed as usize,
                long_rows as usize,
                swa as usize,
                rel_extent as usize,
            );
            let max_err = got
                .as_ref()
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 2e-2,
                "long branching tree (swa={swa}) max_err={max_err} exceeded 2e-2"
            );
        }

        // Part 3: 2-lane varlen wave with `spans = [4, 2]` (committed = [136, 72])
        // verifying Fix 2 (`!tile_has_tree` TC `sW_rel` MMA) + Fix 3 (single varlen
        // TC launch handling `span < 4` peer without `mixed_batch` double launch).
        let varlen_rows = 6i64;
        let q_vl_vals: Vec<f32> = (0..(varlen_rows * num_q_heads * head_dim) as usize)
            .map(|i| (((i * 29) % 37) as f32 - 18.0) * 0.025)
            .collect();
        let q_vl = MxArray::from_float32(&q_vl_vals, &[varlen_rows, num_q_heads, head_dim])
            .expect("q_vl")
            .astype(DType::BFloat16)
            .expect("q_vl bf16");
        let q_vl_f32 = q_vl
            .astype(DType::Float32)
            .expect("q_vl f32")
            .to_float32()
            .expect("q_vl host");
        let r_vl_vals: Vec<f32> = (0..(varlen_rows * num_q_heads * 16) as usize)
            .map(|i| (((i * 13) % 21) as f32 - 10.0) * 0.04)
            .collect();
        let r_vl =
            MxArray::from_float32(&r_vl_vals, &[varlen_rows, num_q_heads, 16]).expect("r_vl");
        // Lane 0: 4-node branching tree; Lane 1: 2-node tree (span = 2 < 4).
        let packed_vl: [u32; 12] = [
            0b0001,
            u32::from(u16::MAX),
            0b0011,
            0 | (1 << 16),
            0b0101,
            0 | (1 << 16),
            0b1011,
            1 | (2 << 16),
            0b0001,
            u32::from(u16::MAX),
            0b0011,
            0 | (1 << 16),
        ];
        let tree_vl = MxArray::from_uint32(&packed_vl, &[varlen_rows, 2]).expect("tree_vl");
        let bt_lane0 = [0i32, 1, 2, 3, 4];
        let bt_lane1 = [5i32, 6, 7, 0, 0];
        let mut bt_vl_flat = Vec::with_capacity(10);
        bt_vl_flat.extend_from_slice(&bt_lane0);
        bt_vl_flat.extend_from_slice(&bt_lane1);
        let bt_vl = MxArray::from_int32(&bt_vl_flat, &[2, 5]).expect("bt_vl");
        let seq_lens_vl = MxArray::from_int32(&[140, 74], &[2]).expect("seq_lens_vl");
        let cu_vl = MxArray::from_int32(&[0, 4, 6], &[3]).expect("cu_vl");

        for swa in [0i32, 64i32] {
            let (out_vl, _) = inkling2_paged_attention_ex_tree(
                &q_vl,
                &k_pool,
                &v_pool,
                &bt_vl,
                &seq_lens_vl,
                &cu_vl,
                &k_scale,
                &v_scale,
                Some(&r_vl),
                Some(&w_rel),
                None,
                false,
                scale,
                swa,
                rel_extent,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                Inkling2KvDtype::Int8,
                None,
                Some(&tree_vl),
                Some(num_blocks as i32),
            )
            .expect("varlen [4, 2] tree attention");
            MxArray::eval_arrays_with_context(&[&out_vl], "eval_varlen_4_2_tree")
                .expect("eval varlen [4, 2] tree");
            let got_vl = out_vl.astype(DType::Float32).unwrap().to_float32().unwrap();
            let row_elems = (num_q_heads * head_dim) as usize;
            let r_row_elems = (num_q_heads * 16) as usize;
            let exp0 = cpu_tree_ref(
                &q_vl_f32.as_ref()[0..4 * row_elems],
                &r_vl_vals[0..4 * r_row_elems],
                &w_rel_vals,
                &packed_vl[0..8],
                &bt_lane0,
                136,
                4,
                swa as usize,
                rel_extent as usize,
            );
            let exp1 = cpu_tree_ref(
                &q_vl_f32.as_ref()[4 * row_elems..6 * row_elems],
                &r_vl_vals[4 * r_row_elems..6 * r_row_elems],
                &w_rel_vals,
                &packed_vl[8..12],
                &bt_lane1,
                72,
                2,
                swa as usize,
                rel_extent as usize,
            );
            let mut expected_vl = Vec::with_capacity(exp0.len() + exp1.len());
            expected_vl.extend_from_slice(&exp0);
            expected_vl.extend_from_slice(&exp1);
            let max_err = got_vl
                .as_ref()
                .iter()
                .zip(expected_vl.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 2e-2,
                "varlen [4, 2] tree wave (swa={swa}) max_err={max_err} exceeded 2e-2"
            );
        }
    }

    #[test]
    fn prefix_match_source_reports_each_source() {
        for source in ["warm_live", "ram_state", "ssd_state", "none"] {
            let state = Inkling2PrefixState {
                effective_cached_prefix_len: if source == "none" { 0 } else { 1024 },
                suffix_len: 16,
                full_tokens: Vec::new(),
                cache_salt: 0,
                live_continuation: source == "warm_live",
                reuse_cache: true,
                match_source: source,
            };
            assert_eq!(state.prefix_match_source(), Some(source));
        }
    }
}
