//! Core Mistral 5 / NemoChonk engine implementation:
//! - [`NemoChonkInner`]: `ChatBackend`, `PagedBackend`, `HybridSchedulerBackend`,
//!   `MtpBackend`, `FlatMtpBackend`
//! - True multi-lane continuous batching via `forward_decode_paged_batched`
//! - Scheduled MTP (depth up to 3, O(1) GDP tape rollback, batched verify bucketing)
//! - Exclusive flat & paged MTP (`NemoChonkMtpStepper`)
//! - Multimodal Pixtral vision turn support (`run_multimodal_turn_owned`)
//! - SSD prefix cache integration (`PrefixDisk<NemoChonkPrefixCodec>`)

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use napi::{Error, Result};
use rand::Rng;

use super::cache::{
    NemoChonkFlatCache, NemoChonkGdpDeferredTape, NemoChonkRecurrentState,
    create_nemochonk_paged_adapter_with_recency, nemochonk_paged_pool_spec,
};
use super::config::{
    BlockSpec, FfnKind, MixerKind, NEMOCHONK_PAGE_TOKENS, NemoChonkConfig, NemoChonkContextLimits,
    NemoChonkLoadOptions, load_config_from_dir,
};
use super::forward::{
    LmHeadMode, NemoChonkBlockTableCache, NemoChonkPrefillPassState,
    begin_prefill_paged_pass_cached, compute_lm_logits, forward_decode_paged_batched_cached,
    forward_decode_paged_batched_device_cached, forward_decode_paged_batched_greedy_cached,
    forward_flat, forward_prefill_paged_opt, forward_ssd_kv_decode_step,
    forward_ssd_kv_prefill_chunk, step_prefill_paged_pass,
};
use super::memory::{NemoChonkAllocateUnits, NemoChonkStateCounters, next_nemochonk_model_id};
use super::mtp::{
    MtpBatchProposalLane, NemoChonkMtpState, forward_mtp_kv_only,
    forward_mtp_kv_only_batched_segments, forward_mtp_step_with_embeds, propose_mtp_batch_lazy,
};
use super::persist::{
    BLOCK_ROWS, DEFAULT_STATE_RAM_CAP_BYTES, MIN_DISK_PERSIST_ROWS, NemoChonkDisk,
    NemoChonkPrefixState, NemoChonkStateStore, ROLLING_CHECKPOINT_STRIDE,
    SMALL_HOST_STATE_RAM_CAP_BYTES, compute_prefill_publish_boundaries_for,
    encoded_state_span_bytes, trim_state_store_ram,
};
use super::ssd_kv::{
    NEMOCHONK_SSD_KV_PAGE_TOKENS, NemoChonkSsdIndexFormat, NemoChonkSsdKvFormat,
    NemoChonkSsdKvPlan, NemoChonkSsdKvPool, NemoChonkSsdKvPreflight,
};
use super::vision::{encode_images, merge_image_embeddings, preprocess_mistral_image};
use super::weights::{NemoChonkWeightLoadOptions, NemoChonkWeights};
use crate::array::{DType, MxArray};
use crate::cache_limit::{CacheLimitGuard, PoolCacheLimitGuard};
use crate::decode_profiler::DecodeProfiler;
use crate::disk_tier::TierHandle;
use crate::disk_tier::prefix_disk::{Closer, DiskRead, DiskTelemetry};
use crate::disk_tier::state_disk::{HeldTier, Tick};
use crate::disk_tier::store::{EntryId, Lineage, StateClass};
use crate::engine::backend::{
    ChatBackend, DecodeStep, DsparkProposal, DsparkTreeGreedyResult, FinalizeArgs, MtpBackend,
    MtpStepper, MtpTurnSetup, PagedBackend, PagedPrefix, PagedSpeculativeArgs, ResetScope,
    SaveStateArgs, SpecFrontier, StreamEmitter, TurnOutput, TurnSetup, WholeTurnArgs,
};
use crate::engine::cmd::ChatCmd;
use crate::engine::decode::{TurnStreaming, run_decode_loop};
use crate::engine::finalize::compute_performance_metrics;
use crate::engine::governor::allocate::{
    Admission as GovernorAdmission, KvAdmission, Refusal, StateAdmission,
    allocate as governor_allocate,
};
use crate::engine::governor::governor::{
    DFlash2StateStatus, Failure, Governor, MemoryAccounts, ModelGuard, ModelRegistration,
    Reservation, start_under_growth_lock, whole_turn_spec,
};
use crate::engine::governor::ledger::{
    ClaimClass, ClaimSpec, NeedTiming, ReachClass, Taken as LedgerTaken, UnitRuns, Victim,
    VictimQuery, WantedChains,
};
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, HybridSchedulerState, HybridStepExecutor, NoRestoreTicket,
    ScheduledPrefillPass, ScheduledPrefixAdmission, ScheduledProposalRequest,
    ScheduledSoloTreeVerifyRequest, ScheduledSoloTreeVerifyResult, ScheduledVerifyCommit,
    ScheduledVerifyRow, SchedulerOwnerContext, StepClaims, execute_exclusive_owner_barrier,
};
use crate::engine::memory_plan::{
    KvLayout, LaneShape, LiveMemory, Margin, MemoryFootprint, MemoryPlan, PlanError, PoolInput,
    check_max_context, live_memory, max_memory_option, select_max_lanes_preserving_window,
};
use crate::engine::mtp_decode::{MtpCommitAnchor, MtpVerifyOutput};
use crate::engine::mtp_turn::{
    FlatMtpBackend, FlatMtpPrefill, MtpTurnArgs, MtpTurnOutcome, run_flat_mtp_turn, run_mtp_turn,
};
use crate::engine::paged_epilogue::FinalTokenPolicy;
use crate::engine::paged_stepper::{EvalPolicy, PagedStepModel, PagedStepper};
use crate::engine::params::{
    ChatParams, ModelGenerationDefaults, ThinkingPolicy, apply_generation_defaults,
    extract_chat_params, generated_capacity_hint,
};
use crate::engine::penalties::{
    ReasoningTracker, apply_all_penalties_with_prompt_len, apply_suppressed_open_token,
    mask_suppressed_token,
};
use crate::engine::plan::{
    DecoderPlan, ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan, SpeculativeKind,
    SpeculativePlan,
};
use crate::engine::prerender::{PromptDialect, PromptPrerenderer};
use crate::engine::prompt_parts::PendingPromptParts;
use crate::engine::scheduler::{
    MeasuredConfig, PreemptionMode, StepPlan, context_output_budget, is_paged_allocation_blocked,
};
use crate::engine::types::{ChatConfig, ChatResult};
use crate::models::forward::PREFILL_CANCELLED;
use crate::models::qwen3_5::verify_tree::LookupIndex;
use crate::models::qwen3_5::verify_tree::sampled::{
    SAMPLED_TREE_MAX_TOP_K, sampled_tree_active, submit_sampled_point_mass_chain_rows,
    walk_sampled_chain,
};
use crate::nn::Embedding;
use crate::sampling;
use crate::stream::{DeviceType, Stream, StreamContext, WiredLimitContext, WiredResidency};
use crate::tokenizer::tekken::{
    TEKKEN_ARGS_ID, TEKKEN_BEGIN_INST_ID, TEKKEN_BEGIN_THINK_ID, TEKKEN_BEGIN_TOOL_RESULTS_ID,
    TEKKEN_END_INST_ID, TEKKEN_END_THINK_ID, TEKKEN_END_TOOL_RESULTS_ID, TEKKEN_EOS_ID,
    TEKKEN_TOOL_CALLS_ID, apply_image_order, chat_image_order_v15,
};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};
use crate::tools::mistral::{MistralStreamEmitter, parse_mistral_output, parse_mistral_tokens};
use crate::transformer::KvFormat;
use crate::transformer::paged_kv_cache_adapter::{
    ColdTierContext, PagedKVCacheAdapter, PagedTurnPlan, PendingPoolWritesSnapshot, SeqId,
    synchronize_stream_checked,
};

/// Prefill chunk size (multiple of 32) matching scheduler `PREFILL_CHUNK_ROWS = 2048`
/// for single-pass short/medium prefills and bounded peak intermediate memory.
pub const PREFILL_CHUNK_TOKENS: usize = 2048;

/// Default & maximum native MTP speculative draft depth for NemoChonk.
pub const DEFAULT_MTP_DEPTH: usize = 3;
pub const MAX_MTP_DEPTH: usize = 3;

/// Maximum verify-path token width (`<= BLOCK_ROWS = 32`), preserving the
/// at-most-1 32-token block boundary crossing invariant per verify commit.
pub const MAX_VERIFY_WIDTH: usize = 32;

/// Maximum duration deferred SSD flushes may wait during continuous multi-agent
/// bursts (`open_turns.len() > 1`) or alongside a long-running decoder before a
/// turn completion or regular scheduler disk tick (`Tick::Full`) runs one
/// bounded `step_closed_bounded` pass (provided no contended prefill run is
/// currently in flight).
const DEFERRED_DISK_STALE_INTERVAL: Duration = Duration::from_secs(30);

/// Maximum combined KV blocks + segments drained per active-peer stale disk
/// pass (`PrefixDisk::step_closed_bounded`) so long >30s bursts never stall
/// active peer decode lanes with unbounded D2H across open cursors.
const STALE_CLOSED_STEP_MAX_BLOCKS: usize = 32;

/// Incremental O(1)-amortized forward tracker for whether `token_history` is
/// currently inside an open `[TOOL_CALLS] ... [ARGS]` payload.
///
/// Matches the exact semantics of backward-scanning for the most recent `[ARGS]`
/// preceded by `[TOOL_CALLS]` within 64 tokens with no intervening turn boundary
/// (`</s>`, `[INST]`, `[/INST]`, `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`) or earlier
/// `[ARGS]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ToolArgsTracker {
    scanned_len: usize,
    last_tool_calls_idx: Option<usize>,
    open_args_start: Option<usize>,
    ids: (u32, u32, u32),
}

impl ToolArgsTracker {
    pub(crate) fn reset(&mut self) {
        self.scanned_len = 0;
        self.last_tool_calls_idx = None;
        self.open_args_start = None;
    }

    pub(crate) fn update(
        &mut self,
        token_history: &[u32],
        tool_calls_id: u32,
        args_id: u32,
        eos_id: u32,
    ) -> Option<usize> {
        const MAX_TOOL_NAME_TOKENS: usize = 64;
        let ids = (tool_calls_id, args_id, eos_id);
        if self.scanned_len > token_history.len() || self.ids != ids {
            self.reset();
            self.ids = ids;
        }
        let start = self.scanned_len;
        for (offset, &tok) in token_history[start..].iter().enumerate() {
            let idx = start + offset;
            if tok == args_id {
                self.open_args_start = self
                    .last_tool_calls_idx
                    .filter(|&tc_idx| idx.saturating_sub(tc_idx) <= MAX_TOOL_NAME_TOKENS)
                    .map(|_| idx + 1);
                self.last_tool_calls_idx = None;
            } else if tok == tool_calls_id {
                self.last_tool_calls_idx = Some(idx);
                self.open_args_start = None;
            } else if is_tool_args_turn_boundary(tok, eos_id) {
                self.last_tool_calls_idx = None;
                self.open_args_start = None;
            }
        }
        self.scanned_len = token_history.len();
        self.open_args_start
    }
}

/// Per-sequence scheduled MTP drafting & solo SAM lookup state.
#[derive(Clone)]
pub struct NemoChonkMtpLane {
    /// Target token frontier (number of tokens committed in target KV + GDP).
    pub frontier: u32,
    /// Post-final-norm target hidden state `[1, D]` BF16 at position `frontier - 1`.
    pub seed_hidden: Option<MxArray>,
    /// 1-layer flat DSA cache holding `frontier - 1` committed shifted pairs.
    pub mtp_state: NemoChonkMtpState,
    /// Online suffix-automaton (SAM) prompt lookup index (128K trailing window).
    pub(crate) lookup_index: LookupIndex,
    /// Logical `token_history.len()` last verified against `lookup_index` for O(1) sync.
    pub(crate) lookup_synced_len: usize,
    /// Whether the most recent solo SAM chain verify accepted its full offered chain (`keep == K`).
    pub(crate) last_full_accept: bool,
    /// Lazily cached decoded text mirror `(source_token_len, text)` capped at the
    /// trailing 256 KiB of prompt / tool-result text for JSON-escaped
    /// `[TOOL_CALLS]...[ARGS]` lookup. Cleared on reset/evict/park.
    pub(crate) decoded_text_mirror: Option<(usize, String)>,
    /// Incremental JSON string quote-parity cache `(args_start, synced_len, in_string, escaped)`
    /// for long `[TOOL_CALLS]...[ARGS]` payloads (> 48 tokens after `[ARGS]`).
    pub(crate) json_args_parity: Option<(usize, usize, bool, bool)>,
    /// Incremental O(1)-amortized tracker for open `[TOOL_CALLS]...[ARGS]` regions.
    pub(crate) tool_args_tracker: ToolArgsTracker,
}

impl NemoChonkMtpLane {
    pub(crate) fn new(
        frontier: u32,
        seed_hidden: Option<MxArray>,
        mtp_state: NemoChonkMtpState,
    ) -> Self {
        Self {
            frontier,
            seed_hidden,
            mtp_state,
            lookup_index: LookupIndex::new(),
            lookup_synced_len: 0,
            last_full_accept: false,
            decoded_text_mirror: None,
            json_args_parity: None,
            tool_args_tracker: ToolArgsTracker::default(),
        }
    }
}

/// Open uncommitted solo SAM chain verify state held between
/// [`HybridSchedulerBackend::try_verify_scheduled_solo_tree`] and
/// [`HybridSchedulerBackend::commit_scheduled_solo_verify_tree_with_continue`] /
/// [`HybridSchedulerBackend::abort_scheduled_solo_verify_tree`].
struct PendingSoloChainVerify {
    seq_id: SeqId,
    anchor_pos: u32,
    chain_tokens: Vec<u32>,
    tape: Arc<NemoChonkGdpDeferredTape>,
    /// `[K, D]` BFloat16 post-final-norm target hiddens for this solo chain.
    verify_hiddens: MxArray,
    saved_pool_snapshot: Option<PendingPoolWritesSnapshot>,
}

/// Deferred or single-step GDP recurrent state held between `run_scheduled_verify(_device)`
/// and `commit_scheduled_verify`.
enum PendingVerifyGdp {
    /// Multi-step verify (`K > 1`): compact deferred tape for O(1) `gdp_replay_commit_lane`.
    Deferred {
        tape: Arc<NemoChonkGdpDeferredTape>,
        lane: usize,
    },
    /// Single-step AR peer (`K == 1`): direct post-step state (zero tape allocation).
    SingleStep(NemoChonkRecurrentState),
}

/// Open verify state held between `run_scheduled_verify(_device)` and `commit_scheduled_verify`.
struct PendingVerifyLane {
    first_position: u32,
    tokens: Vec<u32>,
    needs_patch: bool,
    speculative: bool,
    gdp: PendingVerifyGdp,
    /// `[K, D]` BFloat16 post-final-norm target hiddens for this lane's verify rows.
    verify_hiddens: MxArray,
}

/// Resolved prefix split returned by [`NemoChonkInner::prime_prefix_state`].
#[derive(Clone, Debug)]
pub struct NemoChonkPrefixInfo {
    pub effective_cached_prefix_len: usize,
    pub suffix_len: usize,
    pub full_tokens: Vec<u32>,
    pub cache_salt: u64,
    /// Whether the sequence's GDP recurrent state is already aligned at
    /// `effective_cached_prefix_len` (either warm live continuation or restored
    /// from RAM/SSD `HybridStateStore`).
    pub state_aligned: bool,
    /// Where the reused prompt prefix came from:
    /// `"warm_live"`, `"ram_state"`, `"ssd_state"`, or `"none"`.
    pub match_source: &'static str,
}

impl PagedPrefix for NemoChonkPrefixInfo {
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

/// Saved `PagedKVCacheAdapter` sizing & admission configuration so
/// [`NemoChonkInner::deactivate_ssd_kv_and_restore_paged`] can recreate the
/// multi-lane in-VRAM pool cleanly at `runway_blocks` after an SSD-KV turn.
#[derive(Clone)]
struct SavedPagedPoolConfig {
    max_blocks: u32,
    runway_blocks: u32,
    block_size: u32,
    bytes_per_block: u64,
    memory_ceiling: u64,
    recency: Arc<mlx_paged_attn::CacheRecency>,
}

fn ssd_kv_env_force_enabled() -> bool {
    let Ok(raw) = std::env::var("MLX_NEMOCHONK_SSD_KV_FORCE") else {
        return false;
    };
    let trimmed = raw.trim();
    trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
}

/// Core state owned exclusively by the NemoChonk model thread.
pub struct NemoChonkInner {
    pub(crate) weights: NemoChonkWeights,
    pub(crate) tokenizer: Arc<Qwen3Tokenizer>,
    pub(crate) embedding: Embedding,
    pub(crate) kv_format: KvFormat,
    pub(crate) generation_defaults: ModelGenerationDefaults,
    pub(crate) paged_adapter: Option<PagedKVCacheAdapter>,
    pub(crate) ssd_kv_plan: Option<NemoChonkSsdKvPlan>,
    pub(crate) ssd_kv: Option<NemoChonkSsdKvPool>,
    ssd_kv_owner: Option<(SeqId, u64)>,
    ssd_kv_decode_step: u64,
    pending_ssd_wave_sel_next: Vec<(usize, MxArray)>,
    pending_ssd_wave_pinned_block: Option<u32>,
    paged_restore_pending: bool,
    preserve_warm_paged_on_abort: bool,
    pub(crate) physical_window_tokens: u32,
    saved_pool_init: Option<SavedPagedPoolConfig>,
    turn_explicit_max_new_tokens: Option<usize>,
    block_table_cache: NemoChonkBlockTableCache,
    prefill_block_table_cache: NemoChonkBlockTableCache,
    warmup_active: bool,
    pub(crate) _cache_limit_guard: CacheLimitGuard,
    pub(crate) _pool_cache_limit_guard: Option<PoolCacheLimitGuard>,
    pub(crate) wired_residency: Option<Arc<WiredResidency>>,
    pub(crate) wired_limit_bytes_val: Option<u64>,
    pub(crate) max_lanes: u32,
    pub(crate) effective_window_tokens: u32,
    pub(crate) paged_block_capacity: u32,
    pub(crate) paged_block_size: u32,
    pub(crate) force_serial: bool,

    // Flat (serial / multimodal / fallback) cache & session state.
    // Lazily allocated (`None` in paged mode until a flat/multimodal turn runs).
    pub(crate) flat_cache: Option<NemoChonkFlatCache>,
    pub(crate) flat_caches_desynced: bool,
    pub(crate) cached_token_history: Vec<u32>,
    pub(crate) turn_cancel: Option<Arc<AtomicBool>>,

    // Active paged sequence for single-session `PagedBackend` hooks.
    pub(crate) active_paged_seq: SeqId,

    // Per-sequence live GDP recurrent states (keyed by SeqId).
    pub(crate) seq_recurrent: BTreeMap<SeqId, NemoChonkRecurrentState>,

    // Per-sequence scheduled MTP lanes & open verify waves.
    pub(crate) seq_mtp: HashMap<SeqId, NemoChonkMtpLane>,
    pending_verify: HashMap<SeqId, PendingVerifyLane>,
    pending_verify_pool_snapshot: Option<PendingPoolWritesSnapshot>,
    pending_solo_verify: Option<PendingSoloChainVerify>,

    // Pending seed handed from `prefill_flat_mtp` / `admit_paged_speculative_decode`
    // to `MtpBackend::begin_mtp_decode`.
    pending_mtp_seed: Option<ExclusiveMtpSeed>,

    // Per-turn image permutation computed during Tekken v15 normalization in
    // `render_prompt` / `validate_image_messages_budget` and consumed by
    // `run_multimodal_turn_owned` so reordered parallel tool results keep each
    // image paired with its matching `[IMG]` placeholder run.
    pending_image_order: RefCell<Option<Vec<usize>>>,

    // Per-sequence last published block-aligned depth, cache salt, lazy
    // candidate turn-boundary snapshot `(row, state)`, mid-prefill publish
    // boundaries, cache-reuse eligibility, static/dynamic prefix breakpoints,
    // and resumable layer-pass prefill runs.
    seq_published_rows: HashMap<SeqId, usize>,
    seq_cache_salts: HashMap<SeqId, u64>,
    seq_reuse_cache: HashMap<SeqId, bool>,
    seq_prompt_lens: HashMap<SeqId, usize>,
    seq_static_breaks: HashMap<SeqId, Vec<usize>>,
    seq_dynamic_breaks: HashMap<SeqId, Vec<usize>>,
    seq_prefill_anchor: HashMap<SeqId, usize>,
    pub(crate) seq_boundary_candidate: HashMap<SeqId, (usize, NemoChonkRecurrentState)>,
    pending_prefill_publishes: Vec<PendingPrefillPublish>,
    prefill_runs: HashMap<SeqId, NemoChonkPrefillRun>,
    prefill_ms_per_block_tok: Option<f64>,
    pub(crate) open_turns: HashSet<SeqId>,
    disk_flush_deferred: bool,
    first_deferred_disk_at: Option<Instant>,
    last_prefill_slice_synced: bool,

    // Active paged sequence & governor tracking.
    pub(crate) seq_used_state_block: HashMap<SeqId, u64>,
    pub(crate) active_scheduled_seqs: HashSet<SeqId>,
    pub(crate) wanted_chains: WantedChains,
    pub(crate) published_landing_pages: u32,
    pub(crate) state_counters: NemoChonkStateCounters,

    // Content-addressed RAM + SSD prefix state tier.
    pub(crate) states: NemoChonkStateStore,
    pub(crate) state_ram_cap: u64,
    pub(crate) disk: Option<NemoChonkDisk>,
    pub(crate) telemetry: Arc<DiskTelemetry>,

    // Governor model registration — MUST stay declared AFTER `paged_adapter`,
    // `_pool_cache_limit_guard`, `states`, and `disk` so `Drop` frees disk,
    // KV pool, and parked states BEFORE unregistering from `MemoryGovernor`.
    pub(crate) memory_registration: Option<ModelGuard<'static>>,

    #[cfg(any(test, feature = "test-hooks"))]
    multimodal_cancel_before_commit: Option<Arc<AtomicBool>>,
    #[cfg(any(test, feature = "test-hooks"))]
    recorded_prefill_chunk_ranges: Vec<(usize, usize)>,
    #[cfg(any(test, feature = "test-hooks"))]
    force_live_metal_disk_deferral: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    force_partial_kv_cap: Option<u32>,
    #[cfg(any(test, feature = "test-hooks"))]
    force_rolling_checkpoint_stride: Option<usize>,
    #[cfg(any(test, feature = "test-hooks"))]
    fail_next_rolling_checkpoint_eval: Option<String>,
    #[cfg(any(test, feature = "test-hooks"))]
    force_deferred_disk_stale_interval: Option<Duration>,
    #[cfg(any(test, feature = "test-hooks"))]
    prefill_error_stream_drains: usize,
}

/// Held SSD tier + state store set aside by [`HybridSchedulerBackend::hold_state_tier`]
/// during load-time warmup so scratch turns never touch or evict persisted state.
struct HeldNemoChonkTier {
    disk: Option<NemoChonkDisk>,
    cold: Option<ColdTierContext>,
    states: NemoChonkStateStore,
    counters: NemoChonkStateCounters,
    prefill_rate: Option<f64>,
}

/// How [`NemoChonkInner::flush_turn_boundary_state_with_mode`] drives
/// [`NemoChonkDisk`] after closing a sequence's cursor.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DiskFlushMode {
    /// Defer synchronous `disk.step_now` (and its `PoolBlocks::begin` GPU sync)
    /// while another peer lane is still open on live Metal/CUDA; run non-blocking
    /// `poll_landings` and record `disk_flush_deferred = true`.
    Defer,
    /// Bounded active-peer stale writeback via `disk.step_closed_bounded(..., 32)`:
    /// drains closed owing cursors without touching open active peer cursors.
    StepClosedBounded,
    /// Flush immediately via `disk.step_now` (zero-copy `StorageModeShared`
    /// block pinning when available) on final-peer completion.
    StepNow,
    /// Flush immediately via `disk.step_now_eager`, materializing victim KV
    /// blocks synchronously into host memory without GPU pins so preemption
    /// can immediately release and reclaim 100% of the victim's blocks under
    /// pool pressure without losing its SSD checkpoint.
    StepNowEager,
}

/// Resumable per-sequence layer-pass prefill state held across
/// [`ScheduledPrefillPass::Paused`] yields so peer decode waves interleave
/// every `~PREFILL_PASS_MS` (~100 ms) instead of blocking behind full 48-block
/// 2048-token prefills.
struct NemoChonkPrefillRun {
    slice_start: usize,
    slice_end: usize,
    next_subchunk_start: usize,
    total_blocks: usize,
    active_chunk: Option<NemoChonkPrefillPassState>,
    recorded_in_chunk: u32,
}

impl NemoChonkPrefillRun {
    fn progress_rows(&self) -> u32 {
        let completed_subchunks = self.next_subchunk_start.saturating_sub(self.slice_start);
        let in_chunk = match self.active_chunk.as_ref() {
            Some(pass) => (pass.t_len * pass.next_block_idx) / self.total_blocks.max(1),
            None => 0,
        };
        (completed_subchunks + in_chunk) as u32
    }
}

struct PendingPrefillPublish {
    seq_id: SeqId,
    tokens: Vec<u32>,
    salt: u64,
    row: usize,
    state: NemoChonkRecurrentState,
    class: StateClass,
    is_head: bool,
    expedite: bool,
}

struct ExclusiveMtpSeed {
    mtp_state: NemoChonkMtpState,
    committed_len: usize,
    is_paged: bool,
    seq_id: SeqId,
}

impl Drop for NemoChonkInner {
    fn drop(&mut self) {
        self.drain_pending_prefill_publishes(None);
        if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.paged_adapter.as_mut()) {
            disk.dispose_cleanly(&mut self.states, adapter);
        }
    }
}

/// Engine wrapper driven by `ModelThread`: either multi-lane `HybridSchedulerState`
/// or serial `NemoChonkInner` when `MLX_SERVE_FORCE_SERIAL=1` or paged pool is unavailable.
pub enum NemoChonkEngine {
    Paged(Box<HybridSchedulerState<NemoChonkInner>>),
    Flat(Box<NemoChonkInner>),
}

/// Exact per-token byte cost of NemoChonk's 1-layer flat DSA MTP cache:
/// - BF16 K/V (`head_dim * 2 * 2`, 1,024 B for `head_dim = 256`)
/// - plus FP8 E4M3FN+UE8M0 indexer (`index_dim + 1`, 129 B -> 1,153 B/tok)
///   when `fp8_index` is active, or BF16 indexer (`index_dim * 2`, 256 B -> 1,280 B/tok).
#[inline]
pub(crate) fn mtp_bytes_per_token_for_dims(
    head_dim: usize,
    index_dim: usize,
    fp8_index: bool,
) -> u64 {
    let head_dim = head_dim as u64;
    let index_dim = index_dim as u64;
    let idx_bytes = if fp8_index {
        index_dim.saturating_add(1)
    } else {
        index_dim.saturating_mul(2)
    };
    (head_dim * 2 * 2).saturating_add(idx_bytes)
}

#[inline]
pub(crate) fn mtp_bytes_per_token_for(config: &NemoChonkConfig, fp8_index: bool) -> u64 {
    let index_dim = config
        .mtp
        .as_ref()
        .and_then(|m| m.dsa.as_ref())
        .map_or_else(|| config.dsa_index_dim(), |d| d.head_dim);
    mtp_bytes_per_token_for_dims(config.head_dim, index_dim, fp8_index)
}

/// Size upfront paged KV pool `initial_blocks` when zero-copy CUDA VMM
/// (`cuMemMap` in-place growth) is active.
///
/// On Metal (or non-VMM pools), preserves scaled `initial_blocks` to avoid
/// copy-on-grow stalls. On CUDA VMM, mid-run Windows WDDM `D3DKMTMakeResident`
/// page-commit stalls can freeze decode waves for 1.5–4.5 s when the pool
/// starts at tiny `runway_blocks` (~101 MiB) and grows mid-burst.
/// When dynamic VRAM headroom after weights (`available_headroom_bytes`) is
/// abundant, pre-size `initial_blocks` generously while keeping tighter hosts
/// lean and strictly respecting `max_blocks` and `available_headroom_bytes`:
/// - `>= 16 GiB` headroom -> target up to `4 GiB` upfront
/// - `>= 8 GiB` headroom  -> target up to `2 GiB` upfront
/// - `>= 4 GiB` headroom  -> target up to `1 GiB` upfront
/// - `< 4 GiB` headroom   -> stay lean at `runway_blocks`
#[inline]
pub(crate) fn clamp_initial_blocks_for_zero_copy_cuda_vmm(
    initial_blocks: u32,
    runway_blocks: u32,
    max_blocks: u32,
    bytes_per_block: u64,
    available_headroom_bytes: u64,
    zero_copy_cuda_vmm: bool,
) -> u32 {
    if !zero_copy_cuda_vmm {
        return initial_blocks.max(runway_blocks).min(max_blocks).max(1);
    }
    const GIB: u64 = 1u64 << 30;
    let target_bytes = if available_headroom_bytes >= 16 * GIB {
        4 * GIB
    } else if available_headroom_bytes >= 8 * GIB {
        2 * GIB
    } else if available_headroom_bytes >= 4 * GIB {
        GIB
    } else {
        0
    };
    let bpb = bytes_per_block.max(1);
    let capped_bytes = target_bytes.min(available_headroom_bytes / 4);
    // Align down to 256-block multiples so VMM planes start cleanly on 2 MiB
    // physical granularity boundaries without wasted trailing slack.
    let target_blocks = ((capped_bytes / bpb).min(u64::from(u32::MAX)) as u32) & !255u32;
    target_blocks.max(runway_blocks).min(max_blocks).max(1)
}

/// Compute the effective geometric VMM growth `max_step` in blocks.
///
/// On Windows (`is_windows == true`), caps `max_step` to at most `512 MiB`
/// worth of blocks (floored at `extent_blocks`) instead of `16 * extent_blocks`
/// (`+2.13 GiB`), so any rare mid-run VMM grow stays small and avoids
/// multi-second WDDM `D3DKMTMakeResident` stalls.
#[inline]
pub(crate) fn effective_vmm_growth_max_step_blocks(
    extent_blocks: u32,
    max_blocks: u32,
    bytes_per_block: u64,
    zero_copy_resizable: bool,
    is_windows: bool,
) -> u32 {
    let mut max_step = geometric_max_step_blocks(extent_blocks, max_blocks, bytes_per_block);
    if is_windows {
        const WINDOWS_MAX_GROW_BYTES: u64 = 512u64 << 20;
        let bpb = bytes_per_block.max(1);
        let cap_blocks = (WINDOWS_MAX_GROW_BYTES / bpb).min(u64::from(u32::MAX)) as u32;
        max_step = max_step.min(cap_blocks).max(extent_blocks);
    } else if max_blocks >= 4096 && zero_copy_resizable {
        max_step = max_step.max(extent_blocks.saturating_mul(16));
    }
    max_step.min(max_blocks.max(1)).max(1)
}

/// Synchronize the generation stream and default GPU stream when a GPU backend
/// is available, or fall back cleanly on CPU-only hosts where `DeviceType::Gpu`
/// has no backend.
#[inline]
fn synchronize_gpu_streams_if_available() {
    Stream::generation().synchronize();
    if crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available() {
        Stream::default(DeviceType::Gpu).synchronize();
    }
    crate::array::synchronize();
}

/// Flush any lazy native pool-write graphs and synchronize streams before
/// releasing/purging paged KV blocks or migrating live pages to SSD-KV.
///
/// Returns `Err` if `eval_pending_pool_writes` fails (after discarding dirty
/// pending write graphs and synchronizing streams) so warm migration callers
/// never copy stale/unmaterialized pages.
fn drain_paged_writes_before_release(adapter: &mut PagedKVCacheAdapter) -> Result<()> {
    synchronize_gpu_streams_if_available();
    let eval_res = adapter.eval_pending_pool_writes();
    if eval_res.is_err() {
        adapter.discard_pending_pool_writes();
    }
    synchronize_gpu_streams_if_available();
    eval_res.map_err(|err| {
        Error::from_reason(format!(
            "nemochonk: failed to flush pending paged KV pool writes: {err}"
        ))
    })
}

/// Default DSA K/V cache format for NemoChonk: `Int8` on Metal and SM>=8 CUDA GPUs
/// (halving paged K/V memory with native int8 attention kernels), `Bf16` otherwise.
#[inline]
pub fn default_nemochonk_kv_format() -> KvFormat {
    if crate::accelerator::host_has_metal() || crate::kernels::nemochonk::cuda_kernels_available() {
        KvFormat::Int8
    } else {
        KvFormat::Bf16
    }
}

/// Parse `kv_format` option string (`None` or empty -> [`default_nemochonk_kv_format()`],
/// `"fp8"` -> `Fp8` on CUDA, `"int8"` -> `Int8`, `"bf16"` -> `Bf16`, case-insensitive).
pub fn resolve_kv_format(raw: Option<&str>) -> Result<KvFormat> {
    resolve_kv_format_for_mode(raw, false, None)
}

/// Resolve `kv_format` for a load, honoring `force_serial` and `config.dsa.fp8_kv_cache`:
/// - Serial mode disables paged attention and grows flat BF16 slabs (`NemoChonkFlatCache`),
///   so omitted `kv_format` defaults to `Bf16` and explicit `"int8"`/`"fp8"` are rejected.
/// - On SM>=8 CUDA when `config.dsa.fp8_kv_cache` is true and `kv_format` is omitted,
///   automatically selects native per-128 pow2 `KvFormat::Fp8`.
fn resolve_kv_format_for_mode(
    raw: Option<&str>,
    force_serial: bool,
    config: Option<&NemoChonkConfig>,
) -> Result<KvFormat> {
    match raw.map(str::trim) {
        None | Some("") => {
            if force_serial {
                Ok(KvFormat::Bf16)
            } else if crate::kernels::nemochonk::cuda_kernels_available()
                && config.is_some_and(|c| c.dsa.as_ref().is_some_and(|d| d.fp8_kv_cache))
            {
                Ok(KvFormat::Fp8)
            } else {
                Ok(default_nemochonk_kv_format())
            }
        }
        Some(s) if s.eq_ignore_ascii_case("fp8") => {
            if force_serial {
                Err(Error::from_reason(
                    "NemoChonk serial mode (MLX_SERVE_FORCE_SERIAL=1) uses flat BF16 cache and does not support kvFormat='fp8'",
                ))
            } else if !crate::kernels::nemochonk::cuda_kernels_available() {
                Err(Error::from_reason(
                    "NemoChonk kvFormat='fp8' requires SM>=8 CUDA GPU with NemoChonk CUDA kernels",
                ))
            } else {
                Ok(KvFormat::Fp8)
            }
        }
        Some(s) if s.eq_ignore_ascii_case("int8") => {
            if force_serial {
                Err(Error::from_reason(
                    "NemoChonk serial mode (MLX_SERVE_FORCE_SERIAL=1) uses flat BF16 cache and does not support kvFormat='int8'",
                ))
            } else {
                Ok(KvFormat::Int8)
            }
        }
        Some(s) if s.eq_ignore_ascii_case("bf16") => Ok(KvFormat::Bf16),
        Some(other) => Err(Error::from_reason(format!(
            "NemoChonk unsupported kvFormat {other:?} (expected 'fp8', 'int8', or 'bf16')"
        ))),
    }
}

/// Snapshot metadata returned from the model thread after loading [`NemoChonkInner`].
pub struct LoadedNemoChonkMeta {
    pub config: NemoChonkConfig,
    pub tokenizer: Arc<Qwen3Tokenizer>,
    pub limits: NemoChonkContextLimits,
    pub governor_model_id: Option<u64>,
    pub max_lanes: u32,
    pub paged_active: bool,
    pub mtp_active: bool,
    pub vision_active: bool,
    pub closer: Option<Weak<Closer>>,
    pub state_tier: TierHandle,
    pub telemetry: Arc<DiskTelemetry>,
}

impl NemoChonkInner {
    /// Load a NemoChonk checkpoint directory, size the paged DSA KV+index pool
    /// via [`MemoryPlan`], wire Metal residency and cache-limit guards, and open
    /// the optional SSD [`NemoChonkDisk`] prefix cache.
    pub fn load_from_dir(
        model_path: &Path,
        options: Option<&NemoChonkLoadOptions>,
    ) -> Result<Self> {
        struct PrecompileJoinGuard(Option<std::thread::JoinHandle<()>>);
        impl PrecompileJoinGuard {
            fn join(&mut self) {
                if let Some(handle) = self.0.take() {
                    let _ = handle.join();
                }
            }
        }
        impl Drop for PrecompileJoinGuard {
            fn drop(&mut self) {
                self.join();
            }
        }

        // Overlap parallel cold NVRTC module precompilation 100% with SSD
        // weight loading on CUDA SM >= 80 (no-op on Metal/CPU; ~5 ms when warm).
        let mut precompile_guard = PrecompileJoinGuard(
            (crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu)
                .then(|| {
                    std::thread::spawn(|| unsafe {
                        mlx_sys::mlx_nemochonk_cuda_precompile();
                    })
                }),
        );

        let default_opts = NemoChonkLoadOptions::default();
        let opts = options.unwrap_or(&default_opts);
        let force_serial = HybridSchedulerState::<NemoChonkInner>::force_serial();

        let (config, _cfg_path) = load_config_from_dir(model_path)?;
        let kv_format =
            resolve_kv_format_for_mode(opts.kv_format.as_deref(), force_serial, Some(&config))?;
        let tokenizer = load_nemochonk_tokenizer(model_path)?;

        let weight_opts = NemoChonkWeightLoadOptions {
            load_mtp: opts.enable_mtp.unwrap_or(true),
            load_vision: opts.load_vision.unwrap_or(true),
        };
        let weights = NemoChonkWeights::load_from_dir(model_path, &config, &weight_opts)?;
        let embedding = Embedding::from_weight(&weights.tok_embeddings)?;

        let eos_id = tokenizer
            .tekken()
            .map_or(TEKKEN_EOS_ID, |t| t.eos_token_id());
        // Mistral 5 / NemoChonk recommended generation defaults.
        let generation_defaults = ModelGenerationDefaults {
            temperature: Some(1.0),
            top_k: None,
            top_p: Some(1.0),
            min_p: Some(0.005),
            repetition_penalty: None,
            do_sample: Some(true),
            eos_token_ids: vec![eos_id],
        };

        let max_memory_bytes = max_memory_option("nemochonk", opts.max_memory_bytes)?;
        let max_context_tokens = parse_max_context_tokens(opts.max_context_tokens)?;

        let resident_bytes = weights.resident_bytes as u64;
        let cache_limit_guard = crate::cache_limit::coordinator().register(resident_bytes.max(1));

        let num_dsa = config.num_dsa_layers();
        let block_size = NEMOCHONK_PAGE_TOKENS;
        let trained_window = config
            .max_position_embeddings
            .clamp(block_size as usize, u32::MAX as usize) as u32;
        let gdp_state_bytes = NemoChonkRecurrentState::byte_size(&config) as u64;
        let mtp_loaded = weights.mtp.is_some();
        let mtp_fp8_index = crate::kernels::nemochonk::cuda_kernels_available()
            && config
                .mtp
                .as_ref()
                .and_then(|m| m.dsa.as_ref())
                .or(config.dsa.as_ref())
                .is_some_and(|d| d.fp8_indexer);
        // Lightweight per-token 1-layer flat DSA MTP cache (1,153 B/tok FP8 index; 1,280 B/tok BF16).
        let mtp_bytes_per_token: u64 = if mtp_loaded {
            mtp_bytes_per_token_for(&config, mtp_fp8_index)
        } else {
            0
        };

        if !force_serial && num_dsa > 0 {
            crate::array::memory::synchronize_and_clear_cache();
        }
        let live = live_memory().unwrap_or(LiveMemory {
            working_set_bytes: resident_bytes.saturating_add(16 << 30),
            active_bytes: resident_bytes,
            registered_pool_bytes: 0,
        });

        let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
        let (
            paged_adapter,
            pool_guard,
            memory_registration,
            max_lanes,
            effective_window_tokens,
            physical_window_tokens,
            paged_block_capacity,
            wired_limit_bytes_val,
            ssd_kv_plan,
            saved_pool_init,
        ) = if num_dsa > 0 {
            let use_fp8_index = crate::kernels::nemochonk::cuda_kernels_available()
                && config.dsa.as_ref().is_some_and(|d| d.fp8_indexer);
            let kv_layout = KvLayout::of(
                num_dsa,
                config.n_kv_heads as i32,
                config.head_dim as i32,
                DType::BFloat16,
                kv_format,
            )
            .with_index_rows(config.dsa_index_dim() as u64, u64::from(block_size))
            .with_fp8_ue8m0_index(use_fp8_index);

            let bytes_per_block = kv_layout.page_bytes();
            let state_staging_bytes = if force_serial || opts.cache_disk.as_deref() == Some("0") {
                0
            } else {
                encoded_state_span_bytes(&config).unwrap_or(gdp_state_bytes)
            };

            let footprint = MemoryFootprint {
                working_set_bytes: live.working_set_bytes,
                max_memory_bytes,
                active_bytes: live.active_bytes.max(resident_bytes),
                other_pool_bytes: live.registered_pool_bytes,
                staging_bytes: if force_serial {
                    0
                } else {
                    mlx_paged_attn::RESTORE_STAGING_BYTES
                },
                state_staging_bytes,
                draft_weights_bytes: 0,
                held_back_bytes: 0,
                margin: if force_serial {
                    Margin::Unguarded
                } else {
                    Margin::Ledger
                },
            };

            // Up to 4 concurrent lanes on < 256 GiB hosts, up to 8 on >= 256 GiB.
            let target_max_lanes: u32 = if force_serial {
                1
            } else if live.working_set_bytes >= (256u64 << 30) {
                8
            } else {
                4
            };

            // Initial runway must exceed one lane's GDP recurrent-state block
            // equivalent plus starter KV runway so first-turn admission fits
            // without a forced grow stall.
            let recurrent_equiv_blocks = gdp_state_bytes
                .div_ceil(bytes_per_block.max(1))
                .min(u32::MAX as u64) as u32;
            let runway_blocks: u32 = 64u32.saturating_add(recurrent_equiv_blocks).max(256);
            let eval_for_lanes = |lanes: u32| -> std::result::Result<MemoryPlan, PlanError> {
                let lanes_u64 = u64::from(lanes.max(1));
                let transient_fn = |window: u32| -> u64 {
                    let chunk = u64::from(window).min(PREFILL_CHUNK_TOKENS as u64);
                    // Prefill activation peak: ~8 * chunk * dim * 2 bytes.
                    let prefill = chunk.saturating_mul(config.dim as u64).saturating_mul(16);
                    // Decode activation peak across `lanes` concurrent lanes.
                    let decode = lanes_u64
                        .saturating_mul(config.dim as u64)
                        .saturating_mul(32);
                    prefill.max(decode)
                };
                let state_fn = |window: u32| -> u64 {
                    let per_lane = gdp_state_bytes
                        .saturating_add(mtp_bytes_per_token.saturating_mul(u64::from(window)));
                    lanes_u64.saturating_mul(per_lane)
                };
                let pool_input = PoolInput {
                    shape: LaneShape {
                        trained: trained_window,
                        lane_bytes: gdp_state_bytes,
                        layout: kv_layout,
                        scratch_rows: (MAX_MTP_DEPTH + 1) as u64,
                        transient: &transient_fn,
                    },
                    bytes_per_block,
                    layers: num_dsa as u64,
                    runway_blocks,
                    explicit_mib: None,
                    lane_in_pool: false,
                    state: &state_fn,
                };
                let mut plan = MemoryPlan::evaluate(footprint, Some(pool_input))?;
                if let Some(ref mut p) = plan.pool {
                    p.lanes = lanes;
                }
                Ok(plan)
            };

            let (plan, chosen_lanes) =
                select_max_lanes_preserving_window(target_max_lanes, eval_for_lanes, |p| {
                    p.pool.as_ref().map(|pool| pool.lane.window.maximum())
                })
                .map_err(|e| Error::from_reason(e.message("nemochonk")))?;

            let pool_plan = plan.pool.as_ref().ok_or_else(|| {
                Error::from_reason("nemochonk memory plan produced no paged KV pool plan")
            })?;

            let ssd_kv_format = match kv_format {
                KvFormat::Fp8 => NemoChonkSsdKvFormat::Fp8,
                KvFormat::Int8 => NemoChonkSsdKvFormat::Int8,
                _ => NemoChonkSsdKvFormat::Bf16,
            };
            let ssd_idx_format = if use_fp8_index {
                NemoChonkSsdIndexFormat::Fp8
            } else {
                NemoChonkSsdIndexFormat::Bf16
            };
            let physical_window_unclamped = pool_plan.lane.window.maximum().max(block_size);
            let pool_budget_bytes = u64::from(pool_plan.max_blocks).saturating_mul(bytes_per_block);
            let ssd_kv_plan = NemoChonkSsdKvPlan::resolve(
                &config,
                ssd_kv_format,
                ssd_idx_format,
                physical_window_unclamped,
                trained_window,
                pool_budget_bytes,
                max_context_tokens,
                force_serial,
            );

            let (physical_window, eff_window) = if let Some(ref ssd_plan) = ssd_kv_plan {
                if let Some(req) = max_context_tokens
                    && req > ssd_plan.virtual_window_tokens
                {
                    return Err(Error::from_reason(format!(
                        "nemochonk: requested max_context_tokens ({req}) exceeds SSD-KV virtual context window ({})",
                        ssd_plan.virtual_window_tokens
                    )));
                }
                let phys = max_context_tokens
                    .map_or(ssd_plan.physical_window_tokens, |req| {
                        req.min(ssd_plan.physical_window_tokens)
                    })
                    .max(block_size);
                let virt = max_context_tokens
                    .map_or(ssd_plan.virtual_window_tokens, |req| {
                        req.min(ssd_plan.virtual_window_tokens)
                    })
                    .max(phys);
                tracing::info!(
                    target: "mlx_core::nemochonk::ssd_kv",
                    "NemoChonk ssd_kv: kv={:?}, idx={:?}, virtual_window={}, physical_ram={}, hot_slots={}/layer, index={:.1} MiB, budget={:.1} MiB",
                    ssd_plan.kv_format,
                    ssd_plan.index_format,
                    virt,
                    phys,
                    ssd_plan.hot_slots_per_layer,
                    ssd_plan.index_bytes as f64 / (1024.0 * 1024.0),
                    ssd_plan.budget_bytes as f64 / (1024.0 * 1024.0),
                );
                (phys, virt)
            } else {
                check_max_context(pool_plan.lane.window, plan.bound, max_context_tokens)
                    .map_err(|e| Error::from_reason(e.message("nemochonk")))?;
                let eff = max_context_tokens
                    .map_or(pool_plan.lane.window.maximum(), |req| {
                        req.min(pool_plan.lane.window.maximum())
                    })
                    .max(block_size);
                (eff, eff)
            };
            let wired_bytes = plan.hard_budget_bytes;

            if force_serial {
                (
                    None,
                    None,
                    None,
                    1,
                    eff_window,
                    physical_window,
                    0,
                    Some(wired_bytes),
                    None,
                    None,
                )
            } else {
                // Size pool block ceiling for `physical_window` plus multi-lane headroom.
                let min_blocks_for_window = physical_window.div_ceil(block_size).saturating_add(2);
                let max_blocks = pool_plan
                    .max_blocks
                    .max(min_blocks_for_window)
                    .min(pool_plan.max_blocks.max(runway_blocks));
                let min_initial_blocks = pool_plan.runway_blocks.min(max_blocks).max(1);
                let zero_copy_cuda_vmm = !crate::accelerator::host_has_metal()
                    && crate::accelerator::cuda_ops_available()
                    && unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() };
                let initial_blocks = clamp_initial_blocks_for_zero_copy_cuda_vmm(
                    pool_plan.initial_blocks,
                    pool_plan.runway_blocks,
                    max_blocks,
                    bytes_per_block,
                    plan.dynamic_budget_bytes,
                    zero_copy_cuda_vmm,
                );

                let (pa_cfg, cache_dtype, page_layout, index_dtype) =
                    nemochonk_paged_pool_spec(&config, block_size, kv_format)?;
                let gov = crate::engine::governor::governor();
                let model_id = next_nemochonk_model_id();
                let registration = ModelRegistration {
                    model_id,
                    hard_budget: plan.hard_budget_bytes,
                    untracked: plan.untracked_reserve_bytes(),
                    page_bytes: bytes_per_block,
                };
                let load_with_blocks =
                    |blocks: u32| -> Result<(ModelGuard<'static>, PagedKVCacheAdapter)> {
                        let projected_bytes =
                        mlx_paged_attn::LayerKVPool::projected_initial_resident_bytes_with_index_dtype(
                            &pa_cfg,
                            blocks,
                            max_blocks,
                            cache_dtype,
                            page_layout,
                            index_dtype,
                        )
                        .unwrap_or_else(|_| u64::from(blocks).saturating_mul(bytes_per_block));
                        start_under_growth_lock(gov, || {
                            gov.load_pool(registration, projected_bytes, || {
                                create_nemochonk_paged_adapter_with_recency(
                                    &config,
                                    blocks,
                                    max_blocks,
                                    block_size,
                                    kv_format,
                                    Arc::clone(&recency),
                                )
                                .map_err(|e| e.reason)
                            })
                            .map_err(Error::from_reason)
                        })
                    };
                let (reg_guard, mut adapter) = match load_with_blocks(initial_blocks) {
                    Ok(loaded) => loaded,
                    Err(_) if initial_blocks > min_initial_blocks => {
                        load_with_blocks(min_initial_blocks)?
                    }
                    Err(err) => return Err(err),
                };
                adapter.set_admission(Arc::new(gov));

                if pool_plan.runway_blocks < max_blocks {
                    let actual_bpb = adapter.bytes_per_block().unwrap_or(bytes_per_block).max(1);
                    let extent_blocks =
                        crate::models::qwen3_5::dflash2_decode::runway_pool_extent_blocks(
                            actual_bpb,
                        )
                        .clamp(16.min(max_blocks.max(1)), 4096.min(max_blocks.max(1)));
                    let max_step = effective_vmm_growth_max_step_blocks(
                        extent_blocks,
                        max_blocks,
                        actual_bpb,
                        adapter.layer_kv_pool().is_zero_copy_resizable(),
                        cfg!(target_os = "windows"),
                    );
                    adapter.set_extent_growth_geometric(extent_blocks, max_step);
                    adapter.set_extent_runway_blocks(pool_plan.runway_blocks.min(initial_blocks));
                }
                // `set_memory_ceiling` takes the TOTAL process memory ceiling (weights + pools),
                // matching `qwen3_5/model/lifecycle.rs`.
                adapter.set_memory_ceiling(plan.ceiling_bytes());

                let pool_guard =
                    crate::cache_limit::coordinator().register_pool(adapter.pool_resident_bytes());
                crate::engine::persistence::attach_pool_growth_notifier(&mut adapter, &pool_guard);

                let saved_cfg = SavedPagedPoolConfig {
                    max_blocks,
                    runway_blocks: pool_plan.runway_blocks.min(max_blocks).max(1),
                    block_size,
                    bytes_per_block: adapter.bytes_per_block().unwrap_or(bytes_per_block).max(1),
                    memory_ceiling: plan.ceiling_bytes(),
                    recency: Arc::clone(&recency),
                };

                (
                    Some(adapter),
                    Some(pool_guard),
                    Some(reg_guard),
                    chosen_lanes.max(1),
                    eff_window,
                    physical_window,
                    max_blocks,
                    Some(wired_bytes),
                    ssd_kv_plan,
                    Some(saved_cfg),
                )
            }
        } else {
            let eff_window = max_context_tokens
                .map_or(trained_window, |req| req.min(trained_window))
                .max(block_size);
            (
                None, None, None, 1, eff_window, eff_window, 0, None, None, None,
            )
        };

        let wired_residency = wired_limit_bytes_val.map(|bytes| {
            let limit = usize::try_from(bytes).unwrap_or(usize::MAX);
            WiredResidency::new(move || limit)
        });

        // Lazily initialize `flat_cache` in paged mode so pure paged serving pays
        // zero flat GDP/DSA allocation overhead until a flat or multimodal turn runs.
        let flat_cache = if paged_adapter.is_some() {
            None
        } else {
            Some(NemoChonkFlatCache::new(&config)?)
        };
        let telemetry = Arc::new(DiskTelemetry::default());
        let mut states = NemoChonkStateStore::new(block_size);
        states.share_recency(recency);
        let mut paged_adapter = paged_adapter;

        let disk = if let Some(ref mut adapter) = paged_adapter {
            let opened = NemoChonkDisk::open_and_attach(
                opts,
                &weights,
                kv_format,
                adapter,
                &mut states,
                mtp_loaded,
                Arc::clone(&telemetry),
            )?;
            if let (Some(disk), Some(reg)) = (opened.as_ref(), memory_registration.as_ref()) {
                disk.wake_model_on_landing(reg.model_id());
            }
            adapter.set_state_marks(states.marks());
            opened
        } else {
            None
        };

        let base_ram_cap = if live.working_set_bytes >= (64u64 << 30) {
            DEFAULT_STATE_RAM_CAP_BYTES
        } else {
            SMALL_HOST_STATE_RAM_CAP_BYTES
        };
        let state_ram_cap = base_ram_cap.max(gdp_state_bytes.saturating_mul(4));

        // Ensure background CUDA NVRTC precompilation has finished before
        // returning the loaded model.
        precompile_guard.join();

        Ok(Self {
            weights,
            tokenizer,
            embedding,
            kv_format,
            generation_defaults,
            paged_adapter,
            ssd_kv_plan,
            ssd_kv: None,
            ssd_kv_owner: None,
            ssd_kv_decode_step: 0,
            pending_ssd_wave_sel_next: Vec::new(),
            pending_ssd_wave_pinned_block: None,
            paged_restore_pending: false,
            preserve_warm_paged_on_abort: false,
            physical_window_tokens,
            saved_pool_init,
            turn_explicit_max_new_tokens: None,
            block_table_cache: NemoChonkBlockTableCache::default(),
            prefill_block_table_cache: NemoChonkBlockTableCache::default(),
            warmup_active: false,
            _cache_limit_guard: cache_limit_guard,
            _pool_cache_limit_guard: pool_guard,
            wired_residency,
            wired_limit_bytes_val,
            max_lanes,
            effective_window_tokens,
            paged_block_capacity,
            paged_block_size: block_size,
            force_serial,
            flat_cache,
            flat_caches_desynced: false,
            cached_token_history: Vec::new(),
            turn_cancel: None,
            active_paged_seq: 0,
            seq_recurrent: BTreeMap::new(),
            seq_mtp: HashMap::new(),
            pending_verify: HashMap::new(),
            pending_verify_pool_snapshot: None,
            pending_solo_verify: None,
            pending_mtp_seed: None,
            pending_image_order: RefCell::new(None),
            seq_published_rows: HashMap::new(),
            seq_cache_salts: HashMap::new(),
            seq_reuse_cache: HashMap::new(),
            seq_prompt_lens: HashMap::new(),
            seq_static_breaks: HashMap::new(),
            seq_dynamic_breaks: HashMap::new(),
            seq_prefill_anchor: HashMap::new(),
            seq_boundary_candidate: HashMap::new(),
            pending_prefill_publishes: Vec::new(),
            prefill_runs: HashMap::new(),
            prefill_ms_per_block_tok: None,
            open_turns: HashSet::new(),
            disk_flush_deferred: false,
            first_deferred_disk_at: None,
            last_prefill_slice_synced: false,
            seq_used_state_block: HashMap::new(),
            active_scheduled_seqs: HashSet::new(),
            wanted_chains: WantedChains::default(),
            published_landing_pages: 0,
            state_counters: NemoChonkStateCounters::default(),
            states,
            state_ram_cap,
            disk,
            telemetry,
            memory_registration,
            #[cfg(any(test, feature = "test-hooks"))]
            multimodal_cancel_before_commit: None,
            #[cfg(any(test, feature = "test-hooks"))]
            recorded_prefill_chunk_ranges: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            force_live_metal_disk_deferral: false,
            #[cfg(any(test, feature = "test-hooks"))]
            force_partial_kv_cap: None,
            #[cfg(any(test, feature = "test-hooks"))]
            force_rolling_checkpoint_stride: None,
            #[cfg(any(test, feature = "test-hooks"))]
            fail_next_rolling_checkpoint_eval: None,
            #[cfg(any(test, feature = "test-hooks"))]
            force_deferred_disk_stale_interval: None,
            #[cfg(any(test, feature = "test-hooks"))]
            prefill_error_stream_drains: 0,
        })
    }

    /// Test-only hook: flip `flag` right before the sync multimodal commit guard
    /// (after the decode loop finishes) to exercise late-arriving cancellation.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn arm_multimodal_cancel_before_commit(&mut self, flag: Arc<AtomicBool>) {
        self.multimodal_cancel_before_commit = Some(flag);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn open_turns_len_for_test(&self) -> usize {
        self.open_turns.len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn has_open_turn_for_test(&self, seq_id: SeqId) -> bool {
        self.open_turns.contains(&seq_id)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_live_metal_disk_deferral_for_test(&mut self, enabled: bool) {
        self.force_live_metal_disk_deferral = enabled;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn tick_state_disk_live_metal_for_test(&mut self, tick: Tick) -> bool {
        let active_metal_turn = self.should_defer_disk_tick(true, false);
        self.tick_state_disk_with_defer(tick, active_metal_turn)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn finalize_paged_turn_live_metal_for_test(&mut self, reuse_cache: bool, cache_salt: u64) {
        self.finalize_paged_turn_with_env(reuse_cache, cache_salt, true, false);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn preempt_scheduled_cache_live_metal_for_test(
        &mut self,
        seq_id: SeqId,
        cache_salt: u64,
        mode: PreemptionMode,
    ) -> Result<()> {
        self.preempt_scheduled_cache_impl(seq_id, cache_salt, mode)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn disk_flush_deferred_for_test(&self) -> bool {
        self.disk_flush_deferred
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn first_deferred_disk_at_is_some_for_test(&self) -> bool {
        self.first_deferred_disk_at.is_some()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_deferred_disk_stale_interval_for_test(&mut self, interval: Option<Duration>) {
        self.force_deferred_disk_stale_interval = interval;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn disk_step_runs_for_test(&self) -> usize {
        self.disk.as_ref().map_or(0, |d| d.step_runs)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn disk_closed_bounded_runs_for_test(&self) -> usize {
        self.disk.as_ref().map_or(0, |d| d.closed_bounded_runs)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disk_owed_items_for_test(&self) -> usize {
        self.disk.as_ref().map_or(0, |d| d.owed_items_for_test())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disk_cursor_count_for_test(&self) -> usize {
        self.disk.as_ref().map_or(0, |d| d.cursor_count())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn take_recorded_prefill_chunks_for_test(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.recorded_prefill_chunk_ranges)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn prefill_error_stream_drains_for_test(&self) -> usize {
        self.prefill_error_stream_drains
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn prefill_ms_per_block_tok_for_test(&self) -> Option<f64> {
        self.prefill_ms_per_block_tok
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_force_partial_kv_cap_for_test(&mut self, cap: Option<u32>) {
        self.force_partial_kv_cap = cap;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn seq_recurrent_len_for_test(&self, seq_id: SeqId) -> Option<usize> {
        self.seq_recurrent.get(&seq_id).map(|s| s.seq_len)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_force_rolling_checkpoint_stride_for_test(&mut self, stride: Option<usize>) {
        self.force_rolling_checkpoint_stride = stride;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_next_rolling_checkpoint_eval_for_test(&mut self, reason: String) {
        self.fail_next_rolling_checkpoint_eval = Some(reason);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn seq_boundary_candidate_row_for_test(&self, seq_id: SeqId) -> Option<usize> {
        self.seq_boundary_candidate
            .get(&seq_id)
            .map(|(row, _)| *row)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn seq_published_row_for_test(&self, seq_id: SeqId) -> Option<usize> {
        self.seq_published_rows.get(&seq_id).copied()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn has_pending_pool_writes_for_test(&self) -> bool {
        self.paged_adapter
            .as_ref()
            .is_some_and(|a| !a.pending_pool_write_arrays_for_eval().is_empty())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn states_for_test(&self) -> &NemoChonkStateStore {
        &self.states
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn seq_used_state_block_len_for_test(&self) -> usize {
        self.seq_used_state_block.len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn force_grow_pool_for_test(&mut self, additional_blocks: u32) -> bool {
        let _scope = self.ensure_governor_scope();
        self.paged_adapter
            .as_mut()
            .is_some_and(|adapter| adapter.try_grow_pool(additional_blocks))
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn install_ssd_kv_plan_for_test(
        &mut self,
        plan: NemoChonkSsdKvPlan,
        physical_window_tokens: u32,
        effective_window_tokens: u32,
    ) {
        self.ssd_kv_plan = Some(plan);
        self.physical_window_tokens = physical_window_tokens;
        self.effective_window_tokens = effective_window_tokens;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_ssd_kv_for_test(&self) -> bool {
        self.ssd_kv.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_paged_adapter_for_test(&self) -> bool {
        self.paged_adapter.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn ssd_kv_stats_for_test(&self) -> Option<super::ssd_kv::NemoChonkSsdKvStats> {
        self.ssd_kv.as_ref().map(|p| p.stats().clone())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_pool_is_zero_copy_vmm_for_test(&self) -> bool {
        self.paged_adapter
            .as_ref()
            .is_some_and(|a| a.layer_kv_pool().is_zero_copy_resizable())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn end_ssd_kv_decode_for_test(&mut self) -> Result<()> {
        self.end_ssd_kv_decode()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn poison_ssd_kv_for_test(&mut self) {
        if let Some(pool) = self.ssd_kv.as_mut() {
            pool.mark_poisoned_for_test();
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_pending_ssd_wave_for_test(&self) -> bool {
        !self.pending_ssd_wave_sel_next.is_empty()
            || self.pending_ssd_wave_pinned_block.is_some()
            || self
                .ssd_kv
                .as_ref()
                .is_some_and(|pool| pool.has_pending_wave_for_test())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_pool_allocated_bytes_for_test(&self) -> Option<u64> {
        self.paged_adapter
            .as_ref()
            .and_then(|a| a.pool_allocated_bytes().ok())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_pool_num_blocks_for_test(&self) -> Option<u32> {
        self.paged_adapter
            .as_ref()
            .map(|a| a.layer_kv_pool().num_blocks())
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn kv_format_for_test(&self) -> KvFormat {
        self.kv_format
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn config_for_test(&self) -> &NemoChonkConfig {
        &self.weights.config
    }

    #[inline]
    fn effective_host_has_metal(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.force_live_metal_disk_deferral {
            return true;
        }
        crate::accelerator::host_has_metal() || crate::accelerator::host_has_cuda()
    }

    #[inline]
    fn effective_is_test_build(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            !self.force_live_metal_disk_deferral
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            false
        }
    }

    #[inline]
    fn has_other_open_turn(&self, seq_id: SeqId) -> bool {
        self.open_turns.iter().any(|&id| id != seq_id)
    }

    #[inline]
    fn should_defer_disk_tick(&self, host_has_metal: bool, is_test_build: bool) -> bool {
        !is_test_build && host_has_metal && !self.open_turns.is_empty()
    }

    #[inline]
    fn should_defer_disk_for_seq(
        &self,
        seq_id: SeqId,
        host_has_metal: bool,
        is_test_build: bool,
    ) -> bool {
        !is_test_build && host_has_metal && self.has_other_open_turn(seq_id)
    }

    #[inline]
    fn effective_deferred_disk_stale_interval(&self) -> Duration {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(interval) = self.force_deferred_disk_stale_interval {
            return interval;
        }
        DEFERRED_DISK_STALE_INTERVAL
    }

    #[inline]
    fn mark_disk_flush_deferred(&mut self) {
        self.disk_flush_deferred = true;
        self.first_deferred_disk_at.get_or_insert_with(Instant::now);
    }

    #[inline]
    fn clear_disk_flush_deferred(&mut self) {
        self.disk_flush_deferred = false;
        self.first_deferred_disk_at = None;
    }

    #[inline]
    fn take_disk_flush_deferred(&mut self) -> bool {
        let was_deferred = std::mem::take(&mut self.disk_flush_deferred);
        if was_deferred {
            self.first_deferred_disk_at = None;
        }
        was_deferred
    }

    #[inline]
    fn deferred_disk_flush_is_stale(&self) -> bool {
        self.disk_flush_deferred
            && self.prefill_runs.is_empty()
            && self
                .first_deferred_disk_at
                .is_some_and(|at| at.elapsed() >= self.effective_deferred_disk_stale_interval())
    }

    /// Flush deferred SSD disk work immediately once no open peer turns remain.
    ///
    /// When a peer completes while another lane is still open,
    /// `flush_turn_boundary_state_with_mode(..., DiskFlushMode::Defer)` runs
    /// lightweight `poll_landings`, which does not install a parker wake plan
    /// on a fresh persistent tier. If the final open peer then exits via an
    /// abort/release path (skipping `finalize_paged_turn`),
    /// `HybridSchedulerState::drive_pass` immediately parks on
    /// `receiver.blocking_recv()` without invoking `Tick::Full`. Flushing here
    /// stages deferred closed cursors and arms the parker wake plan before the
    /// scheduler parks.
    fn flush_deferred_disk_if_idle(&mut self) {
        if self.open_turns.is_empty() && self.take_disk_flush_deferred() {
            self.drain_pending_prefill_publishes_mode(None, true);
            let durable_before = self.telemetry.durable.load(Ordering::Relaxed);
            let gen_before = self.states.generation();
            if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.paged_adapter.as_mut()) {
                disk.step_now(&mut self.states, adapter);
            }
            let progressed = self.telemetry.durable.load(Ordering::Relaxed) != durable_before;
            if progressed || self.states.generation() != gen_before {
                self.sync_state_marks_impl();
            }
            self.publish_disk_progress_to_governor(progressed);
        }
        self.maybe_trim_cuda_on_idle();
    }

    /// Release completely free tail CUDA VMM extents above `runway_blocks`
    /// once no turns, active scheduled sequences, prefill runs, or pending
    /// verify waves are in flight.
    ///
    /// Never evicts warm cached prefix blocks (`evict_cached = false`), so
    /// warm-prefix hits stay intact. `PagedKVCacheAdapter::try_release_pool_extents`
    /// automatically updates `PoolCacheLimitGuard` / `CacheLimitCoordinator` on
    /// any physical shrink.
    pub(crate) fn release_idle_vmm_pool_extents(&mut self) -> u64 {
        if !self.open_turns.is_empty()
            || !self.active_scheduled_seqs.is_empty()
            || !self.pending_verify.is_empty()
            || self.pending_solo_verify.is_some()
            || !self.prefill_runs.is_empty()
            || !self.pending_prefill_publishes.is_empty()
        {
            return 0;
        }
        let Some(adapter) = self.paged_adapter.as_mut() else {
            return 0;
        };
        if !adapter.layer_kv_pool().is_zero_copy_resizable() {
            return 0;
        }
        let want = adapter.pool_allocated_bytes().unwrap_or(0);
        if want == 0 {
            return 0;
        }
        let freed = adapter.try_release_pool_extents(want, false);
        if freed > 0 {
            tracing::debug!(
                target: "mlx_core::nemochonk::memory",
                released_pool_bytes = freed,
                "unmapped free tail CUDA VMM KV extents"
            );
            self.publish_disk_progress_to_governor(true);
        }
        freed
    }

    /// Pressure-gated idle CUDA reclaim: only runs when no turns, active
    /// scheduled sequences, prefill runs, or pending verify waves remain AND
    /// [`crate::array::cuda_memory_pressure_is_tight_now`] is `true`.
    ///
    /// When VRAM is plentiful, this is a zero-cost no-op (warm VMM pools and
    /// `BufferCache` remain resident with zero remap/WDDM overhead).
    pub(crate) fn maybe_trim_cuda_on_idle(&mut self) {
        if self.warmup_active
            || !self.open_turns.is_empty()
            || !self.active_scheduled_seqs.is_empty()
            || !self.pending_verify.is_empty()
            || self.pending_solo_verify.is_some()
            || !self.prefill_runs.is_empty()
        {
            return;
        }
        if !crate::array::cuda_memory_pressure_is_tight_now() {
            return;
        }
        self.release_idle_vmm_pool_extents();
        let _ = crate::array::trim_cuda_cache_on_idle();
    }

    pub(crate) fn tick_state_disk_with_defer(
        &mut self,
        tick: Tick,
        active_metal_turn: bool,
    ) -> bool {
        if !matches!(tick, Tick::Poll) {
            self.drain_pending_prefill_publishes_mode(None, active_metal_turn);
        }
        let stale_full_tick = matches!(tick, Tick::Full { .. })
            && active_metal_turn
            && self.deferred_disk_flush_is_stale();
        let lightweight = matches!(tick, Tick::Poll) || active_metal_turn;
        let gen_before = self.states.generation();
        if (!lightweight && self.take_disk_flush_deferred()) || stale_full_tick {
            if stale_full_tick {
                self.clear_disk_flush_deferred();
            }
            let (landed, still_deferred) = {
                let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.paged_adapter.as_mut())
                else {
                    return false;
                };
                let durable_before = self.telemetry.durable.load(Ordering::Relaxed);
                let step_landed = if stale_full_tick {
                    disk.step_closed_bounded(
                        &mut self.states,
                        adapter,
                        STALE_CLOSED_STEP_MAX_BLOCKS,
                    )
                } else {
                    disk.step_now(&mut self.states, adapter);
                    false
                };
                let landed =
                    step_landed || self.telemetry.durable.load(Ordering::Relaxed) != durable_before;
                let still_deferred = stale_full_tick && disk.is_open() && !disk.quiescent();
                (landed, still_deferred)
            };
            if still_deferred {
                self.mark_disk_flush_deferred();
            }
            if landed || self.states.generation() != gen_before {
                self.sync_state_marks_impl();
            }
            self.publish_disk_progress_to_governor(landed);
            return landed;
        }
        let durable_before = self.telemetry.durable.load(Ordering::Relaxed);
        let (landed, should_defer, cleared_quiescent) = {
            let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.paged_adapter.as_mut())
            else {
                return false;
            };
            let landed = disk.tick(&mut self.states, adapter, lightweight);
            let is_active_full = matches!(tick, Tick::Full { .. }) && active_metal_turn;
            let quiescent = disk.quiescent();
            let should_defer = is_active_full && disk.is_open() && !quiescent;
            let cleared_quiescent = is_active_full && disk.is_open() && quiescent;
            (landed, should_defer, cleared_quiescent)
        };
        if should_defer {
            self.mark_disk_flush_deferred();
        } else if cleared_quiescent {
            self.clear_disk_flush_deferred();
        }
        let progressed = landed || self.telemetry.durable.load(Ordering::Relaxed) != durable_before;
        if progressed || self.states.generation() != gen_before {
            self.sync_state_marks_impl();
        }
        self.publish_disk_progress_to_governor(progressed);
        progressed
    }

    #[inline]
    pub(crate) fn has_pending_verify(&self) -> bool {
        !self.pending_verify.is_empty() || self.pending_solo_verify.is_some()
    }

    #[inline]
    pub(crate) fn pending_prefill_publish_count(&self) -> usize {
        self.pending_prefill_publishes.len()
    }

    pub fn eos_id(&self) -> u32 {
        self.tokenizer
            .tekken()
            .map_or(TEKKEN_EOS_ID, |t| t.eos_token_id())
    }

    pub fn context_limits(&self) -> NemoChonkContextLimits {
        let kv_str = match self.kv_format {
            KvFormat::Bf16 => "bf16",
            KvFormat::Int8 => "int8",
            KvFormat::Fp8 => "fp8",
            _ => "bf16",
        };
        NemoChonkContextLimits {
            effective_window_tokens: self.effective_window_tokens,
            paged_block_capacity: self.paged_block_capacity,
            paged_block_size: self.paged_block_size,
            trained_window_tokens: self
                .weights
                .config
                .max_position_embeddings
                .min(u32::MAX as usize) as u32,
            rest_of_window_output_budget: false,
            omitted_budget_is_rest_of_window: false,
            kv_format: kv_str.to_string(),
            has_mtp: self.weights.mtp.is_some(),
            has_vision: self.weights.vision.is_some(),
            governor_model_id: self
                .memory_registration
                .as_ref()
                .map(|g| g.model_id() as f64),
        }
    }

    pub fn meta_snapshot(&self) -> LoadedNemoChonkMeta {
        LoadedNemoChonkMeta {
            config: self.weights.config.clone(),
            tokenizer: Arc::clone(&self.tokenizer),
            limits: self.context_limits(),
            governor_model_id: self.memory_registration.as_ref().map(ModelGuard::model_id),
            max_lanes: self.max_lanes,
            paged_active: self.has_kv_pool(),
            mtp_active: self.weights.mtp.is_some(),
            vision_active: self.weights.vision.is_some(),
            closer: self.disk.as_ref().map(NemoChonkDisk::closer),
            state_tier: self
                .disk
                .as_ref()
                .map(NemoChonkDisk::tier_handle)
                .unwrap_or_default(),
            telemetry: Arc::clone(&self.telemetry),
        }
    }

    // -----------------------------------------------------------------------
    // SSD-KV lifecycle, prefill, and decode helpers
    // -----------------------------------------------------------------------

    #[inline]
    pub(crate) fn has_kv_pool(&self) -> bool {
        self.paged_adapter.is_some() || self.ssd_kv.is_some() || self.paged_restore_pending
    }

    /// Whether a turn with `prompt_len` tokens and optional explicit `max_new_tokens`
    /// should run on the exclusive [`NemoChonkSsdKvPool`].
    #[inline]
    pub(crate) fn turn_needs_ssd_kv(
        &self,
        prompt_len: usize,
        explicit_max_new: Option<usize>,
    ) -> bool {
        if self.ssd_kv_plan.is_none() {
            return false;
        }
        let force = ssd_kv_env_force_enabled();
        let required = prompt_len.saturating_add(explicit_max_new.unwrap_or(1).max(1));
        force || required > self.physical_window_tokens as usize
    }

    #[inline]
    fn check_turn_cancelled(&self) -> Result<()> {
        if self
            .turn_cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
        {
            return Err(Error::from_reason(PREFILL_CANCELLED));
        }
        Ok(())
    }

    #[inline]
    fn is_cancelled_error(err: &Error) -> bool {
        err.reason == PREFILL_CANCELLED || err.reason.eq_ignore_ascii_case("cancelled")
    }

    /// Activate (or reuse/reset) the exclusive [`NemoChonkSsdKvPool`] for `(seq, cache_salt)`.
    ///
    /// Returns `Ok(true)` if `seq`'s warm prefix was preserved (either reused on an
    /// already-active healthy `SsdKvPool` or live-migrated from `LayerKVPool`), or
    /// `Ok(false)` if `SsdKvPool` is freshly zeroed and ready for cold prefill.
    pub(crate) fn activate_ssd_kv(
        &mut self,
        seq: SeqId,
        cache_salt: u64,
        migrate_from_paged: bool,
    ) -> Result<bool> {
        self.check_turn_cancelled()?;
        let plan = self
            .ssd_kv_plan
            .clone()
            .ok_or_else(|| Error::from_reason("NemoChonk SSD KV plan unavailable"))?;
        let expected_ssd_bytes = mlx_paged_attn::nemochonk_ssd_kv::estimate_allocated_bytes(
            &plan.has_indexer,
            plan.hot_slots_per_layer,
            plan.virtual_window_tokens,
            plan.kv_format,
            plan.index_format,
        )
        .map_err(Error::from_reason)?;

        self.pending_ssd_wave_sel_next.clear();
        self.pending_ssd_wave_pinned_block = None;
        self.ssd_kv_decode_step = 0;

        // Case 1: `SsdKvPool` is already active.
        if self.ssd_kv.is_some() {
            if migrate_from_paged
                && self.ssd_kv_owner == Some((seq, cache_salt))
                && self
                    .ssd_kv
                    .as_ref()
                    .is_some_and(|p| p.check_health().is_ok() && !p.request_tokens().is_empty())
            {
                let ssd_len = self.ssd_kv.as_ref().map_or(0, |p| p.request_tokens().len());
                if self
                    .seq_recurrent
                    .get(&seq)
                    .is_some_and(|r| r.seq_len == ssd_len)
                {
                    return Ok(true);
                }
            }

            synchronize_gpu_streams_if_available();

            let cancel_flag = self.turn_cancel.clone();
            let reset_res = self.ssd_kv.as_mut().map_or(Ok(()), |pool| {
                pool.reset_cancellable(|| {
                    if cancel_flag
                        .as_ref()
                        .is_some_and(|f| f.load(Ordering::Relaxed))
                    {
                        return Err(Error::from_reason(PREFILL_CANCELLED));
                    }
                    Ok(())
                })
            });
            match reset_res {
                Ok(()) => {
                    self.ssd_kv_owner = Some((seq, cache_salt));
                    self.seq_recurrent.retain(|&id, _| id == seq);
                    self.seq_mtp.clear();
                    self.pending_verify.clear();
                    self.pending_solo_verify = None;
                    self.prefill_runs.clear();
                    return Ok(false);
                }
                Err(err)
                    if Self::is_cancelled_error(&err) || self.check_turn_cancelled().is_err() =>
                {
                    return Err(Error::from_reason(PREFILL_CANCELLED));
                }
                Err(err) => {
                    tracing::warn!(
                        target: "mlx_core::nemochonk::ssd_kv",
                        seq,
                        error = %err,
                        "NemoChonkSsdKvPool::reset_cancellable failed (poisoned planes or writer); recreating fresh pool"
                    );
                    let old_pool = self.ssd_kv.take();
                    drop(old_pool);
                    self.ssd_kv_owner = None;
                    self.paged_restore_pending = true;
                    // Preflight swap file + I/O worker threads OUTSIDE `pool_growth_lock()`
                    // and declare `preflight` BEFORE `_growth_guard` so any error releases
                    // the lock before joining preflight worker threads.
                    let mut preflight = Some(NemoChonkSsdKvPreflight::prepare(plan)?);
                    let _gov_scope = self.ensure_governor_scope();
                    let pool_res = {
                        let _growth_guard = crate::cache_limit::pool_growth_lock()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                            crate::cache_limit::coordinator()
                                .set_pool_live_reader(pool_guard.id(), None);
                            crate::cache_limit::coordinator().update_pool(pool_guard.id(), 0);
                        }
                        crate::array::memory::clear_cache();
                        let reservation = match self.memory_registration.as_ref() {
                            Some(reg) => match reg.governor().try_reserve(expected_ssd_bytes) {
                                Ok(res) => Ok(Some(res)),
                                Err(failure) => Err(Error::from_reason(format!(
                                    "memory plan: NemoChonk SSD-KV pool ({} MiB) refused by memory governor: {}",
                                    expected_ssd_bytes / (1 << 20),
                                    Failure::name(Some(failure)),
                                ))),
                            },
                            None => Ok(None),
                        };
                        match reservation {
                            Ok(reservation) => match preflight.take() {
                                Some(pf) => match NemoChonkSsdKvPool::try_from_preflight(pf) {
                                    Ok(pool) => {
                                        if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                                            crate::cache_limit::coordinator().update_pool(
                                                pool_guard.id(),
                                                pool.allocated_bytes(),
                                            );
                                        }
                                        drop(reservation);
                                        Ok(pool)
                                    }
                                    Err(err_box) => {
                                        if let Some(ref reg) = self.memory_registration {
                                            reg.governor().driver_rejected(expected_ssd_bytes);
                                        }
                                        drop(reservation);
                                        let (alloc_err, recovered_pf) = *err_box;
                                        preflight = Some(recovered_pf);
                                        Err(alloc_err)
                                    }
                                },
                                None => {
                                    drop(reservation);
                                    Err(Error::from_reason(
                                        "NemoChonk activate_ssd_kv: missing preflight",
                                    ))
                                }
                            },
                            Err(err) => Err(err),
                        }
                    };
                    drop(preflight);
                    let pool = pool_res?;
                    self.ssd_kv = Some(pool);
                    self.ssd_kv_owner = Some((seq, cache_salt));
                    self.paged_restore_pending = false;
                    self.seq_recurrent.clear();
                    self.seq_mtp.clear();
                    self.pending_verify.clear();
                    self.pending_solo_verify = None;
                    self.prefill_runs.clear();
                    return Ok(false);
                }
            }
        }

        // Case 2: transition from in-VRAM `LayerKVPool` -> `NemoChonkSsdKvPool`.
        // Preflight swap file creation (disk space + directory permissions/ACL) and
        // I/O worker threads BEFORE draining, clearing parked prefix states, or
        // dropping `paged_adapter`, so a preflight failure leaves `paged_adapter`,
        // `states`, and BOTH the requesting owner and parked peers 100% intact.
        let mut preflight = match NemoChonkSsdKvPreflight::prepare(plan.clone()) {
            Ok(pf) => Some(pf),
            Err(err) => {
                self.preserve_warm_paged_on_abort = true;
                return Err(err);
            }
        };
        if let Err(err) = self.check_turn_cancelled() {
            self.preserve_warm_paged_on_abort = true;
            return Err(err);
        }

        let mut migrate_from_paged = migrate_from_paged;
        if let Some(adapter) = self.paged_adapter.as_mut() {
            if let Err(err) = drain_paged_writes_before_release(adapter) {
                tracing::warn!(
                    target: "mlx_core::nemochonk::ssd_kv",
                    seq,
                    error = %err,
                    "NemoChonk activate_ssd_kv: pending paged KV write drain failed; invalidating source request and forcing cold prefill"
                );
                let _ = adapter.release_request_for(seq);
                migrate_from_paged = false;
            }
        } else {
            synchronize_gpu_streams_if_available();
        }
        self.check_turn_cancelled()?;

        // Close live disk cursors and clear parked prefix states/aux tables.
        if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.paged_adapter.as_ref()) {
            for live_seq in adapter.live_seq_ids() {
                disk.close(live_seq);
            }
        }
        self.clear_all_seq_used_states();
        self.states.clear();
        self.sync_state_marks_impl();
        self.prefill_runs.clear();
        self.seq_mtp.clear();
        self.pending_verify.clear();
        self.pending_verify_pool_snapshot = None;
        self.pending_solo_verify = None;
        self.pending_mtp_seed = None;
        self.seq_published_rows.clear();
        self.seq_boundary_candidate.clear();
        self.pending_prefill_publishes.clear();
        self.block_table_cache = NemoChonkBlockTableCache::default();
        self.prefill_block_table_cache = NemoChonkBlockTableCache::default();
        self.clear_disk_flush_deferred();

        // Check if `seq` has a live, aligned prefix eligible for live migration.
        let migrate_info: Option<(Vec<u32>, Vec<u32>, usize)> = if migrate_from_paged {
            self.paged_adapter.as_ref().and_then(|adapter| {
                if adapter.request_cache_salt_for(seq) != Some(cache_salt) {
                    return None;
                }
                let seq_len = adapter.current_token_count_for(seq)? as usize;
                if seq_len == 0 {
                    return None;
                }
                if !self
                    .seq_recurrent
                    .get(&seq)
                    .is_some_and(|r| r.seq_len == seq_len)
                {
                    return None;
                }
                let page_ids = adapter.block_table_for(seq)?.block_ids();
                let req_tokens = adapter.request_tokens_for(seq)?.to_vec();
                if req_tokens.len() != seq_len {
                    return None;
                }
                Some((page_ids, req_tokens, seq_len))
            })
        } else {
            None
        };

        // Keep only `seq`'s recurrent state if migrating warm; drop parked peers.
        if migrate_info.is_some() {
            self.seq_recurrent.retain(|&id, _| id == seq);
        } else {
            self.seq_recurrent.clear();
        }

        // If migrating warm from `LayerKVPool`, first free unrelated sequences &
        // tail extents on `paged_adapter`, then ask `MemoryGovernor` under
        // `pool_growth_lock()` to admit the concurrent two-pool footprint before
        // allocating `SsdKvPool`. If governor or driver rejects the concurrent
        // footprint, recover `preflight` and fall back cleanly to dropping
        // `paged_adapter` FIRST (zero double-VRAM peak!) and cold-prefilling.
        if let Some((page_ids, req_tokens, seq_len)) = migrate_info {
            if let Some(adapter) = self.paged_adapter.as_mut() {
                for other in adapter.live_seq_ids() {
                    if other != seq {
                        let _ = adapter.release_request_for(other);
                    }
                }
                if adapter.layer_kv_pool().is_zero_copy_resizable() {
                    let want = adapter.pool_allocated_bytes().unwrap_or(0);
                    if want > 0 {
                        let _ = adapter.try_release_pool_extents(want, true);
                    }
                }
            }
            self.check_turn_cancelled()?;

            let warm_pool: Option<NemoChonkSsdKvPool> = {
                let _gov_scope = self.ensure_governor_scope();
                let _growth_guard = crate::cache_limit::pool_growth_lock()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                crate::array::memory::clear_cache();
                let paged_bytes = self
                    .paged_adapter
                    .as_ref()
                    .map_or(0, PagedKVCacheAdapter::pool_resident_bytes);
                if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                    crate::cache_limit::coordinator().update_pool(pool_guard.id(), paged_bytes);
                }

                let admitted_res = match self.memory_registration.as_ref() {
                    Some(reg) => match reg.governor().try_reserve(expected_ssd_bytes) {
                        Ok(res) => Some(Some(res)),
                        Err(failure) => {
                            tracing::info!(
                                target: "mlx_core::nemochonk::ssd_kv",
                                seq,
                                expected_mib = expected_ssd_bytes / (1 << 20),
                                failure = Failure::name(Some(failure)),
                                "NemoChonk activate_ssd_kv: memory governor denied concurrent two-pool warm migration; falling back to cold drop-then-allocate"
                            );
                            None
                        }
                    },
                    None => Some(None),
                };

                if let Some(reservation) = admitted_res {
                    match preflight.take() {
                        Some(pf) => match NemoChonkSsdKvPool::try_from_preflight(pf) {
                            Ok(pool) => {
                                // Publish the combined two-pool footprint immediately
                                // before dropping `reservation` and `_growth_guard`.
                                // Clear the `LayerKVPool`-only live reader first so
                                // `update_pool` keeps the combined total authoritative.
                                if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                                    crate::cache_limit::coordinator()
                                        .set_pool_live_reader(pool_guard.id(), None);
                                    crate::cache_limit::coordinator().update_pool(
                                        pool_guard.id(),
                                        paged_bytes.saturating_add(pool.allocated_bytes()),
                                    );
                                }
                                drop(reservation);
                                Some(pool)
                            }
                            Err(err_box) => {
                                if let Some(ref reg) = self.memory_registration {
                                    reg.governor().driver_rejected(expected_ssd_bytes);
                                }
                                drop(reservation);
                                let (_err, recovered_pf) = *err_box;
                                preflight = Some(recovered_pf);
                                None
                            }
                        },
                        None => {
                            drop(reservation);
                            None
                        }
                    }
                } else {
                    None
                }
            };

            if let Some(mut pool) = warm_pool {
                let cancel_flag = self.turn_cancel.clone();
                let mig_res = match self.paged_adapter.as_ref() {
                    Some(adapter) => pool
                        .migrate_from_paged_pool(
                            adapter.layer_kv_pool(),
                            &page_ids,
                            seq_len,
                            || {
                                if cancel_flag
                                    .as_ref()
                                    .is_some_and(|f| f.load(Ordering::Relaxed))
                                {
                                    return Err(Error::from_reason(PREFILL_CANCELLED));
                                }
                                Ok(())
                            },
                        )
                        .and_then(|()| pool.record_tokens(&req_tokens[..seq_len])),
                    None => Err(Error::from_reason(
                        "NemoChonk activate_ssd_kv: paged_adapter missing during warm migration",
                    )),
                };
                match mig_res {
                    Ok(()) => {
                        let _growth_guard = crate::cache_limit::pool_growth_lock()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if let Some(mut adapter) = self.paged_adapter.take() {
                            let _ = adapter.release_request_and_purge_prefix_cache();
                            drop(adapter);
                        }
                        self.paged_restore_pending = false;
                        if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                            crate::cache_limit::coordinator()
                                .set_pool_live_reader(pool_guard.id(), None);
                            crate::cache_limit::coordinator()
                                .update_pool(pool_guard.id(), pool.allocated_bytes());
                        }
                        crate::array::memory::clear_cache();
                        self.ssd_kv = Some(pool);
                        self.ssd_kv_owner = Some((seq, cache_salt));
                        return Ok(true);
                    }
                    Err(err) => {
                        // Drop the partially-built `pool` OUTSIDE `pool_growth_lock()`
                        // (joins I/O threads), then restore coordinator accounting
                        // back to `paged_adapter` alone.
                        drop(pool);
                        {
                            let _growth_guard = crate::cache_limit::pool_growth_lock()
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            if let (Some(pool_guard), Some(adapter)) = (
                                self._pool_cache_limit_guard.as_ref(),
                                self.paged_adapter.as_ref(),
                            ) {
                                crate::engine::persistence::attach_pool_live_reader(
                                    adapter, pool_guard,
                                );
                                crate::cache_limit::coordinator()
                                    .update_pool(pool_guard.id(), adapter.pool_resident_bytes());
                            } else if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                                crate::cache_limit::coordinator()
                                    .set_pool_live_reader(pool_guard.id(), None);
                                crate::cache_limit::coordinator().update_pool(pool_guard.id(), 0);
                            }
                        }
                        if Self::is_cancelled_error(&err) || self.check_turn_cancelled().is_err() {
                            self.seq_recurrent.clear();
                            return Err(Error::from_reason(PREFILL_CANCELLED));
                        }
                        tracing::warn!(
                            target: "mlx_core::nemochonk::ssd_kv",
                            seq,
                            error = %err,
                            "NemoChonk activate_ssd_kv: warm migration failed; falling back to cold drop-then-allocate"
                        );
                    }
                }
            }
            self.seq_recurrent.clear();
        }

        self.check_turn_cancelled()?;

        // Ensure a live preflight exists OUTSIDE `pool_growth_lock()` (only
        // needed if warm migration allocated planes but failed data migration).
        let mut preflight = Some(match preflight {
            Some(pf) => pf,
            None => NemoChonkSsdKvPreflight::prepare(plan)?,
        });

        // Clean drop-then-allocate path (ZERO double-VRAM peak): drop `LayerKVPool`
        // and reclaim its VRAM, then ask `MemoryGovernor` to admit the single
        // `NemoChonkSsdKvPool` allocation BEFORE creating CUDA planes.
        let _gov_scope = self.ensure_governor_scope();
        let pool_res = {
            let _growth_guard = crate::cache_limit::pool_growth_lock()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(mut adapter) = self.paged_adapter.take() {
                let _ = adapter.release_request_and_purge_prefix_cache();
                drop(adapter);
            }
            self.paged_restore_pending = true;
            if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                crate::cache_limit::coordinator().set_pool_live_reader(pool_guard.id(), None);
                crate::cache_limit::coordinator().update_pool(pool_guard.id(), 0);
            }
            crate::array::memory::clear_cache();

            let reservation = match self.memory_registration.as_ref() {
                Some(reg) => match reg.governor().try_reserve(expected_ssd_bytes) {
                    Ok(res) => Ok(Some(res)),
                    Err(failure) => Err(Error::from_reason(format!(
                        "memory plan: NemoChonk SSD-KV pool ({} MiB) refused by memory governor: {}",
                        expected_ssd_bytes / (1 << 20),
                        Failure::name(Some(failure)),
                    ))),
                },
                None => Ok(None),
            };
            match reservation {
                Ok(reservation) => match preflight.take() {
                    Some(pf) => match NemoChonkSsdKvPool::try_from_preflight(pf) {
                        Ok(pool) => {
                            if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                                crate::cache_limit::coordinator()
                                    .update_pool(pool_guard.id(), pool.allocated_bytes());
                            }
                            drop(reservation);
                            Ok(pool)
                        }
                        Err(err_box) => {
                            if let Some(ref reg) = self.memory_registration {
                                reg.governor().driver_rejected(expected_ssd_bytes);
                            }
                            drop(reservation);
                            let (alloc_err, recovered_pf) = *err_box;
                            preflight = Some(recovered_pf);
                            Err(alloc_err)
                        }
                    },
                    None => {
                        drop(reservation);
                        Err(Error::from_reason(
                            "NemoChonk activate_ssd_kv: missing preflight",
                        ))
                    }
                },
                Err(err) => Err(err),
            }
        };
        drop(preflight);
        let pool = pool_res?;
        self.ssd_kv = Some(pool);
        self.ssd_kv_owner = Some((seq, cache_salt));
        self.paged_restore_pending = false;
        Ok(false)
    }

    /// Tear down [`NemoChonkSsdKvPool`] and recreate the multi-lane in-VRAM
    /// [`PagedKVCacheAdapter`] at `runway_blocks` with zero double-allocation peak.
    pub(crate) fn deactivate_ssd_kv_and_restore_paged(&mut self) -> Result<()> {
        if self.ssd_kv.is_none() && !self.paged_restore_pending {
            return Ok(());
        }
        self.pending_ssd_wave_sel_next.clear();
        self.pending_ssd_wave_pinned_block = None;
        self.ssd_kv_decode_step = 0;

        synchronize_gpu_streams_if_available();

        // Drop `SsdKvPool` (joining `ReadPool` + `WriteBehind` + closing `SwapFile`)
        // OUTSIDE `pool_growth_lock()` so slow SSD joins never block sibling models.
        let old_ssd = self.ssd_kv.take();
        if let Some(ref pool) = old_ssd {
            let s = pool.stats();
            tracing::info!(
                target: "mlx_core::nemochonk::ssd_kv",
                "NemoChonk ssd_kv deactivated: writes={} reads={} evictions={} hot_hits={} inflight_hits={} waves={} sub_tiles={} syncs={}",
                s.ssd_writes,
                s.ssd_reads,
                s.evictions,
                s.hot_hits,
                s.inflight_hits,
                s.read_waves,
                s.prefill_sub_tiles,
                s.gpu_syncs,
            );
        }
        drop(old_ssd);

        self.ssd_kv_owner = None;
        self.paged_restore_pending = true;
        self.seq_recurrent.clear();
        self.seq_mtp.clear();
        self.pending_verify.clear();
        self.pending_verify_pool_snapshot = None;
        self.pending_solo_verify = None;
        self.pending_mtp_seed = None;
        self.prefill_runs.clear();
        self.seq_published_rows.clear();
        self.seq_boundary_candidate.clear();
        self.pending_prefill_publishes.clear();
        self.block_table_cache = NemoChonkBlockTableCache::default();
        self.prefill_block_table_cache = NemoChonkBlockTableCache::default();

        {
            let _growth_guard = crate::cache_limit::pool_growth_lock()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                crate::cache_limit::coordinator().update_pool(pool_guard.id(), 0);
            }
            crate::array::memory::clear_cache();

            if self.paged_adapter.is_none()
                && let Some(saved) = self.saved_pool_init.clone()
            {
                let restore_blocks = saved.runway_blocks.min(saved.max_blocks).max(1);
                let mut adapter = create_nemochonk_paged_adapter_with_recency(
                    &self.weights.config,
                    restore_blocks,
                    saved.max_blocks,
                    saved.block_size,
                    self.kv_format,
                    Arc::clone(&saved.recency),
                )?;
                if let Some(ref reg) = self.memory_registration {
                    adapter.set_admission(Arc::new(reg.governor()));
                }
                if saved.runway_blocks < saved.max_blocks {
                    let actual_bpb = adapter
                        .bytes_per_block()
                        .unwrap_or(saved.bytes_per_block)
                        .max(1);
                    let extent_blocks =
                        crate::models::qwen3_5::dflash2_decode::runway_pool_extent_blocks(
                            actual_bpb,
                        )
                        .clamp(
                            16.min(saved.max_blocks.max(1)),
                            4096.min(saved.max_blocks.max(1)),
                        );
                    let max_step = effective_vmm_growth_max_step_blocks(
                        extent_blocks,
                        saved.max_blocks,
                        actual_bpb,
                        adapter.layer_kv_pool().is_zero_copy_resizable(),
                        cfg!(target_os = "windows"),
                    );
                    adapter.set_extent_growth_geometric(extent_blocks, max_step);
                    adapter.set_extent_runway_blocks(saved.runway_blocks.min(restore_blocks));
                }
                adapter.set_memory_ceiling(saved.memory_ceiling);
                if let Some(ref pool_guard) = self._pool_cache_limit_guard {
                    crate::cache_limit::coordinator()
                        .update_pool(pool_guard.id(), adapter.pool_resident_bytes());
                    crate::engine::persistence::attach_pool_growth_notifier(
                        &mut adapter,
                        pool_guard,
                    );
                }
                if let Some(disk) = self.disk.as_mut() {
                    disk.attach_state_only(&mut adapter);
                }
                adapter.set_state_marks(self.states.marks());
                self.paged_adapter = Some(adapter);
            }
            self.paged_restore_pending = false;
        }

        self.publish_disk_progress_to_governor(false);
        Ok(())
    }

    /// Chunked SSD-KV prefill over `full_tokens[start..end)` returning last-token
    /// logits `[1, vocab_size]` Float32.
    fn ssd_kv_prefill_range(
        &mut self,
        seq_id: SeqId,
        full_tokens: &[u32],
        start: usize,
        end: usize,
        stream: Stream,
    ) -> Result<MxArray> {
        self.last_prefill_slice_synced = false;
        if start >= end || end > full_tokens.len() {
            return Err(Error::from_reason(format!(
                "nemochonk ssd_kv_prefill_range: invalid range [{start}..{end}) for len {}",
                full_tokens.len()
            )));
        }
        let _cuda_graphs_guard =
            (end - start >= 256).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);

        let hot_slots = self
            .ssd_kv
            .as_ref()
            .ok_or_else(|| Error::from_reason("nemochonk: ssd_kv pool unavailable during prefill"))?
            .plan()
            .hot_slots_per_layer as usize;
        let max_chunk_tokens = PREFILL_CHUNK_TOKENS
            .min(hot_slots.saturating_sub(2).max(1) * NEMOCHONK_SSD_KV_PAGE_TOKENS);

        let _ = self.ensure_seq_recurrent(seq_id)?;
        let mut cursor = start;
        let mut last_logits: Option<MxArray> = None;

        while cursor < end {
            self.check_turn_cancelled()?;
            let chunk_end = (cursor + max_chunk_tokens).min(end);
            let is_last = chunk_end == end;
            let chunk_ids = &full_tokens[cursor..chunk_end];

            let out = {
                let _stream_ctx = StreamContext::new(stream);
                let Self {
                    weights,
                    ssd_kv,
                    seq_recurrent,
                    ..
                } = self;
                let pool = ssd_kv.as_mut().ok_or_else(|| {
                    Error::from_reason("nemochonk: ssd_kv pool missing during prefill")
                })?;
                let gdp_state = seq_recurrent.get_mut(&seq_id).ok_or_else(|| {
                    Error::from_reason(format!("nemochonk: missing GDP state for seq {seq_id}"))
                })?;
                forward_ssd_kv_prefill_chunk(weights, pool, gdp_state, chunk_ids, cursor, is_last)?
            };

            if !is_last {
                // Synchronously materialize intermediate chunk writes + GDP state BEFORE
                // the next chunk's `prepare_write_tokens` can evict and D2H-read hot slots.
                let _stream_ctx = StreamContext::new(stream);
                let mut eval_refs: Vec<&MxArray> = Vec::new();
                eval_refs.push(&out.hidden_h_final);
                if let Some(gdp) = self.seq_recurrent.get(&seq_id) {
                    gdp.collect_arrays_for_eval(&mut eval_refs);
                }
                MxArray::eval_arrays_with_context(&eval_refs, "nemochonk_ssd_kv_prefill_chunk")?;
                crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
            } else {
                let _stream_ctx = StreamContext::new(stream);
                if let Some(gdp) = self.seq_recurrent.get(&seq_id) {
                    let mut gdp_refs: Vec<&MxArray> = Vec::with_capacity(gdp.layers.len() * 2);
                    gdp.collect_arrays_for_eval(&mut gdp_refs);
                    if !gdp_refs.is_empty() {
                        MxArray::async_eval_arrays(&gdp_refs);
                    }
                }
                last_logits = out.last_logits_f32;
            }
            cursor = chunk_end;
        }

        self.ssd_kv_decode_step = 0;
        self.pending_ssd_wave_sel_next.clear();
        self.pending_ssd_wave_pinned_block = None;
        last_logits
            .ok_or_else(|| Error::from_reason("nemochonk ssd_kv_prefill_range produced no logits"))
    }

    /// Single-token SSD-KV autoregressive decode step (`Q = 1`), leaving CUDA Graphs active.
    fn run_ssd_kv_decode_step(&mut self, token_id: u32) -> Result<MxArray> {
        let seq_id = self.active_paged_seq;
        let decode_step = self.ssd_kv_decode_step;
        let Self {
            weights,
            ssd_kv,
            seq_recurrent,
            ..
        } = self;
        let pool = ssd_kv
            .as_mut()
            .ok_or_else(|| Error::from_reason("nemochonk: ssd_kv pool missing during decode"))?;
        let pos = pool.request_tokens().len();
        let gdp_state = seq_recurrent.get_mut(&seq_id).ok_or_else(|| {
            Error::from_reason(format!(
                "nemochonk ssd_kv decode: missing GDP state for seq {seq_id}"
            ))
        })?;
        let out = forward_ssd_kv_decode_step(weights, pool, gdp_state, token_id, pos, decode_step)?;
        self.pending_ssd_wave_sel_next = out.wave_sel_next;
        self.pending_ssd_wave_pinned_block = Some((pos / NEMOCHONK_SSD_KV_PAGE_TOKENS) as u32);
        self.ssd_kv_decode_step = decode_step.saturating_add(1);
        Ok(out.logits_f32)
    }

    /// Evaluate the current SSD-KV decode step's sampled token (+ GDP states + any
    /// `sel_next` outputs) in ONE GPU sync and immediately dispatch the background
    /// 1-step-ahead `ReadWave` while CPU handles streaming & next-step prep.
    fn eval_ssd_kv_decode_step(
        &mut self,
        next_token: &MxArray,
        logits: &MxArray,
        budget_forced: bool,
    ) {
        let seq_id = self.active_paged_seq;
        let has_wave = !self.pending_ssd_wave_sel_next.is_empty();
        let mut eval_refs: Vec<&MxArray> =
            Vec::with_capacity(2 + self.pending_ssd_wave_sel_next.len() + 64);
        eval_refs.push(next_token);
        if budget_forced {
            eval_refs.push(logits);
        }
        if let Some(gdp) = self.seq_recurrent.get(&seq_id) {
            gdp.collect_arrays_for_eval(&mut eval_refs);
        }
        for (_, sel_next) in &self.pending_ssd_wave_sel_next {
            eval_refs.push(sel_next);
        }

        if has_wave {
            if let Err(err) =
                MxArray::eval_arrays_with_context(&eval_refs, "nemochonk_ssd_kv_decode_wave")
            {
                tracing::warn!(
                    target: "mlx_core::nemochonk::ssd_kv",
                    error = %err,
                    "NemoChonk SSD-KV decode wave eval failed"
                );
                self.pending_ssd_wave_sel_next.clear();
                self.pending_ssd_wave_pinned_block = None;
                return;
            }
            let pending = std::mem::take(&mut self.pending_ssd_wave_sel_next);
            let pinned_block = self.pending_ssd_wave_pinned_block.take();
            if let Some(pool) = self.ssd_kv.as_mut() {
                let sel_refs: Vec<(usize, &MxArray)> =
                    pending.iter().map(|(layer, arr)| (*layer, arr)).collect();
                let pinned_slice: &[u32] = pinned_block.as_slice();
                if let Err(err) = pool.submit_read_wave_from_sel_next(&sel_refs, pinned_slice) {
                    tracing::warn!(
                        target: "mlx_core::nemochonk::ssd_kv",
                        error = %err,
                        "NemoChonk SSD-KV ReadWave submit failed"
                    );
                }
            }
        } else {
            MxArray::async_eval_arrays(&eval_refs);
        }
    }

    /// Quiesce and discard any unused terminal SSD-KV `ReadWave` at the end of
    /// a decode loop. Never fails a completed response: if the pool is already
    /// unhealthy (e.g. async writer died or an earlier H2D upload poisoned it),
    /// logs a warning and tears down the poisoned pool while still returning
    /// `Ok(())`.
    fn end_ssd_kv_decode(&mut self) -> Result<()> {
        self.pending_ssd_wave_sel_next.clear();
        self.pending_ssd_wave_pinned_block = None;
        let poisoned_err = self.ssd_kv.as_mut().and_then(|pool| {
            pool.discard_pending_wave();
            pool.check_health().err()
        });
        if let Some(err) = poisoned_err {
            tracing::warn!(
                target: "mlx_core::nemochonk::ssd_kv",
                error = %err,
                "NemoChonk SSD-KV pool unhealthy at end_decode; tearing down poisoned pool while preserving completed response"
            );
            let _ = self.deactivate_ssd_kv_and_restore_paged();
        }
        Ok(())
    }

    /// Tick SSD prefix disk when running in flat/serial engine mode.
    pub fn flat_tick(&mut self) {
        self.drain_pending_prefill_publishes(None);
        let durable_before = self.telemetry.durable.load(Ordering::Relaxed);
        let gen_before = self.states.generation();
        let landed = if let (Some(disk), Some(adapter)) =
            (self.disk.as_mut(), self.paged_adapter.as_mut())
        {
            disk.tick(&mut self.states, adapter, false)
        } else {
            false
        };
        let progressed = landed || self.telemetry.durable.load(Ordering::Relaxed) != durable_before;
        if progressed || self.states.generation() != gen_before {
            self.sync_state_marks_impl();
        }
        self.publish_disk_progress_to_governor(progressed);
    }

    // -----------------------------------------------------------------------
    // Per-sequence GDP recurrent state helpers
    // -----------------------------------------------------------------------

    fn ensure_seq_recurrent(&mut self, seq_id: SeqId) -> Result<&mut NemoChonkRecurrentState> {
        if !self.seq_recurrent.contains_key(&seq_id) {
            let zero = NemoChonkRecurrentState::zeros(&self.weights.config)?;
            self.seq_recurrent.insert(seq_id, zero);
        }
        self.seq_recurrent.get_mut(&seq_id).ok_or_else(|| {
            Error::from_reason(format!(
                "nemochonk: missing GDP recurrent state for seq {seq_id}"
            ))
        })
    }

    fn reset_seq_recurrent(&mut self, seq_id: SeqId) -> Result<()> {
        let zero = NemoChonkRecurrentState::zeros(&self.weights.config)?;
        self.seq_recurrent.insert(seq_id, zero);
        Ok(())
    }

    fn install_seq_recurrent(&mut self, seq_id: SeqId, state: NemoChonkRecurrentState) {
        self.seq_recurrent.insert(seq_id, state);
    }

    /// Cleanly drop and roll back any mid-layer paused prefill run for `seq_id`.
    ///
    /// When a sub-chunk was paused mid-layers (`recorded_in_chunk > 0`), rewinds
    /// the adapter's recorded tokens back to `sub_start` and restores `pre_unit_gdp`
    /// so half-written DSA blocks can NEVER be registered into the shared prefix cache
    /// (e.g. during preemption) or left out of sync with GDP state.
    fn rollback_paused_prefill(&mut self, seq_id: SeqId) {
        let Some(run) = self.prefill_runs.remove(&seq_id) else {
            return;
        };
        if run.recorded_in_chunk > 0 {
            if let Some(adapter) = self.paged_adapter.as_mut() {
                let _ = adapter.rollback_last_tokens_for(seq_id, run.recorded_in_chunk);
            }
            if let Some(active) = run.active_chunk {
                self.seq_recurrent.insert(seq_id, active.pre_unit_gdp);
            }
        }
    }

    fn release_seq_state(&mut self, seq_id: SeqId) {
        self.end_seq_used_state(seq_id);
        self.rollback_paused_prefill(seq_id);
        self.abort_scheduled_solo_verify_tree_impl(seq_id);
        self.seq_recurrent.remove(&seq_id);
        self.seq_mtp.remove(&seq_id);
        self.pending_verify.remove(&seq_id);
        self.seq_published_rows.remove(&seq_id);
        self.seq_cache_salts.remove(&seq_id);
        self.seq_reuse_cache.remove(&seq_id);
        self.seq_prompt_lens.remove(&seq_id);
        self.seq_static_breaks.remove(&seq_id);
        self.seq_dynamic_breaks.remove(&seq_id);
        self.seq_prefill_anchor.remove(&seq_id);
        self.seq_boundary_candidate.remove(&seq_id);
        self.pending_prefill_publishes
            .retain(|p| p.seq_id != seq_id);
        if let Some(disk) = self.disk.as_mut() {
            disk.close(seq_id);
        }
    }

    // -----------------------------------------------------------------------
    // Prefix state lookup, restore (RAM + SSD), and publication
    // -----------------------------------------------------------------------

    /// Find the deepest reusable prefix state strictly shorter than `tokens.len()`
    /// in RAM (`HybridStateStore`) or on SSD (`NemoChonkDisk`), restoring from SSD
    /// when `allow_ssd_restore` is `true`.
    ///
    /// When `allow_ssd_restore` is `false` (contended admission while peer lanes
    /// are actively decoding on the model thread), restricts lookup strictly to
    /// RAM-resident states whose entire KV+index block chain is already hot in RAM
    /// so synchronous SSD reads never stall unrelated active decode lanes.
    ///
    /// Returns `Some((entry_id, depth, from_disk))` where `entry_id` has a live
    /// RAM copy in `self.states` and every KV+index block `0..depth/32` is cached
    /// in RAM (or on SSD when `allow_ssd_restore` is `true`).
    /// Reserve `restore_bytes` under the `MemoryGovernor` (protecting
    /// `candidate_id`, `seq_id`, and `tokens` while allowing reclaimable
    /// extents/states/idle owners to be freed) BEFORE calling
    /// `disk.read_persisted_state(...)` to materialize GPU arrays.
    ///
    /// Returns:
    /// - `Some(Some(reservation))`: Governor admitted the restore; caller MUST
    ///   hold `reservation` across `read_persisted_state(...)`.
    /// - `Some(None)`: Model is not registered with Governor (unclaimed) or
    ///   `restore_bytes == 0`.
    /// - `None`: Governor refused the restore allocation; caller MUST preserve
    ///   the valid SSD entry intact and fall back cleanly.
    fn admit_ssd_state_restore(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        candidate_id: EntryId,
        restore_bytes: u64,
    ) -> Option<Option<Reservation<'static>>> {
        if restore_bytes == 0 {
            return Some(None);
        }
        let Some(guard) = self.memory_registration.as_ref() else {
            return Some(None);
        };
        let gov = guard.governor();
        let model_id = guard.model_id();
        // Optional cache-promotion claim (`ClaimClass::Optional`,
        // `ReachClass::Ordinary`, `NeedTiming::Immediate`): mirrors Splash's
        // state-cache promotion policy so SSD restore evicts reclaimable
        // ordinary memory when needed, never clobbers the caller's active lane
        // claim, never evicts `InUse` peer states, and never bypasses host
        // pressure via `InService` `host_exempt`.
        let (request_id, rank) = match self.active_governor_claim() {
            Some((_, _, active_spec)) => (active_spec.request_id, active_spec.rank),
            None => {
                let base = whole_turn_spec(0);
                (base.request_id, base.rank)
            }
        };
        let spec = ClaimSpec {
            cls: ClaimClass::Optional,
            request_id,
            rank,
            reach: ReachClass::Ordinary,
            timing: NeedTiming::Immediate,
        };
        let handle = gov.open(spec, model_id);
        let claim = handle.claim();
        let mut units = NemoChonkAllocateUnits {
            inner: self,
            claimant: seq_id,
            kept: tokens,
            protected_store: Some(candidate_id),
        };
        let allocation =
            governor_allocate(claim, spec, Refusal::Settled, false, &mut units, |_| {
                StateAdmission(gov.try_reserve(restore_bytes))
            });
        match allocation.admission.0 {
            Ok(reservation) => Some(Some(reservation)),
            Err(_) => None,
        }
    }

    fn lookup_or_restore_prefix_state(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        salt: u64,
        allow_ssd_restore: bool,
    ) -> Option<(EntryId, usize, bool)> {
        // Always drain already-computed boundaries into RAM (and register their
        // committed KV blocks) so contended peer lanes see them immediately, while
        // deferring synchronous SSD `disk.top_up` transfers when contended.
        self.drain_pending_prefill_publishes_mode(None, !allow_ssd_restore);
        if tokens.len() <= BLOCK_ROWS {
            return None;
        }
        let max_depth = tokens.len() - 1;
        let prompt = Lineage::text(tokens, salt);

        // 1. Check deepest RAM state whose KV blocks are all resident in RAM
        //    (or intact on SSD when uncontended SSD restore is allowed).
        let mut ram_hit: Option<(EntryId, usize)> = None;
        {
            let adapter = self.paged_adapter.as_ref()?;
            let disk = allow_ssd_restore.then_some(self.disk.as_ref()).flatten();
            let states = &self.states;
            let ram_candidate = states.deepest_accepted_within(prompt, max_depth, |entry_id| {
                let Some(entry) = states.get(entry_id) else {
                    return false;
                };
                if entry.ram().is_none() {
                    return false;
                }
                let row = entry.depth();
                if row == 0 || !row.is_multiple_of(BLOCK_ROWS) {
                    return false;
                }
                let all_hot = entry.chain().iter().all(|&h| adapter.prefix_cached(h));
                if all_hot {
                    return true;
                }
                disk.is_some_and(|d| {
                    d.chain_intact(tokens, salt, row, &|h| adapter.prefix_cached(h))
                })
            });
            if let Some(hit) = ram_candidate {
                ram_hit = Some((hit.id, hit.depth));
            }
        }

        // 2. Check SSD for any disk-only state deeper than `ram_hit` (only when
        //    uncontended so blocking SSD reads never stall active peer lanes).
        let floor = ram_hit.map_or(0, |(_, d)| d);
        if allow_ssd_restore && self.disk.is_some() {
            let chain = self.states.compute_chain(prompt);
            // Collect disk-only matching entries above `floor` and <= `max_depth`,
            // deepest first.
            let mut disk_candidates: Vec<(EntryId, usize)> = self
                .states
                .entries()
                .filter(|e| {
                    e.ram().is_none()
                        && e.disk().is_some_and(|d| d.landed)
                        && e.salt() == salt
                        && e.depth() > floor
                        && e.depth() <= max_depth
                        && e.depth().is_multiple_of(BLOCK_ROWS)
                        && e.extra_keys().is_empty()
                        && chain.starts_with(e.chain())
                        && tokens.starts_with(e.tokens())
                })
                .map(|e| (e.id(), e.depth()))
                .collect();
            disk_candidates.sort_by_key(|a| std::cmp::Reverse(a.1));

            let mut tried = 0usize;
            for (id, row) in disk_candidates {
                if tried >= 2 {
                    break;
                }
                if self.states.get(id).and_then(|e| e.disk()).is_none() {
                    continue;
                }
                let intact = {
                    let Some(adapter) = self.paged_adapter.as_ref() else {
                        break;
                    };
                    let Some(disk) = self.disk.as_ref() else {
                        break;
                    };
                    disk.chain_intact(tokens, salt, row, &|h| adapter.prefix_cached(h))
                };
                if !intact {
                    if let Some(disk) = self.disk.as_mut() {
                        disk.discard_entry(&mut self.states, id);
                    }
                    self.state_counters.invalidations =
                        self.state_counters.invalidations.saturating_add(1);
                    self.sync_state_marks_impl();
                    continue;
                }
                // Admit the restore allocation under the MemoryGovernor BEFORE
                // materializing GPU arrays from SSD. If admission refuses,
                // preserve the valid SSD entry intact and fall back cleanly.
                let restore_bytes = self
                    .recurrent_state_bytes()
                    .max(self.disk.as_ref().map_or(0, |d| d.codec.span_bytes()));
                let Some(restore_reservation) =
                    self.admit_ssd_state_restore(seq_id, tokens, id, restore_bytes)
                else {
                    break;
                };
                // Re-read disk key after the governor eviction pass (candidate
                // `id` was protected via `protected_store` and `kept`).
                let Some(key) = self.states.get(id).and_then(|e| e.disk()).map(|d| d.key) else {
                    drop(restore_reservation);
                    continue;
                };
                tried += 1;
                let read = {
                    let Some(disk) = self.disk.as_mut() else {
                        drop(restore_reservation);
                        break;
                    };
                    disk.read_persisted_state(&mut self.states, key, row)
                };
                drop(restore_reservation);
                match read {
                    DiskRead::State(decoded) => {
                        let _ = self.states.promote(id, decoded);
                        self.state_counters.disk_promotions =
                            self.state_counters.disk_promotions.saturating_add(1);
                        trim_state_store_ram(&mut self.states, self.state_ram_cap, Some(id));
                        self.sync_state_marks_impl();
                        return Some((id, row, true));
                    }
                    DiskRead::Busy | DiskRead::Io => {
                        break;
                    }
                    DiskRead::Failed => {
                        let _ = self.states.remove(id);
                        self.state_counters.invalidations =
                            self.state_counters.invalidations.saturating_add(1);
                        self.sync_state_marks_impl();
                    }
                }
            }
        }

        ram_hit
            .filter(|(id, _)| self.states.get(*id).and_then(|e| e.ram()).is_some())
            .map(|(id, depth)| (id, depth, false))
    }

    /// Publish a block-aligned GDP recurrent state at `row` (`row % 32 == 0`)
    /// into `HybridStateStore` and queue it (along with its KV+index blocks) to
    /// `PrefixDisk`.
    #[allow(clippy::too_many_arguments)]
    fn publish_prefix_state_at(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        salt: u64,
        row: usize,
        state: &NemoChonkRecurrentState,
        class: StateClass,
        is_head: bool,
        expedite: bool,
        defer_top_up: bool,
    ) {
        if row == 0 || !row.is_multiple_of(BLOCK_ROWS) || tokens.len() < row {
            return;
        }
        if state.seq_len != row {
            return;
        }
        if self
            .seq_published_rows
            .get(&seq_id)
            .is_some_and(|&prev| prev >= row)
        {
            return;
        }
        let Some(adapter) = self.paged_adapter.as_mut() else {
            return;
        };
        // Register all full KV+index blocks up to `row` in the prefix cache without
        // latching `already_registered`, so both mid-prefill replay boundaries and
        // deeper turn-end block boundaries register every block for `PoolBlocks`.
        let blocks = row / BLOCK_ROWS;
        let empty_keys: Vec<Vec<u64>> = vec![Vec::new(); blocks];
        let prev_active = adapter.active_seq_id();
        let reg_res = (|| -> std::result::Result<(), String> {
            adapter.activate_request(seq_id)?;
            adapter.register_committed_blocks(row, &empty_keys, salt)
        })();
        if let Some(prev) = prev_active
            && prev != seq_id
        {
            let _ = adapter.activate_request(prev);
        }
        if let Err(err) = reg_res {
            tracing::warn!("nemochonk: register_committed_blocks({seq_id}) at {row}: {err}");
            return;
        }
        let prefix_state = NemoChonkPrefixState::from_recurrent(state, &self.weights.config);
        let lineage = Lineage::text(&tokens[..row], salt);
        let inserted = match self.states.insert(lineage, prefix_state.clone(), class) {
            Ok(ins) => ins,
            Err(err) => {
                tracing::warn!("nemochonk: state store insert at {row}: {err}");
                return;
            }
        };
        if inserted.new {
            match class {
                StateClass::Checkpoint => {
                    self.state_counters.checkpoint_publications = self
                        .state_counters
                        .checkpoint_publications
                        .saturating_add(1);
                }
                StateClass::Ordinary => {
                    self.state_counters.replay_state_publications = self
                        .state_counters
                        .replay_state_publications
                        .saturating_add(1);
                }
            }
        } else {
            self.state_counters.deduplicated_state_publications = self
                .state_counters
                .deduplicated_state_publications
                .saturating_add(1);
            if self
                .states
                .get(inserted.id)
                .is_some_and(|e| e.ram().is_none())
            {
                let _ = self.states.promote(inserted.id, prefix_state);
            } else {
                // KV blocks backing an existing RAM entry may have been re-registered
                // after an earlier eviction; bump store generation so cached probes refresh.
                self.states.mark_changed();
            }
        }
        self.seq_published_rows.insert(seq_id, row);
        trim_state_store_ram(&mut self.states, self.state_ram_cap, Some(inserted.id));
        self.sync_state_marks_impl();

        if let (Some(disk), Some(adapter)) = (self.disk.as_mut(), self.paged_adapter.as_mut()) {
            disk.start_lineage(seq_id, tokens, salt, row);
            disk.notify_published(
                &self.states,
                seq_id,
                row,
                inserted.id,
                is_head,
                expedite,
                defer_top_up,
                adapter,
            );
        }
    }

    /// Materialize deferred mid-prefill publish boundaries into RAM (`HybridStateStore`
    /// and `register_committed_blocks`), optionally deferring synchronous SSD `disk.top_up`
    /// transfers when `defer_top_up` is `true` (e.g., while peer lanes are active).
    fn drain_pending_prefill_publishes_mode(
        &mut self,
        filter_seq: Option<SeqId>,
        defer_top_up: bool,
    ) {
        if self.pending_prefill_publishes.is_empty() {
            return;
        }
        let mut remaining = Vec::new();
        let mut ready = Vec::new();
        for item in self.pending_prefill_publishes.drain(..) {
            if filter_seq.is_none_or(|sid| item.seq_id == sid) {
                ready.push(item);
            } else {
                remaining.push(item);
            }
        }
        self.pending_prefill_publishes = remaining;
        for item in ready {
            let still_live = self
                .paged_adapter
                .as_ref()
                .and_then(|a| a.current_token_count_for(item.seq_id))
                .is_some_and(|n| (n as usize) >= item.row);
            if !still_live {
                continue;
            }
            self.publish_prefix_state_at(
                item.seq_id,
                &item.tokens,
                item.salt,
                item.row,
                &item.state,
                item.class,
                item.is_head,
                item.expedite,
                defer_top_up,
            );
        }
    }

    /// Materialize deferred mid-prefill publish boundaries once prefill eval
    /// has completed and immediately top up SSD transfers (`defer_top_up = false`).
    fn drain_pending_prefill_publishes(&mut self, filter_seq: Option<SeqId>) {
        self.drain_pending_prefill_publishes_mode(filter_seq, false);
    }

    /// Flush any lazy block-aligned decode boundary captured during `seq_id`'s
    /// turn onto `HybridStateStore` and `PrefixDisk`, then close its disk cursor.
    ///
    /// - [`DiskFlushMode::Defer`]: RAM state publication and committed block
    ///   registration still run immediately and `disk.close(seq_id)` marks the
    ///   cursor closed while retaining its owed blocks, whereas synchronous
    ///   `disk.top_up` / `disk.step_now` (which trigger `PoolBlocks::begin` GPU
    ///   stream synchronization) are deferred to non-blocking `poll_landings`
    ///   until the last peer closes or aborts.
    /// - [`DiskFlushMode::StepNow`]: runs `disk.step_now` immediately on final
    ///   peer completion (using shared-memory block pinning when available).
    /// - [`DiskFlushMode::StepNowEager`]: runs `disk.step_now_eager` immediately
    ///   on preemption, materializing victim KV blocks into host RAM with zero
    ///   GPU pins before `release_request_for(seq_id)` exposes them to eviction.
    fn flush_turn_boundary_state_with_mode(&mut self, seq_id: SeqId, mode: DiskFlushMode) {
        self.drain_pending_prefill_publishes_mode(Some(seq_id), true);
        let candidate = self.seq_boundary_candidate.remove(&seq_id);
        let salt = self.seq_cache_salts.get(&seq_id).copied().unwrap_or(0);
        if let Some((row, state)) = candidate {
            let live_tokens = self
                .paged_adapter
                .as_ref()
                .and_then(|a| a.request_tokens_for(seq_id))
                .map(|t| t.to_vec());
            if let Some(tokens) = live_tokens
                && row > 0
                && row.is_multiple_of(BLOCK_ROWS)
                && tokens.len() >= row
                && state.seq_len == row
                && self
                    .seq_published_rows
                    .get(&seq_id)
                    .is_none_or(|&prev| prev < row)
            {
                let mut gdp_arrays: Vec<&MxArray> = Vec::with_capacity(state.layers.len() * 2);
                state.collect_arrays_for_eval(&mut gdp_arrays);
                if let Err(err) = MxArray::eval_arrays_with_context(
                    &gdp_arrays,
                    "nemochonk_publish_boundary_state",
                ) {
                    tracing::warn!(
                        "nemochonk: discarding boundary state for seq {seq_id} at {row}: {err}"
                    );
                } else {
                    self.publish_prefix_state_at(
                        seq_id,
                        &tokens,
                        salt,
                        row,
                        &state,
                        StateClass::Ordinary,
                        false,
                        true,
                        true,
                    );
                }
            }
        }
        if self.disk.is_some() && self.paged_adapter.is_some() {
            let durable_before = self.telemetry.durable.load(Ordering::Relaxed);
            let gen_before = self.states.generation();
            let mut landed = false;
            match mode {
                DiskFlushMode::Defer => {
                    self.mark_disk_flush_deferred();
                    if let (Some(disk), Some(adapter)) =
                        (self.disk.as_mut(), self.paged_adapter.as_mut())
                    {
                        disk.close(seq_id);
                        landed = disk.tick(&mut self.states, adapter, true);
                    }
                }
                DiskFlushMode::StepClosedBounded => {
                    self.clear_disk_flush_deferred();
                    if let (Some(disk), Some(adapter)) =
                        (self.disk.as_mut(), self.paged_adapter.as_mut())
                    {
                        disk.close(seq_id);
                        landed = disk.step_closed_bounded(
                            &mut self.states,
                            adapter,
                            STALE_CLOSED_STEP_MAX_BLOCKS,
                        );
                    }
                }
                DiskFlushMode::StepNow => {
                    self.clear_disk_flush_deferred();
                    if let (Some(disk), Some(adapter)) =
                        (self.disk.as_mut(), self.paged_adapter.as_mut())
                    {
                        disk.close(seq_id);
                        disk.step_now(&mut self.states, adapter);
                    }
                }
                DiskFlushMode::StepNowEager => {
                    self.clear_disk_flush_deferred();
                    if let (Some(disk), Some(adapter)) =
                        (self.disk.as_mut(), self.paged_adapter.as_mut())
                    {
                        disk.close(seq_id);
                        disk.step_now_eager(&mut self.states, adapter);
                    }
                }
            }
            let progressed =
                landed || self.telemetry.durable.load(Ordering::Relaxed) != durable_before;
            if progressed || self.states.generation() != gen_before {
                self.sync_state_marks_impl();
            }
            self.publish_disk_progress_to_governor(progressed);
        }
    }

    fn flush_turn_boundary_state(&mut self, seq_id: SeqId) {
        let defer_for_peer = self.should_defer_disk_for_seq(
            seq_id,
            self.effective_host_has_metal(),
            self.effective_is_test_build(),
        );
        let mode = if defer_for_peer {
            if self.deferred_disk_flush_is_stale() {
                DiskFlushMode::StepClosedBounded
            } else {
                DiskFlushMode::Defer
            }
        } else {
            DiskFlushMode::StepNow
        };
        self.flush_turn_boundary_state_with_mode(seq_id, mode);
    }

    fn finalize_paged_turn_with_env(
        &mut self,
        reuse_cache: bool,
        cache_salt: u64,
        host_has_metal: bool,
        is_test_build: bool,
    ) {
        self.last_prefill_slice_synced = false;
        self.turn_explicit_max_new_tokens = None;
        let seq = self.active_paged_seq;
        if self.ssd_kv.is_some() || self.paged_restore_pending {
            self.pending_ssd_wave_sel_next.clear();
            self.pending_ssd_wave_pinned_block = None;
            self.ssd_kv_decode_step = 0;
            synchronize_gpu_streams_if_available();
            let healthy = self.ssd_kv.as_mut().is_some_and(|pool| {
                pool.discard_pending_wave();
                pool.check_health().is_ok()
            });
            if !reuse_cache || !healthy {
                self.release_seq_state(seq);
                self.cached_token_history.clear();
                let _ = self.deactivate_ssd_kv_and_restore_paged();
            }
            return;
        }
        self.end_seq_used_state(seq);
        let defer_for_peer = self.should_defer_disk_for_seq(seq, host_has_metal, is_test_build);
        let mode = if defer_for_peer {
            if self.deferred_disk_flush_is_stale() {
                DiskFlushMode::StepClosedBounded
            } else {
                DiskFlushMode::Defer
            }
        } else {
            DiskFlushMode::StepNow
        };
        self.flush_turn_boundary_state_with_mode(seq, mode);
        if let Some(adapter) = self.paged_adapter.as_mut() {
            if reuse_cache {
                if adapter.activate_request(seq).is_ok() {
                    let _ = adapter.finalize_turn_keep_live(&[], cache_salt);
                } else {
                    let _ = adapter.register_full_blocks_for_reuse_for(seq, &[], cache_salt, false);
                }
            } else {
                let _ = adapter.register_full_blocks_for_reuse_for(seq, &[], cache_salt, false);
                let _ = adapter.release_request_for(seq);
            }
        }
        if !reuse_cache {
            self.release_seq_state(seq);
        }
        self.maybe_trim_cuda_on_idle();
    }

    fn preempt_scheduled_cache_impl(
        &mut self,
        seq_id: SeqId,
        cache_salt: u64,
        _mode: PreemptionMode,
    ) -> Result<()> {
        self.last_prefill_slice_synced = false;
        // CRITICAL: roll back any paused mid-layer prefill sub-chunk FIRST so
        // half-written DSA KV blocks are NEVER registered into the shared prefix cache.
        self.rollback_paused_prefill(seq_id);
        // Preemption only runs under pool pressure right before
        // `release_request_for(seq_id)` exposes the victim's blocks to
        // immediate eviction by the surviving peer. Never defer SSD capture
        // here, and eagerly materialize victim blocks into host memory with
        // zero GPU pins so the checkpoint is safely staged AND 100% of the
        // victim's pool blocks become immediately reclaimable.
        self.flush_turn_boundary_state_with_mode(seq_id, DiskFlushMode::StepNowEager);
        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
            Error::from_reason("nemochonk: paged adapter unavailable during preemption")
        })?;
        adapter
            .register_full_blocks_for_reuse_for(seq_id, &[], cache_salt, false)
            .and_then(|_| adapter.release_request_for(seq_id).map(|_| ()))
            .map_err(Error::from_reason)?;
        self.release_seq_state(seq_id);
        Ok(())
    }

    /// Install normalized block-aligned static prefix breakpoints for `seq_id`.
    fn set_seq_prefix_breakpoints_inner(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        let total = prompt_tokens as usize;
        self.seq_prompt_lens.insert(seq_id, total);
        self.seq_dynamic_breaks.remove(&seq_id);
        let mut aligned: Vec<usize> = breakpoints
            .iter()
            .filter_map(|&raw| {
                let b = ((raw as usize) / BLOCK_ROWS) * BLOCK_ROWS;
                (b >= BLOCK_ROWS && b < total).then_some(b)
            })
            .collect();
        aligned.sort_unstable();
        aligned.dedup();
        if aligned.is_empty() {
            self.seq_static_breaks.remove(&seq_id);
        } else {
            self.seq_static_breaks.insert(seq_id, aligned);
        }
    }

    /// Prune per-sequence static and dynamic prefix breakpoints to keep only
    /// block-aligned offsets strictly inside `(cached, total_tokens)`, or drop
    /// them entirely when cache reuse is disabled.
    fn prune_seq_breaks(
        &mut self,
        seq_id: SeqId,
        cached: usize,
        total_tokens: usize,
        reuse_cache: bool,
    ) {
        if !reuse_cache {
            self.seq_static_breaks.remove(&seq_id);
            self.seq_dynamic_breaks.remove(&seq_id);
            return;
        }
        if let Some(bps) = self.seq_static_breaks.get_mut(&seq_id) {
            bps.retain(|&b| b > cached && b < total_tokens && b.is_multiple_of(BLOCK_ROWS));
            if bps.is_empty() {
                self.seq_static_breaks.remove(&seq_id);
            }
        }
        if let Some(bps) = self.seq_dynamic_breaks.get_mut(&seq_id) {
            bps.retain(|&b| b > cached && b < total_tokens && b.is_multiple_of(BLOCK_ROWS));
            if bps.is_empty() {
                self.seq_dynamic_breaks.remove(&seq_id);
            }
        }
    }

    /// Prepare `paged_adapter` for `seq_id` inside a Governor `allocate()` loop
    /// protecting `protected_store`, `seq_id`, and `kept` tokens.
    #[allow(clippy::too_many_arguments)]
    fn prepare_adapter_for_turn_governed(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        warm_eligible: bool,
        allow_ssd_restore: bool,
        protected_store: Option<EntryId>,
        skip_lookup: bool,
        max_hit: u32,
        expect_full_restore: bool,
    ) -> Result<PagedTurnPlan> {
        let empty_per_block: Vec<Vec<u64>> = if skip_lookup {
            Vec::new()
        } else {
            vec![Vec::new(); tokens.len() / BLOCK_ROWS]
        };

        let run_prepare =
            |adapter: &mut PagedKVCacheAdapter| -> std::result::Result<PagedTurnPlan, String> {
                if seq_id != 0 && !warm_eligible {
                    let _ = adapter.release_request_for(seq_id);
                }
                ensure_adapter_seq(adapter, seq_id).map_err(|e| e.reason)?;
                if allow_ssd_restore && protected_store.is_some() && max_hit > 0 && !warm_eligible {
                    adapter.arm_state_restore(max_hit);
                }
                if seq_id != 0 {
                    adapter.prepare_turn_per_block_booking_hit_only(
                        seq_id,
                        tokens,
                        tokens.len() as u32,
                        &empty_per_block,
                        cache_salt,
                        skip_lookup,
                        max_hit,
                    )
                } else {
                    adapter.prepare_turn_per_block_with_max_cache_hit_tokens(
                        seq_id,
                        tokens,
                        tokens.len() as u32,
                        warm_eligible,
                        &empty_per_block,
                        cache_salt,
                        skip_lookup,
                        max_hit,
                    )
                }
            };

        let Some(guard) = self.memory_registration.as_ref() else {
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("nemochonk: paged adapter unavailable in prime_prefix_state")
            })?;
            return run_prepare(adapter).map_err(Error::from_reason);
        };

        let gov = guard.governor();
        let model_id = guard.model_id();
        let (claim, spec, _transient_handle) =
            if let Some((_, claim, spec)) = self.active_governor_claim() {
                (claim, spec, None)
            } else {
                let spec = whole_turn_spec(0);
                let handle = gov.open(spec, model_id);
                let claim = handle.claim();
                (claim, spec, Some(handle))
            };
        let refusal_policy = if spec.cls == ClaimClass::InService {
            Refusal::Waits
        } else {
            Refusal::Settled
        };

        let mut units = NemoChonkAllocateUnits {
            inner: self,
            claimant: seq_id,
            kept: tokens,
            protected_store,
        };
        let allocation =
            governor_allocate(claim, spec, refusal_policy, false, &mut units, |units| {
                let Some(adapter) = units.inner.paged_adapter.as_mut() else {
                    return KvAdmission {
                        result: Err(Error::from_reason(
                            "nemochonk: paged adapter unavailable in prime_prefix_state",
                        )),
                        refusal: None,
                        failure: None,
                    };
                };
                adapter.clear_refusals();
                let prepared = run_prepare(adapter);
                let refusal = adapter.take_block_refusal();
                match prepared {
                    Ok(plan)
                        if expect_full_restore
                            && !warm_eligible
                            && plan.cached_prefix_len < max_hit
                            && refusal.is_some() =>
                    {
                        let _ = adapter.release_request_for(seq_id);
                        KvAdmission {
                            result: Err(Error::from_reason(
                                "paged cache could not reserve blocks for state restore",
                            )),
                            refusal,
                            failure: gov.failure(claim.id),
                        }
                    }
                    Ok(plan) => KvAdmission {
                        result: Ok(plan),
                        refusal: None,
                        failure: None,
                    },
                    Err(err) => {
                        let blocked = is_paged_allocation_blocked(&err) || refusal.is_some();
                        KvAdmission {
                            result: Err(Error::from_reason(err)),
                            refusal: blocked.then_some(refusal).flatten(),
                            failure: blocked.then(|| gov.failure(claim.id)).flatten(),
                        }
                    }
                }
            });
        if allocation.admission.result.is_err()
            && allocation.admission.memory_denied()
            && crate::engine::governor::governor::scheduler_judges()
        {
            crate::engine::governor::governor::note_lane_denial(allocation.denial);
        }
        allocation.admission.result
    }

    /// Shared prefix-priming logic for both single-session `PagedBackend` and
    /// multi-lane `HybridSchedulerBackend`.
    fn prime_prefix_state_for(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        allow_ssd_restore: bool,
    ) -> Result<NemoChonkPrefixInfo> {
        if tokens.is_empty() {
            return Err(Error::from_reason("nemochonk: empty prompt tokens"));
        }
        // Release any prior restored-state `in_use` mark and roll back any stale
        // paused layer-pass run before inspecting live adapter/GDP lengths.
        self.end_seq_used_state(seq_id);
        self.rollback_paused_prefill(seq_id);
        self.active_paged_seq = seq_id;
        self.seq_cache_salts.insert(seq_id, cache_salt);
        self.seq_reuse_cache.insert(seq_id, reuse_cache);
        self.seq_prompt_lens.insert(seq_id, tokens.len());
        self.seq_boundary_candidate.remove(&seq_id);
        self.pending_prefill_publishes
            .retain(|p| p.seq_id != seq_id);

        // Check if `seq_id` holds a warm live request whose GDP state matches
        // its recorded KV length AND `tokens` strictly extends `owner_history`.
        let live_adapter_len = self
            .paged_adapter
            .as_ref()
            .and_then(|a| a.current_token_count_for(seq_id))
            .map(|n| n as usize)
            .unwrap_or(0);
        let live_gdp_len = self
            .seq_recurrent
            .get(&seq_id)
            .map(|s| s.seq_len)
            .unwrap_or(0);
        let warm_eligible = reuse_cache
            && !owner_history.is_empty()
            && tokens.len() > owner_history.len()
            && tokens.starts_with(owner_history)
            && live_adapter_len == owner_history.len()
            && live_gdp_len == owner_history.len();

        // If not warm-continuing on the live sequence, look up the deepest
        // content-addressed prefix state in RAM (or SSD when `allow_ssd_restore`).
        let mut stored_hit: Option<(EntryId, usize, bool)> = None;
        if reuse_cache && !warm_eligible {
            stored_hit =
                self.lookup_or_restore_prefix_state(seq_id, tokens, cache_salt, allow_ssd_restore);
        }

        // Prepare the paged adapter for this turn under the MemoryGovernor.
        let (skip_lookup, raw_max_hit) = if warm_eligible {
            (false, (tokens.len() - 1) as u32)
        } else if let Some((_, depth, _)) = stored_hit {
            (false, u32::try_from(depth).unwrap_or(u32::MAX))
        } else {
            // No warm state and no stored GDP state: force cold KV prepare so
            // KV never advances past an uninitialized GDP state.
            (true, 0u32)
        };
        #[cfg(any(test, feature = "test-hooks"))]
        let (max_hit, expect_full_restore) = match self.force_partial_kv_cap.take() {
            Some(cap) => (raw_max_hit.min(cap), false),
            None => (raw_max_hit, stored_hit.is_some()),
        };
        #[cfg(not(any(test, feature = "test-hooks")))]
        let (max_hit, expect_full_restore) = (raw_max_hit, stored_hit.is_some());

        let plan: PagedTurnPlan = self.prepare_adapter_for_turn_governed(
            seq_id,
            tokens,
            cache_salt,
            warm_eligible,
            allow_ssd_restore,
            stored_hit.map(|(id, _, _)| id),
            skip_lookup,
            max_hit,
            expect_full_restore,
        )?;

        let cached = plan.cached_prefix_len as usize;

        if warm_eligible && cached == owner_history.len() {
            self.seq_prefill_anchor.insert(seq_id, cached);
            self.seq_published_rows
                .insert(seq_id, (cached / BLOCK_ROWS) * BLOCK_ROWS);
            self.prune_seq_breaks(seq_id, cached, tokens.len(), reuse_cache);
            return Ok(NemoChonkPrefixInfo {
                effective_cached_prefix_len: cached,
                suffix_len: tokens.len().saturating_sub(cached),
                full_tokens: tokens.to_vec(),
                cache_salt,
                state_aligned: true,
                match_source: "warm_live",
            });
        }

        if let Some((entry_id, expected_depth, from_disk)) = stored_hit
            && cached == expected_depth
            && let Some((mark, restored)) = self
                .states
                .get(entry_id)
                .and_then(|e| e.ram().map(|s| (e.mark(), s.recurrent.clone())))
        {
            if let Some(adapter) = self.paged_adapter.as_mut() {
                adapter
                    .confirm_aux_prefix_primed(cached as u32)
                    .map_err(Error::from_reason)?;
            }
            self.states.touch(entry_id);
            self.set_seq_used_state(seq_id, mark);
            self.install_seq_recurrent(seq_id, restored);
            self.seq_prefill_anchor.insert(seq_id, cached);
            self.seq_published_rows.insert(seq_id, cached);
            // Cold/SSD restored sequence starts a fresh suffix-seeded NoPE MTP lane.
            self.seq_mtp.remove(&seq_id);
            self.prune_seq_breaks(seq_id, cached, tokens.len(), reuse_cache);
            return Ok(NemoChonkPrefixInfo {
                effective_cached_prefix_len: cached,
                suffix_len: tokens.len().saturating_sub(cached),
                full_tokens: tokens.to_vec(),
                cache_salt,
                state_aligned: true,
                match_source: if from_disk { "ssd_state" } else { "ram_state" },
            });
        }

        // Partial KV tail eviction fallback: before dropping all the way to 0,
        // step down to the deepest intact shallower RAM state (`depth <= cached`).
        if reuse_cache && cached > 0 {
            let prompt = Lineage::text(tokens, cache_salt);
            let shallower_hit = {
                let states = &self.states;
                self.paged_adapter.as_ref().and_then(|adapter| {
                    states.deepest_accepted_within(prompt, cached, |entry_id| {
                        let Some(entry) = states.get(entry_id) else {
                            return false;
                        };
                        if entry.ram().is_none() {
                            return false;
                        }
                        let row = entry.depth();
                        if row == 0 || !row.is_multiple_of(BLOCK_ROWS) {
                            return false;
                        }
                        entry.chain().iter().all(|&h| adapter.prefix_cached(h))
                    })
                })
            };
            if let Some(hit) = shallower_hit
                && let Some((mark, restored)) = self
                    .states
                    .get(hit.id)
                    .and_then(|e| e.ram().map(|s| (e.mark(), s.recurrent.clone())))
            {
                let step_depth = hit.depth;
                let aligned_cached = if step_depth == cached {
                    cached
                } else {
                    let step_plan = self.prepare_adapter_for_turn_governed(
                        seq_id,
                        tokens,
                        cache_salt,
                        false,
                        false,
                        Some(hit.id),
                        false,
                        step_depth as u32,
                        false,
                    )?;
                    step_plan.cached_prefix_len as usize
                };
                if aligned_cached == step_depth {
                    if let Some(adapter) = self.paged_adapter.as_mut() {
                        adapter
                            .confirm_aux_prefix_primed(step_depth as u32)
                            .map_err(Error::from_reason)?;
                    }
                    self.states.touch(hit.id);
                    self.set_seq_used_state(seq_id, mark);
                    self.install_seq_recurrent(seq_id, restored);
                    self.seq_prefill_anchor.insert(seq_id, step_depth);
                    self.seq_published_rows.insert(seq_id, step_depth);
                    self.seq_mtp.remove(&seq_id);
                    self.prune_seq_breaks(seq_id, step_depth, tokens.len(), reuse_cache);
                    return Ok(NemoChonkPrefixInfo {
                        effective_cached_prefix_len: step_depth,
                        suffix_len: tokens.len().saturating_sub(step_depth),
                        full_tokens: tokens.to_vec(),
                        cache_salt,
                        state_aligned: true,
                        match_source: "ram_state",
                    });
                }
            }
        }

        // Cold fallback: if KV restored a shorter prefix with no intact shallower
        // GDP state, reset cleanly to 0 so KV & GDP stay aligned.
        if cached > 0 {
            let _ = self.prepare_adapter_for_turn_governed(
                seq_id, tokens, cache_salt, false, false, None, true, 0u32, false,
            )?;
        }

        self.reset_seq_recurrent(seq_id)?;
        self.seq_prefill_anchor.insert(seq_id, 0);
        self.seq_published_rows.insert(seq_id, 0);
        self.seq_mtp.remove(&seq_id);
        self.prune_seq_breaks(seq_id, 0, tokens.len(), reuse_cache);

        Ok(NemoChonkPrefixInfo {
            effective_cached_prefix_len: 0,
            suffix_len: tokens.len(),
            full_tokens: tokens.to_vec(),
            cache_salt,
            state_aligned: true,
            match_source: "none",
        })
    }

    // -----------------------------------------------------------------------
    // Paged prefill (shared between whole-turn PagedBackend & scheduled slices)
    // -----------------------------------------------------------------------

    /// Collect ascending, unique, block-aligned (`% BLOCK_ROWS == 0`) publish
    /// boundaries strictly inside `(start, full_tokens.len())`, merging rolling
    /// checkpoints, structural/replay boundaries, static breakpoints installed
    /// via `set_seq_prefix_breakpoints`, and dynamic cold-prefix coalescing
    /// breaks installed via `register_shared_prefill_break`.
    fn collect_publish_boundaries_for(
        &self,
        seq_id: SeqId,
        full_tokens: &[u32],
        start: usize,
    ) -> Vec<usize> {
        let total = full_tokens.len();
        let include_replay = self.disk.is_some() && total > MIN_DISK_PERSIST_ROWS;
        let anchor = self
            .seq_prefill_anchor
            .get(&seq_id)
            .copied()
            .unwrap_or(start)
            .min(start);
        let mut points =
            compute_prefill_publish_boundaries_for(full_tokens, anchor, include_replay);
        points.retain(|&p| p > start);
        if let Some(static_bps) = self.seq_static_breaks.get(&seq_id) {
            for &bp in static_bps {
                if bp > start && bp < total && bp.is_multiple_of(BLOCK_ROWS) {
                    points.push(bp);
                }
            }
        }
        if let Some(dyn_bps) = self.seq_dynamic_breaks.get(&seq_id) {
            for &bp in dyn_bps {
                if bp > start && bp < total && bp.is_multiple_of(BLOCK_ROWS) {
                    points.push(bp);
                }
            }
        }
        points.sort_unstable();
        points.dedup();
        points
    }

    /// Enqueue a block-aligned prefill publish boundary for `seq_id` with exact
    /// durability classification: dynamic coalescing breaks and prompt replay
    /// boundaries are `Ordinary + is_head + expedite`; static structural
    /// breakpoints are `Ordinary`; rolling checkpoints are disposable `Checkpoint`.
    fn queue_prefill_publish_boundary(
        &mut self,
        seq_id: SeqId,
        full_tokens: &[u32],
        cache_salt: u64,
        row: usize,
        replay_boundary: usize,
        state: NemoChonkRecurrentState,
    ) {
        let is_dynamic = self
            .seq_dynamic_breaks
            .get(&seq_id)
            .is_some_and(|v| v.binary_search(&row).is_ok());
        let is_static = self
            .seq_static_breaks
            .get(&seq_id)
            .is_some_and(|v| v.binary_search(&row).is_ok());
        let is_replay = row == replay_boundary;
        let class = if is_dynamic || is_replay || is_static {
            StateClass::Ordinary
        } else {
            StateClass::Checkpoint
        };
        // Mark static structural / `cache_control` breakpoints as heads too so
        // `PrefixDisk` bypasses `is_superseded` pruning and persists static
        // system+tools prefixes across date rollovers and new sessions.
        let is_head = is_dynamic || is_replay || is_static;
        let expedite = is_head;
        self.pending_prefill_publishes.push(PendingPrefillPublish {
            seq_id,
            tokens: full_tokens[..row].to_vec(),
            salt: cache_salt,
            row,
            state,
            class,
            is_head,
            expedite,
        });
    }

    fn collect_prefill_frontier(&self, seq_id: SeqId) -> Vec<MxArray> {
        let mut eval_refs: Vec<MxArray> = Vec::new();
        if let Some(gdp) = self.seq_recurrent.get(&seq_id) {
            for l in &gdp.layers {
                eval_refs.push(l.rec_state.clone());
                eval_refs.push(l.conv_state.clone());
            }
        }
        if let Some(adapter) = self.paged_adapter.as_ref() {
            for arr in adapter.pending_pool_write_arrays_for_eval() {
                eval_refs.push(arr);
            }
        }
        if let Some(mtp_lane) = self.seq_mtp.get(&seq_id) {
            if let Some(h) = mtp_lane.seed_hidden.as_ref() {
                eval_refs.push(h.clone());
            }
            let mut mtp_arrs: Vec<&MxArray> = Vec::new();
            for c in &mtp_lane.mtp_state.dsa_caches {
                c.collect_arrays_for_eval(&mut mtp_arrs);
            }
            for a in mtp_arrs {
                eval_refs.push(a.clone());
            }
        }
        eval_refs
    }

    fn async_eval_prefill_frontier(&self, seq_id: SeqId) -> Result<()> {
        let eval_refs = self.collect_prefill_frontier(seq_id);
        if !eval_refs.is_empty() {
            let ref_slice: Vec<&MxArray> = eval_refs.iter().collect();
            MxArray::flush_single_stream_gpu_barrier_with_context(
                &ref_slice,
                "nemochonk_prefill_frontier_async",
            )?;
        }
        Ok(())
    }

    /// Evaluate the slice's final outputs + pending pool writes + queued boundary
    /// GDP states + active MTP lane in ONE fused blocking GPU submission, clear
    /// dirty pool marks, and immediately publish queued boundaries into RAM
    /// (`HybridStateStore` + `register_committed_blocks`) so peers and
    /// `scheduled_prefix_probe` see them on the very next scheduler tick without
    /// waiting for turn completion.
    ///
    /// Returns `Ok(true)` iff a blocking GPU eval actually ran with zero
    /// remaining unsubmitted pool writes or post-eval async GPU work, allowing
    /// [`HybridSchedulerBackend::prefill_slice_already_synchronized`] to skip
    /// the scheduler's duplicate GPU synchronize.
    fn materialize_and_publish_pending_for_seq(
        &mut self,
        seq_id: SeqId,
        last_logits: Option<&MxArray>,
        extra_eval: &[MxArray],
        stream: Stream,
        defer_top_up: bool,
    ) -> Result<bool> {
        let did_eval = {
            let _stream_ctx = StreamContext::new(stream);
            let mut eval_refs: Vec<MxArray> = Vec::new();
            if let Some(logits) = last_logits {
                eval_refs.push(logits.clone());
            }
            for arr in extra_eval {
                eval_refs.push(arr.clone());
            }
            if let Some(gdp) = self.seq_recurrent.get(&seq_id) {
                for l in &gdp.layers {
                    eval_refs.push(l.rec_state.clone());
                    eval_refs.push(l.conv_state.clone());
                }
            }
            for item in &self.pending_prefill_publishes {
                if item.seq_id == seq_id {
                    for l in &item.state.layers {
                        eval_refs.push(l.rec_state.clone());
                        eval_refs.push(l.conv_state.clone());
                    }
                }
            }
            if let Some(adapter) = self.paged_adapter.as_ref() {
                for arr in adapter.pending_pool_write_arrays_for_eval() {
                    eval_refs.push(arr);
                }
            }
            if let Some(mtp_lane) = self.seq_mtp.get(&seq_id) {
                if let Some(h) = mtp_lane.seed_hidden.as_ref() {
                    eval_refs.push(h.clone());
                }
                let mut mtp_arrs: Vec<&MxArray> = Vec::new();
                for c in &mtp_lane.mtp_state.dsa_caches {
                    c.collect_arrays_for_eval(&mut mtp_arrs);
                }
                for a in mtp_arrs {
                    eval_refs.push(a.clone());
                }
            }
            let ran = !eval_refs.is_empty();
            if ran {
                let ref_slice: Vec<&MxArray> = eval_refs.iter().collect();
                MxArray::eval_arrays_with_context(&ref_slice, "nemochonk_prefill_slice_publish")?;
            }
            if let Some(adapter) = self.paged_adapter.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
            ran
        };
        self.drain_pending_prefill_publishes_mode(Some(seq_id), defer_top_up);
        let synced = did_eval
            && self
                .paged_adapter
                .as_ref()
                .is_none_or(|a| a.pending_pool_write_arrays_for_eval().is_empty());
        if synced {
            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
        }
        Ok(synced)
    }

    /// Evaluate a completed sub-chunk's full frontier (GDP, KV pool writes, MTP,
    /// and any reached publish boundaries) and publish queued boundaries to RAM
    /// before yielding cleanly between sub-chunks.
    fn materialize_between_subchunks(&mut self, seq_id: SeqId, stream: Stream) -> Result<()> {
        {
            let _stream_ctx = StreamContext::new(stream);
            let mut eval_refs: Vec<MxArray> = Vec::new();
            if let Some(gdp) = self.seq_recurrent.get(&seq_id) {
                for l in &gdp.layers {
                    eval_refs.push(l.rec_state.clone());
                    eval_refs.push(l.conv_state.clone());
                }
            }
            for item in &self.pending_prefill_publishes {
                if item.seq_id == seq_id {
                    for l in &item.state.layers {
                        eval_refs.push(l.rec_state.clone());
                        eval_refs.push(l.conv_state.clone());
                    }
                }
            }
            if let Some(adapter) = self.paged_adapter.as_ref() {
                for arr in adapter.pending_pool_write_arrays_for_eval() {
                    eval_refs.push(arr);
                }
            }
            if let Some(mtp_lane) = self.seq_mtp.get(&seq_id) {
                if let Some(h) = mtp_lane.seed_hidden.as_ref() {
                    eval_refs.push(h.clone());
                }
                let mut mtp_arrs: Vec<&MxArray> = Vec::new();
                for c in &mtp_lane.mtp_state.dsa_caches {
                    c.collect_arrays_for_eval(&mut mtp_arrs);
                }
                for a in mtp_arrs {
                    eval_refs.push(a.clone());
                }
            }
            if !eval_refs.is_empty() {
                let ref_slice: Vec<&MxArray> = eval_refs.iter().collect();
                MxArray::eval_arrays_with_context(
                    &ref_slice,
                    "nemochonk_prefill_between_subchunks",
                )?;
            }
            if let Some(adapter) = self.paged_adapter.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        }
        self.drain_pending_prefill_publishes_mode(Some(seq_id), true);
        Ok(())
    }

    /// Execute chunked paged prefill on `seq_id` over `full_tokens[start..end]`,
    /// cutting cleanly at all publish boundaries and `PREFILL_CHUNK_TOKENS`,
    /// publishing block-aligned GDP states into RAM immediately at slice end
    /// (with deferred SSD `top_up`), and seeding `seq_mtp` when active.
    #[allow(clippy::too_many_arguments)]
    fn paged_prefill_range(
        &mut self,
        seq_id: SeqId,
        full_tokens: &[u32],
        start: usize,
        end: usize,
        cache_salt: u64,
        stream: Stream,
        need_logits_at_end: bool,
        async_final_tail_logits: bool,
    ) -> Result<Option<MxArray>> {
        self.last_prefill_slice_synced = false;
        if start >= end || end > full_tokens.len() {
            return Err(Error::from_reason(format!(
                "nemochonk paged_prefill_range: invalid range [{start}..{end}) for len {}",
                full_tokens.len()
            )));
        }
        let _cuda_graphs_guard =
            (end - start >= 256).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);

        // Reserve all blocks covering `[start..end)` upfront so no later sub-chunk
        // can fail with `allocation_blocked` after an earlier sub-chunk committed.
        {
            let _gov_scope = self.ensure_governor_scope();
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("nemochonk: paged adapter unavailable during prefill")
            })?;
            let slice_rows = u32::try_from(end - start)
                .map_err(|_| Error::from_reason("nemochonk prefill slice overflows u32"))?;
            adapter
                .reserve_rows_for(seq_id, slice_rows)
                .map_err(Error::from_reason)?;
        }

        let publish_points = self.collect_publish_boundaries_for(seq_id, full_tokens, start);
        let replay_boundary = ((full_tokens.len().saturating_sub(1)) / BLOCK_ROWS) * BLOCK_ROWS;

        // Build exact sub-chunk cuts within `(start..=end]`.
        let mut cuts: Vec<usize> = Vec::new();
        let mut cursor = start;
        while cursor < end {
            let next = next_prefill_subchunk_end(cursor, end, &publish_points);
            cuts.push(next);
            cursor = next;
        }

        // Strict depth-1 double-buffered async window pipeline: queue window `w`
        // asynchronously on `stream` before waiting on window `w - 1`
        // (`prev_in_flight`), overlapping window `w + 1` CPU graph construction
        // with window `w` GPU execution while bounding in-flight memory to 1
        // window and keeping cancellation responsive between windows.
        let mut last_logits: Option<MxArray> = None;
        let mut prev_in_flight: Option<Vec<MxArray>> = None;
        let mut any_async_launched = false;
        let mut saved_pool_writes = self
            .paged_adapter
            .as_ref()
            .map(|a| a.snapshot_pending_pool_writes());
        let mut chunk_start = start;
        let prefill_res: Result<Option<MxArray>> = (|| {
            for chunk_end in cuts {
                if self
                    .turn_cancel
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Relaxed))
                {
                    return Err(Error::from_reason(PREFILL_CANCELLED));
                }

                #[cfg(any(test, feature = "test-hooks"))]
                self.recorded_prefill_chunk_ranges
                    .push((chunk_start, chunk_end));

                let chunk_ids = &full_tokens[chunk_start..chunk_end];
                let chunk_out = {
                    let _stream_ctx = StreamContext::new(stream);
                    {
                        let _gov_scope = self.ensure_governor_scope();
                        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                            Error::from_reason(
                                "nemochonk: paged adapter unavailable during prefill",
                            )
                        })?;
                        adapter
                            .record_tokens_for(seq_id, chunk_ids)
                            .map_err(Error::from_reason)?;
                    }

                    // Split borrows cleanly across `weights`, `paged_adapter`, `seq_recurrent`.
                    if !self.seq_recurrent.contains_key(&seq_id) {
                        let zero = NemoChonkRecurrentState::zeros(&self.weights.config)?;
                        self.seq_recurrent.insert(seq_id, zero);
                    }
                    let Self {
                        weights,
                        paged_adapter,
                        seq_recurrent,
                        prefill_block_table_cache,
                        ..
                    } = self;
                    let adapter = paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("nemochonk: paged adapter missing during prefill")
                    })?;
                    let gdp_state = seq_recurrent.get_mut(&seq_id).ok_or_else(|| {
                        Error::from_reason(format!("nemochonk: missing GDP state for seq {seq_id}"))
                    })?;

                    let compute_logits = need_logits_at_end && chunk_end == end;
                    forward_prefill_paged_opt(
                        weights,
                        chunk_ids,
                        None,
                        seq_id,
                        chunk_start,
                        adapter,
                        gdp_state,
                        compute_logits,
                        Some(prefill_block_table_cache),
                    )?
                };
                let (chunk_hidden, chunk_logits) = chunk_out;

                // Advance scheduled MTP lane with this chunk's hidden states if active.
                if self.seq_mtp.contains_key(&seq_id) {
                    let _stream_ctx = StreamContext::new(stream);
                    self.advance_scheduled_mtp_prefill(
                        seq_id,
                        chunk_end as u32,
                        &chunk_hidden,
                        chunk_ids,
                    )?;
                }

                // Queue state publication whenever `chunk_end` hits a planned boundary.
                if publish_points.binary_search(&chunk_end).is_ok()
                    && let Some(gdp_clone) = self.seq_recurrent.get(&seq_id).cloned()
                {
                    self.queue_prefill_publish_boundary(
                        seq_id,
                        full_tokens,
                        cache_salt,
                        chunk_end,
                        replay_boundary,
                        gdp_clone,
                    );
                }
                if chunk_end < end {
                    if self
                        .turn_cancel
                        .as_ref()
                        .is_some_and(|f| f.load(Ordering::Relaxed))
                    {
                        return Err(Error::from_reason(PREFILL_CANCELLED));
                    }
                    let cur_frontier = self.collect_prefill_frontier(seq_id);
                    {
                        let _stream_ctx = StreamContext::new(stream);
                        if !cur_frontier.is_empty() {
                            any_async_launched = true;
                            let ref_slice: Vec<&MxArray> = cur_frontier.iter().collect();
                            MxArray::flush_single_stream_gpu_barrier_with_context(
                                &ref_slice,
                                "nemochonk_prefill_window_async_submit",
                            )?;
                            if let Some(adapter) = self.paged_adapter.as_mut() {
                                adapter.mark_pending_pool_writes_submitted();
                                saved_pool_writes = Some(adapter.snapshot_pending_pool_writes());
                            }
                        }
                        if let Some(prev) = prev_in_flight.take()
                            && !prev.is_empty()
                        {
                            let prev_refs: Vec<&MxArray> = prev.iter().collect();
                            MxArray::eval_arrays_with_context(
                                &prev_refs,
                                "nemochonk_prefill_window_double_buffer",
                            )?;
                            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                        }
                    }
                    prev_in_flight = Some(cur_frontier);
                }

                if chunk_logits.is_some() {
                    last_logits = chunk_logits;
                }
                chunk_start = chunk_end;
            }

            // At slice completion, publish any crossed boundaries into RAM immediately
            // (deferring SSD `top_up`) so concurrent peers and `scheduled_prefix_probe`
            // wake on the very next scheduler tick.
            //
            // On final logit-producing slices (`async_final_tail_logits && need_logits_at_end
            // && end == full_tokens.len()`) where every queued publish boundary is strictly
            // earlier (`row < end`), submit the final tail chunk + LM head asynchronously
            // FIRST, then materialize & publish ONLY `prev_in_flight` + queued earlier
            // boundary snapshots while the tail chunk + LM head executes on GPU! This
            // eliminates the double blocking GPU sync (once on `last_logits`, then again on
            // `sampled`) while guaranteeing every published boundary tensor is 100% evaluated
            // before entering RAM/disk.
            if self
                .pending_prefill_publishes
                .iter()
                .any(|p| p.seq_id == seq_id)
            {
                let all_publishes_before_end = self
                    .pending_prefill_publishes
                    .iter()
                    .filter(|p| p.seq_id == seq_id)
                    .all(|p| p.row < end);
                if async_final_tail_logits
                    && need_logits_at_end
                    && end == full_tokens.len()
                    && all_publishes_before_end
                {
                    let mut cur_frontier = self.collect_prefill_frontier(seq_id);
                    if let Some(logits) = last_logits.as_ref() {
                        cur_frontier.push(logits.clone());
                    }
                    let mut publish_eval_refs: Vec<MxArray> =
                        prev_in_flight.take().unwrap_or_default();
                    for item in &self.pending_prefill_publishes {
                        if item.seq_id == seq_id {
                            for l in &item.state.layers {
                                publish_eval_refs.push(l.rec_state.clone());
                                publish_eval_refs.push(l.conv_state.clone());
                            }
                        }
                    }
                    {
                        let _stream_ctx = StreamContext::new(stream);
                        if !cur_frontier.is_empty() {
                            any_async_launched = true;
                            let ref_slice: Vec<&MxArray> = cur_frontier.iter().collect();
                            MxArray::flush_single_stream_gpu_barrier_with_context(
                                &ref_slice,
                                "nemochonk_prefill_window_async_submit",
                            )?;
                            if let Some(adapter) = self.paged_adapter.as_mut() {
                                adapter.mark_pending_pool_writes_submitted();
                                saved_pool_writes = Some(adapter.snapshot_pending_pool_writes());
                            }
                        }
                        if !publish_eval_refs.is_empty() {
                            let ref_slice: Vec<&MxArray> = publish_eval_refs.iter().collect();
                            MxArray::eval_arrays_with_context(
                                &ref_slice,
                                "nemochonk_prefill_slice_publish",
                            )?;
                            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                        }
                    }
                    self.drain_pending_prefill_publishes_mode(Some(seq_id), true);
                    self.last_prefill_slice_synced = false;
                } else {
                    let prev = prev_in_flight.take().unwrap_or_default();
                    let synced = self.materialize_and_publish_pending_for_seq(
                        seq_id,
                        last_logits.as_ref(),
                        &prev,
                        stream,
                        true,
                    )?;
                    self.last_prefill_slice_synced = synced;
                }
            } else if end < full_tokens.len() || prev_in_flight.is_some() {
                let mut cur_frontier = self.collect_prefill_frontier(seq_id);
                if let Some(logits) = last_logits.as_ref() {
                    cur_frontier.push(logits.clone());
                }
                let _stream_ctx = StreamContext::new(stream);
                if !cur_frontier.is_empty() {
                    any_async_launched = true;
                    let ref_slice: Vec<&MxArray> = cur_frontier.iter().collect();
                    MxArray::flush_single_stream_gpu_barrier_with_context(
                        &ref_slice,
                        "nemochonk_prefill_window_async_submit",
                    )?;
                    if let Some(adapter) = self.paged_adapter.as_mut() {
                        adapter.mark_pending_pool_writes_submitted();
                        saved_pool_writes = Some(adapter.snapshot_pending_pool_writes());
                    }
                }
                if let Some(prev) = prev_in_flight.take()
                    && !prev.is_empty()
                {
                    let prev_refs: Vec<&MxArray> = prev.iter().collect();
                    MxArray::eval_arrays_with_context(
                        &prev_refs,
                        "nemochonk_prefill_window_double_buffer",
                    )?;
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                }
            }

            Ok(last_logits)
        })();

        if let Err(err) = prefill_res {
            if any_async_launched {
                // Drain in-flight GPU windows before caller rewinds/releases KV pool slots.
                stream.synchronize();
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    self.prefill_error_stream_drains += 1;
                }
            }
            if let (Some(saved), Some(adapter)) = (saved_pool_writes, self.paged_adapter.as_mut()) {
                adapter.restore_pending_pool_writes(saved);
            }
            self.pending_prefill_publishes
                .retain(|p| p.seq_id != seq_id);
            return Err(err);
        }

        prefill_res
    }

    /// Resumable layer-pass scheduled prefill runner.
    ///
    /// - Uncontended slices (`budget_ms.is_none() && !has_paused`) and tiny tail
    ///   slices (`slice_len <= 128 && !has_paused`) bypass pass overhead and run
    ///   directly via [`Self::paged_prefill_range`].
    /// - Contended slices (`budget_ms = Some(ms)`) advance adaptive multi-block
    ///   windows targeting `ms` (`~100 ms` per pass), yielding
    ///   [`ScheduledPrefillPass::Paused`] so decoding peers interleave cleanly
    ///   instead of stalling for `1.2–1.7 s` behind a full 48-block prefill.
    #[allow(clippy::too_many_arguments)]
    fn run_scheduled_prefill_pass_impl(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        base: &NemoChonkPrefixInfo,
        start: usize,
        end: usize,
        generation_stream: Stream,
        budget_ms: Option<f64>,
    ) -> Result<ScheduledPrefillPass> {
        self.last_prefill_slice_synced = false;
        if self
            .turn_cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
        {
            self.rollback_paused_prefill(seq_id);
            return Err(Error::from_reason(PREFILL_CANCELLED));
        }
        if start >= end || end > source.len() {
            self.rollback_paused_prefill(seq_id);
            return Err(Error::from_reason(format!(
                "nemochonk run_scheduled_prefill_pass: invalid range [{start}..{end}) for len {}",
                source.len()
            )));
        }
        let slice_len = end - start;
        let _cuda_graphs_guard =
            (slice_len >= 256).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);

        self.active_paged_seq = seq_id;
        let has_paused = self.prefill_runs.contains_key(&seq_id);
        let need_logits_at_end = end == source.len();

        // Uncontended single-shot slices and tiny tail slices (`<= 32` under
        // contention) run directly with 0% pass overhead.
        if !has_paused && (budget_ms.is_none() || slice_len <= 32) {
            return self
                .paged_prefill_range(
                    seq_id,
                    source,
                    start,
                    end,
                    base.cache_salt,
                    generation_stream,
                    need_logits_at_end,
                    true,
                )
                .map(ScheduledPrefillPass::Done);
        }

        let mut run = if let Some(paused) = self.prefill_runs.remove(&seq_id) {
            let bad_slice = paused.slice_start != start || paused.slice_end != end;
            let bad_seq = paused
                .active_chunk
                .as_ref()
                .is_some_and(|active| active.seq_id != seq_id);
            if bad_slice || bad_seq {
                let (ps, pe) = (paused.slice_start, paused.slice_end);
                self.prefill_runs.insert(seq_id, paused);
                self.rollback_paused_prefill(seq_id);
                return Err(Error::from_reason(format!(
                    "nemochonk resumable prefill mismatch for seq {seq_id}: paused [{ps}..{pe}), got [{start}..{end})"
                )));
            }
            paused
        } else {
            // Reserve ALL blocks for `[start..end)` upfront before sub-chunk 1 runs
            // so no subsequent sub-chunk can fail with `allocation_blocked`.
            {
                let _gov_scope = self.ensure_governor_scope();
                let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason("nemochonk: paged adapter unavailable during prefill")
                })?;
                let slice_rows = u32::try_from(slice_len).map_err(|_| {
                    Error::from_reason("nemochonk resumable prefill slice overflows u32")
                })?;
                adapter
                    .reserve_rows_for(seq_id, slice_rows)
                    .map_err(Error::from_reason)?;
            }
            NemoChonkPrefillRun {
                slice_start: start,
                slice_end: end,
                next_subchunk_start: start,
                total_blocks: self.weights.blocks.len(),
                active_chunk: None,
                recorded_in_chunk: 0,
            }
        };

        let pass_started = Instant::now();
        let effective_budget = budget_ms.filter(|b| b.is_finite() && *b > 0.0);
        let replay_boundary = ((source.len().saturating_sub(1)) / BLOCK_ROWS) * BLOCK_ROWS;
        let mut last_logits: Option<MxArray> = None;

        // Snapshot dirty pool writes before running this pass so an error
        // cleanly restores the pre-pass pending-write set after GPU drain.
        let mut saved_pool_writes = self
            .paged_adapter
            .as_ref()
            .map(PagedKVCacheAdapter::snapshot_pending_pool_writes);
        let mut saved_mtp_pre_subchunk: Option<Option<NemoChonkMtpLane>> = None;
        let mut prev_subchunk_frontier: Vec<MxArray> = Vec::new();

        let loop_res: Result<ScheduledPrefillPass> = (|| {
            loop {
                if self
                    .turn_cancel
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Relaxed))
                {
                    return Err(Error::from_reason(PREFILL_CANCELLED));
                }

                // Start the next sub-chunk if paused between sub-chunks or fresh.
                if run.active_chunk.is_none() {
                    let sub_start = run.next_subchunk_start;
                    if sub_start >= end {
                        return Ok(ScheduledPrefillPass::Done(last_logits.take()));
                    }
                    // Recompute publish boundaries dynamically so any dynamic shared
                    // coalescing break registered while paused is honored immediately.
                    let publish_points =
                        self.collect_publish_boundaries_for(seq_id, source, sub_start);
                    let sub_end = next_prefill_subchunk_end(sub_start, end, &publish_points);
                    #[cfg(any(test, feature = "test-hooks"))]
                    self.recorded_prefill_chunk_ranges
                        .push((sub_start, sub_end));
                    let chunk_ids = &source[sub_start..sub_end];
                    let compute_logits = need_logits_at_end && sub_end == end;
                    let _ = self.ensure_seq_recurrent(seq_id)?;

                    let pass_state = {
                        let _stream_ctx = StreamContext::new(generation_stream);
                        {
                            let _gov_scope = self.ensure_governor_scope();
                            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                                Error::from_reason(
                                    "nemochonk: paged adapter unavailable during prefill",
                                )
                            })?;
                            adapter
                                .record_tokens_for(seq_id, chunk_ids)
                                .map_err(Error::from_reason)?;
                        }
                        run.recorded_in_chunk = chunk_ids.len() as u32;

                        let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                            Error::from_reason("nemochonk: paged adapter missing during prefill")
                        })?;
                        let gdp_state = self.seq_recurrent.get(&seq_id).ok_or_else(|| {
                            Error::from_reason(format!(
                                "nemochonk: missing GDP state for seq {seq_id}"
                            ))
                        })?;
                        begin_prefill_paged_pass_cached(
                            &self.weights,
                            chunk_ids,
                            None,
                            seq_id,
                            sub_start,
                            adapter,
                            gdp_state,
                            compute_logits,
                            Some(&mut self.prefill_block_table_cache),
                        )?
                    };
                    run.active_chunk = Some(pass_state);
                }

                let (start_bi, ctx_tokens, t_len) = {
                    let pass = run.active_chunk.as_ref().ok_or_else(|| {
                        Error::from_reason("nemochonk resumable prefill missing active_chunk")
                    })?;
                    (pass.next_block_idx, pass.start_pos + pass.t_len, pass.t_len)
                };

                let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                let remaining_specs = self.weights.config.blocks.get(start_bi..).unwrap_or(&[]);
                let max_blocks = compute_prefill_pass_max_blocks_weighted(
                    effective_budget,
                    elapsed_ms,
                    self.prefill_ms_per_block_tok,
                    remaining_specs,
                    ctx_tokens,
                    t_len,
                );

                let window_started = Instant::now();
                let step_out = {
                    let _stream_ctx = StreamContext::new(generation_stream);
                    let pass = run.active_chunk.as_mut().ok_or_else(|| {
                        Error::from_reason("nemochonk resumable prefill missing active_chunk")
                    })?;
                    let Self {
                        weights,
                        paged_adapter,
                        seq_recurrent,
                        ..
                    } = &mut *self;
                    let adapter = paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("nemochonk: paged adapter missing during prefill pass")
                    })?;
                    let gdp_state = seq_recurrent.get_mut(&seq_id).ok_or_else(|| {
                        Error::from_reason(format!("nemochonk: missing GDP state for seq {seq_id}"))
                    })?;
                    step_prefill_paged_pass(pass, weights, adapter, gdp_state, max_blocks)?
                };

                match step_out {
                    (ran_blocks, None) => {
                        let window_ms = window_started.elapsed().as_secs_f64() * 1000.0;
                        let end_bi = start_bi
                            .saturating_add(ran_blocks)
                            .min(self.weights.config.blocks.len());
                        let ran_weight: f64 = self.weights.config.blocks[start_bi..end_bi]
                            .iter()
                            .map(|spec| prefill_block_weight(spec, ctx_tokens))
                            .sum();
                        self.prefill_ms_per_block_tok = update_prefill_rate_ema_weighted(
                            self.prefill_ms_per_block_tok,
                            ran_blocks,
                            ran_weight,
                            t_len,
                            window_ms,
                        );
                        if let Some(budget) = effective_budget {
                            let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                            let ms_per_unit = if ran_weight > 0.0 {
                                window_ms / ran_weight
                            } else {
                                0.0
                            };
                            let next_weight = self
                                .weights
                                .config
                                .blocks
                                .get(end_bi)
                                .map_or(1.0, |spec| prefill_block_weight(spec, ctx_tokens));
                            let est_next_ms = ms_per_unit * next_weight;
                            let rem_ms = budget - elapsed_ms;
                            // Yield once 75% of the pass budget is consumed (matching
                            // Qwen4) or the estimated next block would overshoot.
                            if elapsed_ms >= budget * 0.75 || rem_ms < est_next_ms * 0.8 {
                                return Ok(ScheduledPrefillPass::Paused);
                            }
                        }
                    }
                    (ran_blocks, Some((chunk_hidden, chunk_logits))) => {
                        let end_bi = start_bi
                            .saturating_add(ran_blocks)
                            .min(self.weights.config.blocks.len());
                        let ran_weight: f64 = self.weights.config.blocks[start_bi..end_bi]
                            .iter()
                            .map(|spec| prefill_block_weight(spec, ctx_tokens))
                            .sum();
                        let finished = run.active_chunk.take().ok_or_else(|| {
                            Error::from_reason("nemochonk resumable prefill lost finished chunk")
                        })?;
                        let sub_start = finished.start_pos;
                        let sub_end = finished.sub_end();
                        let chunk_ids = &source[sub_start..sub_end];

                        // Snapshot MTP lane before advancing so an async frontier flush
                        // error restores MTP frontier + caches alongside GDP and KV slots.
                        saved_mtp_pre_subchunk = Some(self.seq_mtp.get(&seq_id).cloned());
                        // Advance scheduled MTP BEFORE clearing `recorded_in_chunk` so an
                        // MTP error cleanly restores `pre_unit_gdp` and rewinds KV tokens.
                        if self.seq_mtp.contains_key(&seq_id) {
                            let mtp_res = {
                                let _stream_ctx = StreamContext::new(generation_stream);
                                self.advance_scheduled_mtp_prefill(
                                    seq_id,
                                    sub_end as u32,
                                    &chunk_hidden,
                                    chunk_ids,
                                )
                            };
                            if let Err(err) = mtp_res {
                                run.active_chunk = Some(finished);
                                return Err(err);
                            }
                        }

                        let prev_recorded_in_chunk = run.recorded_in_chunk;
                        let prev_next_subchunk_start = run.next_subchunk_start;
                        let mut queued_publish_row: Option<usize> = None;
                        run.recorded_in_chunk = 0;
                        run.next_subchunk_start = sub_end;

                        // Recompute publish boundaries at sub-chunk completion so any
                        // dynamic coalescing break targeting `sub_end` registered while
                        // this sub-chunk was paused is immediately captured and published.
                        let publish_points =
                            self.collect_publish_boundaries_for(seq_id, source, sub_start);
                        if publish_points.binary_search(&sub_end).is_ok()
                            && let Some(gdp_clone) = self.seq_recurrent.get(&seq_id).cloned()
                        {
                            self.queue_prefill_publish_boundary(
                                seq_id,
                                source,
                                base.cache_salt,
                                sub_end,
                                replay_boundary,
                                gdp_clone,
                            );
                            queued_publish_row = Some(sub_end);
                        }

                        if chunk_logits.is_some() {
                            last_logits = chunk_logits;
                        }

                        if sub_end >= end {
                            let has_pending_publishes = self
                                .pending_prefill_publishes
                                .iter()
                                .any(|p| p.seq_id == seq_id);
                            let need_ema_sync =
                                effective_budget.is_some() && t_len >= 1024 && ran_blocks >= 2;
                            let all_publishes_before_end = self
                                .pending_prefill_publishes
                                .iter()
                                .filter(|p| p.seq_id == seq_id)
                                .all(|p| p.row < end);
                            if has_pending_publishes
                                && need_logits_at_end
                                && end == source.len()
                                && !need_ema_sync
                                && all_publishes_before_end
                            {
                                let mut cur_frontier = self.collect_prefill_frontier(seq_id);
                                if let Some(logits) = last_logits.as_ref() {
                                    cur_frontier.push(logits.clone());
                                }
                                let mut publish_eval_refs =
                                    std::mem::take(&mut prev_subchunk_frontier);
                                for item in &self.pending_prefill_publishes {
                                    if item.seq_id == seq_id {
                                        for l in &item.state.layers {
                                            publish_eval_refs.push(l.rec_state.clone());
                                            publish_eval_refs.push(l.conv_state.clone());
                                        }
                                    }
                                }
                                {
                                    let _stream_ctx = StreamContext::new(generation_stream);
                                    if !cur_frontier.is_empty() {
                                        let ref_slice: Vec<&MxArray> =
                                            cur_frontier.iter().collect();
                                        if let Err(err) =
                                            MxArray::flush_single_stream_gpu_barrier_with_context(
                                                &ref_slice,
                                                "nemochonk_prefill_window_async_submit",
                                            )
                                        {
                                            run.active_chunk = Some(finished);
                                            run.recorded_in_chunk = prev_recorded_in_chunk;
                                            run.next_subchunk_start = prev_next_subchunk_start;
                                            if let Some(row) = queued_publish_row {
                                                self.pending_prefill_publishes.retain(|p| {
                                                    !(p.seq_id == seq_id && p.row == row)
                                                });
                                            }
                                            return Err(err);
                                        }
                                        saved_mtp_pre_subchunk = None;
                                        if let Some(adapter) = self.paged_adapter.as_mut() {
                                            adapter.mark_pending_pool_writes_submitted();
                                            saved_pool_writes =
                                                Some(adapter.snapshot_pending_pool_writes());
                                        }
                                    }
                                    if !publish_eval_refs.is_empty() {
                                        let ref_slice: Vec<&MxArray> =
                                            publish_eval_refs.iter().collect();
                                        MxArray::eval_arrays_with_context(
                                            &ref_slice,
                                            "nemochonk_prefill_slice_publish",
                                        )?;
                                        crate::array::soft_trim_cache(
                                            crate::array::SoftTrimPhase::Prefill,
                                        );
                                    }
                                }
                                self.drain_pending_prefill_publishes_mode(Some(seq_id), true);
                                self.last_prefill_slice_synced = false;
                            } else if has_pending_publishes || need_ema_sync {
                                let extra_eval = std::mem::take(&mut prev_subchunk_frontier);
                                let synced = self.materialize_and_publish_pending_for_seq(
                                    seq_id,
                                    last_logits.as_ref(),
                                    &extra_eval,
                                    generation_stream,
                                    true,
                                )?;
                                self.last_prefill_slice_synced = synced;
                                saved_mtp_pre_subchunk = None;
                                if synced {
                                    saved_pool_writes = self
                                        .paged_adapter
                                        .as_ref()
                                        .map(PagedKVCacheAdapter::snapshot_pending_pool_writes);
                                    let window_ms = window_started.elapsed().as_secs_f64() * 1000.0;
                                    self.prefill_ms_per_block_tok =
                                        update_prefill_rate_ema_weighted(
                                            self.prefill_ms_per_block_tok,
                                            ran_blocks,
                                            ran_weight,
                                            t_len,
                                            window_ms,
                                        );
                                }
                            } else if sub_end < source.len() {
                                let flush_res = {
                                    let _stream_ctx = StreamContext::new(generation_stream);
                                    self.async_eval_prefill_frontier(seq_id)
                                };
                                if let Err(err) = flush_res {
                                    run.active_chunk = Some(finished);
                                    run.recorded_in_chunk = prev_recorded_in_chunk;
                                    run.next_subchunk_start = prev_next_subchunk_start;
                                    if let Some(row) = queued_publish_row {
                                        self.pending_prefill_publishes
                                            .retain(|p| !(p.seq_id == seq_id && p.row == row));
                                    }
                                    return Err(err);
                                }
                                saved_mtp_pre_subchunk = None;
                                if let Some(adapter) = self.paged_adapter.as_mut() {
                                    adapter.mark_pending_pool_writes_submitted();
                                    saved_pool_writes =
                                        Some(adapter.snapshot_pending_pool_writes());
                                }
                            }
                            return Ok(ScheduledPrefillPass::Done(last_logits.take()));
                        }

                        if let Some(budget) = effective_budget {
                            let elapsed_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                            // Always yield before starting any remaining sub-chunk
                            // (including a 1..=32-tok replay tail + lm_head + publish)
                            // once >= 75% of the pass budget has been spent.
                            if elapsed_ms >= budget * 0.75 {
                                self.materialize_between_subchunks(seq_id, generation_stream)?;
                                prev_subchunk_frontier.clear();
                                saved_mtp_pre_subchunk = None;
                                saved_pool_writes = self
                                    .paged_adapter
                                    .as_ref()
                                    .map(PagedKVCacheAdapter::snapshot_pending_pool_writes);
                                let window_ms = window_started.elapsed().as_secs_f64() * 1000.0;
                                self.prefill_ms_per_block_tok = update_prefill_rate_ema_weighted(
                                    self.prefill_ms_per_block_tok,
                                    ran_blocks,
                                    ran_weight,
                                    t_len,
                                    window_ms,
                                );
                                return Ok(ScheduledPrefillPass::Paused);
                            }
                        }
                        let cur_subchunk_frontier = self.collect_prefill_frontier(seq_id);
                        let flush_res = {
                            let _stream_ctx = StreamContext::new(generation_stream);
                            if cur_subchunk_frontier.is_empty() {
                                Ok(())
                            } else {
                                let ref_slice: Vec<&MxArray> =
                                    cur_subchunk_frontier.iter().collect();
                                MxArray::flush_single_stream_gpu_barrier_with_context(
                                    &ref_slice,
                                    "nemochonk_prefill_frontier_async",
                                )
                            }
                        };
                        if let Err(err) = flush_res {
                            run.active_chunk = Some(finished);
                            run.recorded_in_chunk = prev_recorded_in_chunk;
                            run.next_subchunk_start = prev_next_subchunk_start;
                            if let Some(row) = queued_publish_row {
                                self.pending_prefill_publishes
                                    .retain(|p| !(p.seq_id == seq_id && p.row == row));
                            }
                            return Err(err);
                        }
                        prev_subchunk_frontier = cur_subchunk_frontier;
                        saved_mtp_pre_subchunk = None;
                        if let Some(adapter) = self.paged_adapter.as_mut() {
                            adapter.mark_pending_pool_writes_submitted();
                            saved_pool_writes = Some(adapter.snapshot_pending_pool_writes());
                        }
                    }
                }
            }
        })();

        match loop_res {
            Ok(ScheduledPrefillPass::Paused) => {
                self.prefill_runs.insert(seq_id, run);
                Ok(ScheduledPrefillPass::Paused)
            }
            Ok(ScheduledPrefillPass::Done(logits)) => Ok(ScheduledPrefillPass::Done(logits)),
            Err(err) => {
                // Drain in-flight GPU work before rewinding KV slots and restoring pre-chunk GDP/MTP/pool state.
                generation_stream.synchronize();
                if let Some(prev_mtp) = saved_mtp_pre_subchunk {
                    match prev_mtp {
                        Some(lane) => {
                            self.seq_mtp.insert(seq_id, lane);
                        }
                        None => {
                            self.seq_mtp.remove(&seq_id);
                        }
                    }
                }
                if let (Some(saved), Some(adapter)) =
                    (saved_pool_writes, self.paged_adapter.as_mut())
                {
                    adapter.restore_pending_pool_writes(saved);
                }
                self.prefill_runs.insert(seq_id, run);
                self.rollback_paused_prefill(seq_id);
                Err(err)
            }
        }
    }

    /// Feed a prefill chunk's `(hidden_h_final [T, D], chunk_ids [T])` into
    /// `seq_id`'s live [`NemoChonkMtpLane`].
    fn advance_scheduled_mtp_prefill(
        &mut self,
        seq_id: SeqId,
        new_frontier: u32,
        hidden_h_final: &MxArray,
        chunk_ids: &[u32],
    ) -> Result<()> {
        let mut lane = self.seq_mtp.remove(&seq_id).ok_or_else(|| {
            Error::from_reason(format!(
                "nemochonk MTP prefill missing lane for seq {seq_id}"
            ))
        })?;
        let res = (|| -> Result<()> {
            let t = chunk_ids.len();
            if t == 0 {
                return Ok(());
            }
            let d = self.weights.config.dim as i64;
            let expected_frontier = lane
                .frontier
                .checked_add(t as u32)
                .ok_or_else(|| Error::from_reason("nemochonk MTP frontier overflow"))?;
            if expected_frontier != new_frontier {
                return Err(Error::from_reason(format!(
                    "nemochonk MTP prefill frontier mismatch: expected {expected_frontier}, got {new_frontier}"
                )));
            }

            if let Some(prev_h) = lane.seed_hidden.as_ref() {
                // Pair [prev_h, h[0..t-1]] with chunk_ids[0..t] (KV-only: skips wq/attn/MoE/lm_head!).
                let hist_h = if t == 1 {
                    prev_h.clone()
                } else {
                    let before_last = hidden_h_final.slice(&[0, 0], &[(t - 1) as i64, d])?;
                    MxArray::concatenate(prev_h, &before_last, 0)?
                };
                forward_mtp_kv_only(&self.weights, chunk_ids, &hist_h, &mut lane.mtp_state)?;
            } else if t >= 2 {
                // First chunk from position 0: pair h[0..t-1] with chunk_ids[1..t] (KV-only!).
                let before_last = hidden_h_final.slice(&[0, 0], &[(t - 1) as i64, d])?;
                forward_mtp_kv_only(
                    &self.weights,
                    &chunk_ids[1..],
                    &before_last,
                    &mut lane.mtp_state,
                )?;
            }

            // Detach the 1-row seed slice from the `[T, D]` (`T <= 2048`, 12–16 MiB)
            // chunk hidden buffer so `hidden_h_final` is freed immediately after this chunk.
            let h_last = hidden_h_final
                .slice(&[(t - 1) as i64, 0], &[t as i64, d])?
                .deep_copy()?;
            lane.seed_hidden = Some(h_last);
            lane.frontier = new_frontier;
            Ok(())
        })();
        self.seq_mtp.insert(seq_id, lane);
        res
    }

    // -----------------------------------------------------------------------
    // Batched decode & scheduled MTP verify/commit
    // -----------------------------------------------------------------------

    /// Execute one batched paged decode step (`K = 1`) across ALL `rows` in ONE
    /// fused Metal forward pass.
    /// - `LmHeadMode::LogitsF32` -> `[B, 1, vocab]` Float32 logits.
    /// - `LmHeadMode::GreedyArgmax` -> `[B]` Int32 argmax token IDs (zero logits DRAM write!).
    fn run_batched_decode_step_with_mode(
        &mut self,
        rows: &[(SeqId, u32)],
        mode: LmHeadMode,
    ) -> Result<MxArray> {
        self.last_prefill_slice_synced = false;
        if rows.is_empty() {
            return Err(Error::from_reason(
                "nemochonk run_batched_decode_step: empty batch",
            ));
        }
        let b = rows.len();
        // Verify every lane has a live GDP state BEFORE mutating paged adapter
        // reservations so a missing state never advances earlier lanes.
        for &(seq_id, _) in rows {
            if !self.seq_recurrent.contains_key(&seq_id) {
                return Err(Error::from_reason(format!(
                    "nemochonk batched decode: missing GDP recurrent state for seq {seq_id}"
                )));
            }
        }

        // Atomically validate uniqueness, check pool capacity for the entire wave,
        // and record every lane's token (rolling back recorded lanes on failure).
        let planned_rows = {
            let _gov_scope = self.ensure_governor_scope();
            self.paged_adapter
                .as_mut()
                .ok_or_else(|| {
                    Error::from_reason("nemochonk: paged adapter unavailable in batched decode")
                })?
                .record_tokens_batched(rows)
                .map_err(Error::from_reason)?
        };

        let mut seq_ids: Vec<SeqId> = Vec::with_capacity(b);
        let mut start_positions: Vec<usize> = Vec::with_capacity(b);
        let mut tok_storage: Vec<[u32; 1]> = Vec::with_capacity(b);
        // Clone lightweight handle-backed pre-step GDP states so `self.seq_recurrent`
        // stays untouched unless the batched forward pass succeeds.
        let mut scratch_states: Vec<NemoChonkRecurrentState> = Vec::with_capacity(b);
        for (&(seq_id, start_pos), &(_, tok)) in planned_rows.iter().zip(rows.iter()) {
            let st = self.seq_recurrent.get(&seq_id).ok_or_else(|| {
                Error::from_reason(format!(
                    "nemochonk batched decode: missing GDP recurrent state for seq {seq_id}"
                ))
            })?;
            seq_ids.push(seq_id);
            start_positions.push(start_pos as usize);
            tok_storage.push([tok]);
            scratch_states.push(st.clone());
        }

        let saved_pool_writes = self
            .paged_adapter
            .as_ref()
            .map(PagedKVCacheAdapter::snapshot_pending_pool_writes);
        let tok_slices: Vec<&[u32]> = tok_storage.iter().map(|t| t.as_slice()).collect();
        let forward_res: Result<MxArray> = {
            let mut state_refs: Vec<&mut NemoChonkRecurrentState> =
                scratch_states.iter_mut().collect();
            let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("nemochonk: paged adapter unavailable in batched decode")
            })?;
            match mode {
                LmHeadMode::LogitsF32 => forward_decode_paged_batched_cached(
                    &self.weights,
                    &tok_slices,
                    &seq_ids,
                    &start_positions,
                    adapter,
                    &mut state_refs,
                    false,
                    Some(&mut self.block_table_cache),
                )
                .map(|o| o.logits_f32),
                LmHeadMode::GreedyArgmax => forward_decode_paged_batched_greedy_cached(
                    &self.weights,
                    &tok_slices,
                    &seq_ids,
                    &start_positions,
                    adapter,
                    &mut state_refs,
                    false,
                    Some(&mut self.block_table_cache),
                )
                .and_then(|o| o.token_ids_i32.reshape(&[b as i64])),
            }
        };

        if let Err(err) = forward_res {
            // Drain any in-flight GPU work, restore pre-step pool write handles so
            // failed/abandoned lazy writes never outlive rolled-back slots, and
            // unwind every recorded lane in reverse order.
            crate::array::synchronize();
            if let Some(adapter) = self.paged_adapter.as_mut() {
                if let Some(saved) = saved_pool_writes {
                    adapter.restore_pending_pool_writes(saved);
                }
                for &seq_id in seq_ids.iter().rev() {
                    let _ = adapter.rollback_last_tokens_for(seq_id, 1);
                }
            }
            return Err(err);
        }

        // Check if any lane in the batch crosses a rolling decode checkpoint boundary.
        // Evaluate ALL eligible rolling checkpoint states + pending pool writes BEFORE
        // mutating `seq_recurrent`, `seq_boundary_candidate`, or `states` so a GPU
        // command failure rolls back the entire decode wave cleanly instead of being
        // swallowed or leaving partial state installed.
        let mut rolling_due: Vec<(usize, SeqId, usize, Vec<u32>)> = Vec::new();
        for (idx, (&seq_id, st)) in seq_ids.iter().zip(scratch_states.iter()).enumerate() {
            let new_len = start_positions[idx] + 1;
            if new_len.is_multiple_of(BLOCK_ROWS)
                && self
                    .seq_published_rows
                    .get(&seq_id)
                    .is_none_or(|&prev| new_len > prev)
                && let Some(tokens) = self.rolling_decode_checkpoint_tokens(seq_id, new_len, st)
            {
                rolling_due.push((idx, seq_id, new_len, tokens));
            }
        }

        if !rolling_due.is_empty() {
            let mut eval_refs: Vec<MxArray> = Vec::new();
            for &(idx, _, _, _) in &rolling_due {
                for l in &scratch_states[idx].layers {
                    eval_refs.push(l.rec_state.clone());
                    eval_refs.push(l.conv_state.clone());
                }
            }
            if let Some(adapter) = self.paged_adapter.as_ref() {
                eval_refs.extend(adapter.pending_pool_write_arrays_for_eval());
            }
            if let Err(err) = self.eval_rolling_checkpoint_arrays(&eval_refs) {
                crate::array::synchronize();
                if let Some(adapter) = self.paged_adapter.as_mut() {
                    if let Some(saved) = saved_pool_writes {
                        adapter.restore_pending_pool_writes(saved);
                    }
                    for &seq_id in seq_ids.iter().rev() {
                        let _ = adapter.rollback_last_tokens_for(seq_id, 1);
                    }
                }
                return Err(err);
            }
            if let Some(adapter) = self.paged_adapter.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
            for (idx, seq_id, new_len, tokens) in rolling_due {
                let salt = self.seq_cache_salts.get(&seq_id).copied().unwrap_or(0);
                self.publish_prefix_state_at(
                    seq_id,
                    &tokens,
                    salt,
                    new_len,
                    &scratch_states[idx],
                    StateClass::Checkpoint,
                    false,
                    false,
                    true,
                );
            }
        }

        // Commit updated states into `seq_recurrent` and record lazy 32-token
        // boundary candidates (zero eval / zero GPU sync).
        for (idx, (&seq_id, st)) in seq_ids.iter().zip(scratch_states).enumerate() {
            let new_len = start_positions[idx] + 1;
            if new_len.is_multiple_of(BLOCK_ROWS)
                && self
                    .seq_published_rows
                    .get(&seq_id)
                    .is_none_or(|&prev| new_len > prev)
            {
                self.seq_boundary_candidate
                    .insert(seq_id, (new_len, st.clone()));
            }
            self.seq_recurrent.insert(seq_id, st);
        }

        forward_res
    }

    #[inline]
    fn effective_rolling_checkpoint_stride(&self) -> usize {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(stride) = self.force_rolling_checkpoint_stride {
            return stride;
        }
        ROLLING_CHECKPOINT_STRIDE
    }

    fn rolling_decode_checkpoint_tokens(
        &self,
        seq_id: SeqId,
        row: usize,
        state: &NemoChonkRecurrentState,
    ) -> Option<Vec<u32>> {
        if row < BLOCK_ROWS
            || !row.is_multiple_of(BLOCK_ROWS)
            || state.seq_len != row
            || !self.seq_reuse_cache.get(&seq_id).copied().unwrap_or(false)
        {
            return None;
        }
        let stride = self.effective_rolling_checkpoint_stride();
        let prompt_len = self.seq_prompt_lens.get(&seq_id).copied().unwrap_or(0);
        let last_pub = self.seq_published_rows.get(&seq_id).copied().unwrap_or(0);
        if row.saturating_sub(prompt_len) < stride || row.saturating_sub(last_pub) < stride {
            return None;
        }
        let tokens = self
            .paged_adapter
            .as_ref()
            .and_then(|a| a.request_tokens_for(seq_id))?;
        if tokens.len() < row {
            return None;
        }
        Some(tokens[..row].to_vec())
    }

    fn eval_rolling_checkpoint_arrays(&mut self, eval_refs: &[MxArray]) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(reason) = self.fail_next_rolling_checkpoint_eval.take() {
            return Err(Error::from_reason(reason));
        }
        let ref_slice: Vec<&MxArray> = eval_refs.iter().collect();
        MxArray::eval_arrays_with_context(&ref_slice, "nemochonk_rolling_decode_checkpoint")?;
        synchronize_stream_checked(
            Stream::default(crate::accelerator::default_stream_device()),
            "nemochonk_rolling_decode_checkpoint",
        )
    }

    /// Execute one batched paged decode step (`K = 1`) returning `[B, 1, vocab]` Float32 logits.
    fn run_batched_decode_step(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.run_batched_decode_step_with_mode(rows, LmHeadMode::LogitsF32)
    }

    /// Execute one pure-greedy batched paged decode step (`K = 1`) returning `[B]` Int32
    /// argmax token IDs directly via 2-stage GPU `lm_head_argmax`.
    fn run_batched_decode_step_greedy(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.run_batched_decode_step_with_mode(rows, LmHeadMode::GreedyArgmax)
    }

    /// Build a zero-sync device-resident MTP proposal (`device_draft_ids: Some([L] Int32)`
    /// plus `device_draft_sparse: Some(DeviceSparseRows)` on sampled lanes) for `seq_id`
    /// starting from `anchor`, delegating to [`propose_mtp_batch_lazy`] so solo and
    /// multi-lane waves share the exact same MXFP8 + top-16 sparse GPU code path.
    ///
    /// Does NOT synchronize or read back to CPU before verify: `HybridSchedulerState`
    /// feeds `device_draft_ids` straight into `run_scheduled_verify_device` so draft +
    /// verify run in ONE GPU command stream with ONE CPU sync per cycle (and when
    /// penalties / thinking cuts disable device verify, the scheduler batches all lanes'
    /// `device_draft_ids` into a single eval automatically).
    fn propose_scheduled_mtp_lane(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn Rng,
    ) -> Result<DsparkProposal> {
        let depth = max_drafts.min(MAX_MTP_DEPTH);
        if depth == 0 {
            return Ok(DsparkProposal {
                draft_ids: Vec::new(),
                device_draft_ids: None,
                device_draft_sparse: None,
                draft_dists: Vec::new(),
                draft_sparse_dists: Vec::new(),
                keep_probabilities: None,
            });
        }
        let lane = self.seq_mtp.get(&seq_id).ok_or_else(|| {
            Error::from_reason(format!(
                "nemochonk propose_scheduled: no MTP lane for seq {seq_id}"
            ))
        })?;
        let seed_hidden = lane.seed_hidden.as_ref().ok_or_else(|| {
            Error::from_reason(format!(
                "nemochonk propose_scheduled: seq {seq_id} has no seed hidden"
            ))
        })?;
        let mut batch = [MtpBatchProposalLane {
            anchor,
            seed_hidden,
            state: &lane.mtp_state,
            max_drafts: depth,
            sampling_config: params.sampling_config.unwrap_or_default(),
            rng,
        }];
        propose_mtp_batch_lazy(&self.weights, &mut batch)?
            .into_iter()
            .next()
            .ok_or_else(|| Error::from_reason("nemochonk propose_scheduled: empty proposal batch"))
    }

    /// Zero-sync batched multi-lane scheduled MTP proposal via [`propose_mtp_batch_lazy`]:
    /// validates each lane independently BEFORE batching so an invalid lane (missing
    /// `seq_mtp` or `seed_hidden`) fails only its own slot and never poisons healthy
    /// sibling lanes, then runs ONE batched MXFP8 + top-16 sparse GPU graph across all
    /// valid lanes with ZERO mid-cycle CPU sync.
    fn propose_scheduled_mtp_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        let n = requests.len();
        if n == 0 {
            return Vec::new();
        }
        let mut results: Vec<Option<Result<DsparkProposal>>> = (0..n).map(|_| None).collect();
        let mut valid_indices: Vec<usize> = Vec::with_capacity(n);
        let mut valid_lanes: Vec<MtpBatchProposalLane<'_>> = Vec::with_capacity(n);
        let weights = &self.weights;
        let seq_mtp = &self.seq_mtp;

        for (idx, req) in requests.iter_mut().enumerate() {
            let depth = req.max_drafts.min(MAX_MTP_DEPTH);
            if depth == 0 {
                results[idx] = Some(Ok(DsparkProposal {
                    draft_ids: Vec::new(),
                    device_draft_ids: None,
                    device_draft_sparse: None,
                    draft_dists: Vec::new(),
                    draft_sparse_dists: Vec::new(),
                    keep_probabilities: None,
                }));
                continue;
            }
            let Some(lane) = seq_mtp.get(&req.seq_id) else {
                results[idx] = Some(Err(Error::from_reason(format!(
                    "nemochonk propose_scheduled: no MTP lane for seq {}",
                    req.seq_id
                ))));
                continue;
            };
            let Some(seed_hidden) = lane.seed_hidden.as_ref() else {
                results[idx] = Some(Err(Error::from_reason(format!(
                    "nemochonk propose_scheduled: seq {} has no seed hidden",
                    req.seq_id
                ))));
                continue;
            };
            valid_indices.push(idx);
            valid_lanes.push(MtpBatchProposalLane {
                anchor: req.anchor,
                seed_hidden,
                state: &lane.mtp_state,
                max_drafts: depth,
                sampling_config: req.params.sampling_config.unwrap_or_default(),
                rng: req.rng,
            });
        }

        if !valid_lanes.is_empty() {
            match propose_mtp_batch_lazy(weights, &mut valid_lanes) {
                Ok(proposals) => {
                    let mut prop_iter = proposals.into_iter();
                    for idx in valid_indices {
                        results[idx] = Some(prop_iter.next().ok_or_else(|| {
                            Error::from_reason(
                                "nemochonk propose_scheduled_batch: proposal count mismatch",
                            )
                        }));
                    }
                }
                Err(err) => {
                    for idx in valid_indices {
                        results[idx] = Some(Err(Error::from_reason(err.reason.clone())));
                    }
                }
            }
        }

        results
            .into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| {
                    Err(Error::from_reason(
                        "nemochonk propose_scheduled_batch: missing proposal result",
                    ))
                })
            })
            .collect()
    }

    /// Execute one scheduled verify wave over mixed AR (`K=1`) and MTP (`K>1`)
    /// rows, optionally consuming device-resident draft IDs (`device_draft_ids[i]`:
    /// `Some(&[K-1] Int32)`) and optionally emitting `[total_rows]` Int32 argmax IDs
    /// directly (`greedy_argmax = true`) instead of `[total_rows, 1, vocab]` Float32 logits.
    ///
    /// - Buckets by uniform width `K` (`save_tape = (K > 1)` -> deferred-fold GDP tape
    ///   for `K > 1`, zero tape allocation + `v_splits = 4` decode for `K == 1`).
    /// - Device lanes book `u32::MAX` placeholder KV records that
    ///   [`Self::patch_scheduled_verify_tokens_impl`] overwrites after the single verify sync.
    fn run_scheduled_verify_wave_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.last_prefill_slice_synced = false;
        if rows.is_empty() {
            return Err(Error::from_reason(
                "nemochonk run_scheduled_verify: empty rows",
            ));
        }
        if device_draft_ids.len() != rows.len() {
            return Err(Error::from_reason(format!(
                "nemochonk run_scheduled_verify: device_draft_ids len {} != rows len {}",
                device_draft_ids.len(),
                rows.len()
            )));
        }
        if !self.pending_verify.is_empty() || self.pending_solo_verify.is_some() {
            return Err(Error::from_reason(
                "nemochonk run_scheduled_verify: previous verify wave still open",
            ));
        }

        // Validate every row before mutating adapter state.
        let mut seen = HashSet::with_capacity(rows.len());
        {
            let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                Error::from_reason("nemochonk: paged adapter unavailable in verify wave")
            })?;
            for (r, dev_ids) in rows.iter().zip(device_draft_ids) {
                if !seen.insert(r.seq_id) {
                    return Err(Error::from_reason(format!(
                        "nemochonk verify wave: duplicate seq_id {}",
                        r.seq_id
                    )));
                }
                if r.tokens.is_empty() || r.tokens.len() > MAX_VERIFY_WIDTH {
                    return Err(Error::from_reason(format!(
                        "nemochonk verify wave: invalid token count {} for seq {}",
                        r.tokens.len(),
                        r.seq_id
                    )));
                }
                if let Some(dev_ids) = dev_ids
                    && (dev_ids.ndim()? != 1 || dev_ids.shape_at(0)? + 1 != r.tokens.len() as i64)
                {
                    return Err(Error::from_reason(format!(
                        "nemochonk verify wave: device_draft_ids shape {:?} incompatible with row width {} for seq {}",
                        dev_ids.shape()?.as_ref(),
                        r.tokens.len(),
                        r.seq_id
                    )));
                }
                let live_len = adapter.current_token_count_for(r.seq_id).ok_or_else(|| {
                    Error::from_reason(format!(
                        "nemochonk verify wave: seq {} not active on adapter",
                        r.seq_id
                    ))
                })?;
                if live_len != r.first_position {
                    return Err(Error::from_reason(format!(
                        "nemochonk verify wave: seq {} frontier {live_len} != row first_position {}",
                        r.seq_id, r.first_position
                    )));
                }
                if !self.seq_recurrent.contains_key(&r.seq_id) {
                    return Err(Error::from_reason(format!(
                        "nemochonk verify wave: missing GDP state for seq {}",
                        r.seq_id
                    )));
                }
            }
            // Check pool capacity for the entire verify wave upfront before
            // mutating any lane or launching earlier buckets on GPU.
            let wave: Vec<(SeqId, u32)> = rows
                .iter()
                .map(|r| (r.seq_id, r.tokens.len() as u32))
                .collect();
            adapter
                .check_wave_fits(&wave)
                .map_err(|e| Error::from_reason(format!("nemochonk verify wave: {e}")))?;
        }

        // Bucket row indices by verify width `K`.
        // Fast-path when all lanes share the same width (the common MTP steady state):
        // skips BTreeMap allocation, per-lane head_output slicing/transpose, and the
        // final `[B*K, 1, V]` logits concatenate_many GPU copy.
        let first_k = rows[0].tokens.len();
        let single_bucket = rows.iter().all(|r| r.tokens.len() == first_k);
        let bucket_list: Vec<(usize, Vec<usize>)> = if single_bucket {
            vec![(first_k, (0..rows.len()).collect())]
        } else {
            let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (idx, r) in rows.iter().enumerate() {
                buckets.entry(r.tokens.len()).or_default().push(idx);
            }
            buckets.into_iter().collect()
        };

        let mut outputs: Vec<Option<MxArray>> = if single_bucket {
            Vec::new()
        } else {
            (0..rows.len()).map(|_| None).collect()
        };
        let mut recorded_in_wave: Vec<(SeqId, u32)> = Vec::with_capacity(rows.len());
        let mut gpu_work_launched = false;
        let saved_pool_writes = self
            .paged_adapter
            .as_ref()
            .map(PagedKVCacheAdapter::snapshot_pending_pool_writes);
        let lm_head_mode = if greedy_argmax {
            LmHeadMode::GreedyArgmax
        } else {
            LmHeadMode::LogitsF32
        };

        let wave_res = (|| -> Result<MxArray> {
            enum TokPiece<'a> {
                HostRange(i64, i64),
                Dev(&'a MxArray),
            }
            let placeholders = [u32::MAX; MAX_VERIFY_WIDTH];

            for (k_steps, indices) in &bucket_list {
                let k_steps = *k_steps;
                let b = indices.len();
                let k_i64 = k_steps as i64;
                let save_tape = k_steps > 1;
                let mut seq_ids: Vec<SeqId> = Vec::with_capacity(b);
                let mut start_positions: Vec<usize> = Vec::with_capacity(b);
                let mut lane_needs_patch: Vec<bool> = Vec::with_capacity(b);
                // Batch all host-side token IDs (per-lane anchors + any full host rows)
                // into ONE `MxArray::from_int32` upload and at most ONE `concatenate_many`.
                let mut host_i32: Vec<i32> = Vec::with_capacity(b * k_steps);
                let mut pieces: Vec<TokPiece<'_>> = Vec::with_capacity(b * 2);
                // Clone lightweight handle-backed pre-verify GDP states so
                // `self.seq_recurrent` stays untouched until `commit_scheduled_verify`.
                let mut scratch_states: Vec<NemoChonkRecurrentState> = Vec::with_capacity(b);

                {
                    let _gov_scope = self.ensure_governor_scope();
                    let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("nemochonk: paged adapter unavailable in verify bucket")
                    })?;
                    for &orig_idx in indices {
                        let r = &rows[orig_idx];
                        let dev_ids = device_draft_ids[orig_idx];
                        let needs_patch = dev_ids.is_some();
                        if needs_patch {
                            adapter
                                .record_tokens_for(r.seq_id, &placeholders[..k_steps])
                                .map_err(Error::from_reason)?;
                        } else {
                            adapter
                                .record_tokens_for(r.seq_id, &r.tokens)
                                .map_err(Error::from_reason)?;
                        }
                        recorded_in_wave.push((r.seq_id, k_steps as u32));
                        seq_ids.push(r.seq_id);
                        start_positions.push(r.first_position as usize);
                        lane_needs_patch.push(needs_patch);

                        if let Some(dev_ids) = dev_ids {
                            let start = host_i32.len() as i64;
                            host_i32.push(r.tokens[0] as i32);
                            let end = start + 1;
                            if let Some(TokPiece::HostRange(_, prev_end)) = pieces.last_mut() {
                                *prev_end = end;
                            } else {
                                pieces.push(TokPiece::HostRange(start, end));
                            }
                            if dev_ids.shape_at(0)? > 0 {
                                pieces.push(TokPiece::Dev(dev_ids));
                            }
                        } else {
                            let start = host_i32.len() as i64;
                            host_i32.extend(r.tokens.iter().map(|&t| t as i32));
                            let end = host_i32.len() as i64;
                            if let Some(TokPiece::HostRange(_, prev_end)) = pieces.last_mut() {
                                *prev_end = end;
                            } else {
                                pieces.push(TokPiece::HostRange(start, end));
                            }
                        }
                    }
                }
                for &seq_id in &seq_ids {
                    let st = self.seq_recurrent.get(&seq_id).ok_or_else(|| {
                        Error::from_reason(format!(
                            "nemochonk verify bucket: missing GDP state for seq {seq_id}"
                        ))
                    })?;
                    scratch_states.push(st.clone());
                }

                let host_arr = MxArray::from_int32(&host_i32, &[host_i32.len() as i64])?;
                let bucket_toks_flat = if pieces.len() == 1 {
                    host_arr
                } else {
                    let mut concat_parts: Vec<MxArray> = Vec::with_capacity(pieces.len());
                    for piece in pieces {
                        match piece {
                            TokPiece::HostRange(s, e) => {
                                concat_parts.push(host_arr.slice_axis(0, s, e)?);
                            }
                            TokPiece::Dev(dev) => concat_parts.push(dev.clone()),
                        }
                    }
                    let refs: Vec<&MxArray> = concat_parts.iter().collect();
                    MxArray::concatenate_many(refs, Some(0))?
                };

                let out = {
                    let mut state_refs: Vec<&mut NemoChonkRecurrentState> =
                        scratch_states.iter_mut().collect();
                    let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("nemochonk: paged adapter unavailable in verify bucket")
                    })?;
                    gpu_work_launched = true;
                    forward_decode_paged_batched_device_cached(
                        &self.weights,
                        &bucket_toks_flat,
                        b,
                        k_steps,
                        &seq_ids,
                        &start_positions,
                        adapter,
                        &mut state_refs,
                        save_tape,
                        lm_head_mode,
                        Some(&mut self.block_table_cache),
                    )?
                };

                let tape_opt = if save_tape {
                    Some(Arc::new(out.gdp_tape.ok_or_else(|| {
                        Error::from_reason("nemochonk verify wave: forward returned no GDP tape")
                    })?))
                } else {
                    None
                };
                let mut post_states_iter = scratch_states.into_iter();
                let d_i64 = self.weights.config.dim as i64;

                for (lane_idx, &orig_idx) in indices.iter().enumerate() {
                    let r = &rows[orig_idx];
                    let li = lane_idx as i64;
                    if !single_bucket {
                        let lane_out = if greedy_argmax {
                            if b == 1 {
                                out.head_output.reshape(&[k_i64])?
                            } else {
                                out.head_output
                                    .slice_axis(0, li, li + 1)?
                                    .reshape(&[k_i64])?
                            }
                        } else {
                            // [1, K, V] -> transpose [1, 0, 2] -> [K, 1, V]
                            out.head_output
                                .slice_axis(0, li, li + 1)?
                                .transpose(Some(&[1, 0, 2]))?
                        };
                        outputs[orig_idx] = Some(lane_out);
                    }

                    // [1, K, D] -> [K, D]
                    let lane_hidden = if b == 1 {
                        out.hidden_h_final.reshape(&[k_i64, d_i64])?
                    } else {
                        out.hidden_h_final
                            .slice(&[li, 0, 0], &[li + 1, k_i64, d_i64])?
                            .squeeze(Some(&[0]))?
                    };

                    let gdp = match tape_opt.as_ref() {
                        Some(tape) => PendingVerifyGdp::Deferred {
                            tape: Arc::clone(tape),
                            lane: lane_idx,
                        },
                        None => {
                            let post_st = post_states_iter.next().ok_or_else(|| {
                                Error::from_reason(
                                    "nemochonk verify wave: missing K=1 post-step GDP state",
                                )
                            })?;
                            PendingVerifyGdp::SingleStep(post_st)
                        }
                    };

                    self.pending_verify.insert(
                        r.seq_id,
                        PendingVerifyLane {
                            first_position: r.first_position,
                            tokens: r.tokens.clone(),
                            needs_patch: lane_needs_patch[lane_idx],
                            speculative: r.speculative,
                            gdp,
                            verify_hiddens: lane_hidden,
                        },
                    );
                }

                if single_bucket {
                    // `indices == 0..b` and `out.head_output` is already contiguous
                    // `[B, K]` (greedy) or `[B, K, V]` (logits), whose row-major layout
                    // is bit-identical to `[B*K]` or `[B*K, 1, V]`: zero-copy reshape!
                    let total_rows = (b * k_steps) as i64;
                    return if greedy_argmax {
                        out.head_output.reshape(&[total_rows])
                    } else {
                        let v_i64 = out.head_output.shape_at(2)?;
                        out.head_output.reshape(&[total_rows, 1, v_i64])
                    };
                }
            }

            let collected: Vec<MxArray> = outputs
                .into_iter()
                .map(|o| {
                    o.ok_or_else(|| Error::from_reason("nemochonk verify wave lost a lane output"))
                })
                .collect::<Result<Vec<_>>>()?;
            if collected.len() == 1 {
                collected
                    .into_iter()
                    .next()
                    .ok_or_else(|| Error::from_reason("nemochonk verify wave missing lone output"))
            } else {
                let refs: Vec<&MxArray> = collected.iter().collect();
                MxArray::concatenate_many(refs, Some(0))
            }
        })();

        if wave_res.is_err() {
            // Only drain GPU when at least one bucket actually launched GPU work;
            // restore pre-wave pending pool write handles before rolling back slots
            // so abandoned lazy writes cannot outlive recycled KV pages.
            if gpu_work_launched {
                crate::array::synchronize();
            }
            if let Some(adapter) = self.paged_adapter.as_mut() {
                if let Some(saved) = saved_pool_writes {
                    adapter.restore_pending_pool_writes(saved);
                }
                for (seq_id, count) in recorded_in_wave.into_iter().rev() {
                    let _ = adapter.rollback_last_tokens_for(seq_id, count);
                }
            }
            self.pending_verify.clear();
            self.pending_verify_pool_snapshot = None;
        } else {
            self.pending_verify_pool_snapshot = saved_pool_writes;
        }
        wave_res
    }

    /// Execute one scheduled verify wave over host-token rows returning `[total_rows, 1, vocab]` F32.
    fn run_scheduled_verify_wave(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        let no_dev = vec![None; rows.len()];
        self.run_scheduled_verify_wave_device(rows, &no_dev, false)
    }

    /// Patch placeholder verify token records for `seq_id` (both in `PagedKVCacheAdapter`
    /// and in `self.pending_verify[seq_id].tokens`) with real host token IDs after the
    /// single verify sync and before [`Self::commit_scheduled_verify_wave`].
    fn patch_scheduled_verify_tokens_impl(&mut self, seq_id: SeqId, tokens: &[u32]) -> Result<()> {
        let pending = self.pending_verify.get_mut(&seq_id).ok_or_else(|| {
            Error::from_reason(format!(
                "nemochonk patch_scheduled_verify_tokens: no open verify for seq {seq_id}"
            ))
        })?;
        if !pending.needs_patch {
            return Ok(());
        }
        if tokens.len() != pending.tokens.len() {
            return Err(Error::from_reason(format!(
                "nemochonk patch_scheduled_verify_tokens: seq {seq_id} len {} != expected {}",
                tokens.len(),
                pending.tokens.len()
            )));
        }
        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
            Error::from_reason("nemochonk patch_scheduled_verify_tokens: paged adapter unavailable")
        })?;
        let prev_active = adapter.active_seq_id();
        let patch_res = adapter
            .activate_request(seq_id)
            .and_then(|()| adapter.patch_last_recorded_tokens(tokens));
        if let Some(prev) = prev_active
            && prev != seq_id
        {
            let _ = adapter.activate_request(prev);
        }
        patch_res.map_err(Error::from_reason)?;
        pending.tokens = tokens.to_vec();
        pending.needs_patch = false;
        Ok(())
    }

    /// Commit accepted verify rows in O(1) via batched
    /// [`NemoChonkGdpDeferredTape::commit_lanes_batch`] (1 Metal dispatch per GDP layer across
    /// all lanes sharing a verify tape, or direct `SingleStep` move for `K == 1`), roll back
    /// rejected KV slots on the paged adapter, and advance speculative lanes'
    /// `NemoChonkMtpState` via a single batched [`forward_mtp_kv_only_batched`] pass when
    /// `>= 2` speculative lanes commit together.
    ///
    /// All fallible validation, GDP state derivation, boundary snapshot derivation, and MTP
    /// KV-only state updates run on scratch copies BEFORE mutating `paged_adapter`,
    /// `seq_recurrent`, `seq_boundary_candidate`, or `seq_mtp`. On any failure before KV
    /// reconciliation, all `verify_len` speculative KV slots are rolled back so KV and
    /// recurrent state never diverge (both stay at `pending.first_position` on error, or
    /// both advance atomically to `pending.first_position + c.keep` on success).
    fn commit_scheduled_verify_wave(
        &mut self,
        commits: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        struct NextMtpCommit {
            frontier: u32,
            seed_hidden: MxArray,
            mtp_state: NemoChonkMtpState,
        }

        struct ReadyCommit {
            next_rec: NemoChonkRecurrentState,
            next_boundary: Option<(usize, NemoChonkRecurrentState, bool)>,
            next_mtp: Option<NextMtpCommit>,
        }

        struct StagedCommitLane {
            seq_id: SeqId,
            verify_len: usize,
            keep: usize,
            expected_pre_commit_len: Option<u32>,
            kv_reconciled: bool,
            outcome: Result<Option<ReadyCommit>>,
        }

        struct PendingGdpMainCommit {
            commit_idx: usize,
            lane: usize,
            keep: usize,
            new_frontier: usize,
            boundary_row_if_eq: Option<usize>,
        }

        struct PendingGdpBoundaryCommit {
            commit_idx: usize,
            lane: usize,
            keep_at_block: usize,
            highest_block: usize,
        }

        struct PendingMtpUpdate {
            commit_idx: usize,
            seq_id: SeqId,
            tokens: Vec<u32>,
            prev_h: MxArray,
            prefix_h: Option<MxArray>,
            new_seed_hidden: MxArray,
            new_frontier: u32,
            scratch_mtp_state: NemoChonkMtpState,
        }

        type DeferredMainGroup = (
            usize,
            Arc<NemoChonkGdpDeferredTape>,
            Vec<PendingGdpMainCommit>,
        );
        type DeferredBoundaryGroup = (
            usize,
            Arc<NemoChonkGdpDeferredTape>,
            Vec<PendingGdpBoundaryCommit>,
        );

        let d_i64 = self.weights.config.dim as i64;
        let mut staged: Vec<StagedCommitLane> = Vec::with_capacity(commits.len());
        let mut pending_mtp: Vec<PendingMtpUpdate> = Vec::new();
        let mut deferred_main_groups: Vec<DeferredMainGroup> = Vec::new();
        let mut deferred_boundary_groups: Vec<DeferredBoundaryGroup> = Vec::new();

        // Phase 1A: validate ALL lanes and collect batched deferred GDP commits, boundary
        // snapshot commits, and MTP scratch inputs BEFORE mutating `paged_adapter`,
        // `seq_recurrent`, or `seq_mtp`.
        for (commit_idx, c) in commits.iter().enumerate() {
            let Some(pending) = self.pending_verify.remove(&c.seq_id) else {
                staged.push(StagedCommitLane {
                    seq_id: c.seq_id,
                    verify_len: 0,
                    keep: c.keep,
                    expected_pre_commit_len: None,
                    kv_reconciled: true,
                    outcome: Err(Error::from_reason(format!(
                        "nemochonk commit_scheduled_verify: no open verify for seq {}",
                        c.seq_id
                    ))),
                });
                continue;
            };
            let verify_len = pending.tokens.len();
            let expected_pre_commit_len = u32::try_from(verify_len)
                .ok()
                .and_then(|v| pending.first_position.checked_add(v));

            type StageResult = (
                Option<ReadyCommit>,
                Option<(Arc<NemoChonkGdpDeferredTape>, PendingGdpMainCommit)>,
                Option<(Arc<NemoChonkGdpDeferredTape>, PendingGdpBoundaryCommit)>,
                Option<PendingMtpUpdate>,
            );

            let stage_res = (|| -> Result<StageResult> {
                let expected_pre_commit_len = expected_pre_commit_len.ok_or_else(|| {
                    Error::from_reason(format!(
                        "nemochonk commit_scheduled_verify: frontier overflow for seq {}",
                        c.seq_id
                    ))
                })?;
                if c.keep > verify_len {
                    return Err(Error::from_reason(format!(
                        "nemochonk commit_scheduled_verify: keep {} > verify_len {verify_len}",
                        c.keep
                    )));
                }
                if c.keep > 0 && pending.needs_patch {
                    return Err(Error::from_reason(format!(
                        "nemochonk commit_scheduled_verify: seq {} has unpatched device verify placeholders",
                        c.seq_id
                    )));
                }
                {
                    let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                        Error::from_reason("nemochonk commit: paged adapter unavailable")
                    })?;
                    let live_len = adapter.current_token_count_for(c.seq_id);
                    if live_len != Some(expected_pre_commit_len) {
                        return Err(Error::from_reason(format!(
                            "nemochonk commit: seq {} KV len {:?} != expected {expected_pre_commit_len}",
                            c.seq_id, live_len
                        )));
                    }
                }

                if c.keep == 0 {
                    return Ok((None, None, None, None));
                }

                let new_frontier = pending.first_position as usize + c.keep;
                let base_rec = self.seq_recurrent.get(&c.seq_id).ok_or_else(|| {
                    Error::from_reason(format!(
                        "nemochonk commit: missing GDP state for seq {}",
                        c.seq_id
                    ))
                })?;

                // Derive any 32-token block boundary snapshot crossed inside this commit
                // directly from the tape in O(1) (zero recomputation, zero CPU sync).
                let first_pos = pending.first_position as usize;
                let highest_block = (new_frontier / BLOCK_ROWS) * BLOCK_ROWS;
                let needs_boundary = highest_block > first_pos
                    && highest_block <= new_frontier
                    && self
                        .seq_published_rows
                        .get(&c.seq_id)
                        .is_none_or(|&prev| highest_block > prev);

                let (ready_immediate, deferred_main, deferred_boundary) = match &pending.gdp {
                    PendingVerifyGdp::SingleStep(post_state) => {
                        let next_rec = post_state.clone();
                        let next_boundary = if needs_boundary && highest_block - first_pos == c.keep
                        {
                            Some((highest_block, next_rec.clone(), false))
                        } else {
                            None
                        };
                        (
                            Some(ReadyCommit {
                                next_rec,
                                next_boundary,
                                next_mtp: None,
                            }),
                            None,
                            None,
                        )
                    }
                    PendingVerifyGdp::Deferred { tape, lane } => {
                        if tape.layers.len() != base_rec.layers.len() {
                            return Err(Error::from_reason(format!(
                                "NemoChonkGdpDeferredTape::commit_lanes_batch: tape layer count {} != state {}",
                                tape.layers.len(),
                                base_rec.layers.len()
                            )));
                        }
                        let (boundary_row_if_eq, boundary_commit) = if needs_boundary {
                            let keep_at_block = highest_block - first_pos;
                            if keep_at_block == c.keep {
                                (Some(highest_block), None)
                            } else {
                                (
                                    None,
                                    Some((
                                        Arc::clone(tape),
                                        PendingGdpBoundaryCommit {
                                            commit_idx,
                                            lane: *lane,
                                            keep_at_block,
                                            highest_block,
                                        },
                                    )),
                                )
                            }
                        } else {
                            (None, None)
                        };
                        (
                            None,
                            Some((
                                Arc::clone(tape),
                                PendingGdpMainCommit {
                                    commit_idx,
                                    lane: *lane,
                                    keep: c.keep,
                                    new_frontier,
                                    boundary_row_if_eq,
                                },
                            )),
                            boundary_commit,
                        )
                    }
                };

                // Prepare scratch MTP KV-only update inputs without mutating `self.seq_mtp`.
                let mtp_update = if pending.speculative
                    && let Some(lane) = self.seq_mtp.get(&c.seq_id)
                {
                    let prev_h = lane.seed_hidden.as_ref().ok_or_else(|| {
                        Error::from_reason(format!(
                            "nemochonk commit: seq {} MTP lane missing seed_hidden",
                            c.seq_id
                        ))
                    })?;
                    let prefix_h = if c.keep == 1 {
                        None
                    } else {
                        Some(
                            pending
                                .verify_hiddens
                                .slice(&[0, 0], &[(c.keep - 1) as i64, d_i64])?,
                        )
                    };
                    // `seed_hidden` is replaced every cycle and never persisted to
                    // RAM/SSD, so a zero-copy slice avoids `B` `IndependentCopy`
                    // launches per cycle.
                    let new_seed_hidden = pending
                        .verify_hiddens
                        .slice(&[(c.keep - 1) as i64, 0], &[c.keep as i64, d_i64])?;
                    let new_frontier_u32 = u32::try_from(new_frontier).map_err(|_| {
                        Error::from_reason(format!(
                            "nemochonk commit: seq {} frontier overflow",
                            c.seq_id
                        ))
                    })?;
                    Some(PendingMtpUpdate {
                        commit_idx,
                        seq_id: c.seq_id,
                        tokens: pending.tokens[..c.keep].to_vec(),
                        prev_h: prev_h.clone(),
                        prefix_h,
                        new_seed_hidden,
                        new_frontier: new_frontier_u32,
                        scratch_mtp_state: lane.mtp_state.clone(),
                    })
                } else {
                    None
                };

                Ok((
                    ready_immediate,
                    deferred_main,
                    deferred_boundary,
                    mtp_update,
                ))
            })();

            match stage_res {
                Ok((ready, deferred_main, deferred_boundary, mtp_upd)) => {
                    if let Some((tape, main_req)) = deferred_main {
                        let key = Arc::as_ptr(&tape) as usize;
                        if let Some((_, _, items)) =
                            deferred_main_groups.iter_mut().find(|(k, _, _)| *k == key)
                        {
                            items.push(main_req);
                        } else {
                            deferred_main_groups.push((key, tape, vec![main_req]));
                        }
                    }
                    if let Some((tape, bound_req)) = deferred_boundary {
                        let key = Arc::as_ptr(&tape) as usize;
                        if let Some((_, _, items)) = deferred_boundary_groups
                            .iter_mut()
                            .find(|(k, _, _)| *k == key)
                        {
                            items.push(bound_req);
                        } else {
                            deferred_boundary_groups.push((key, tape, vec![bound_req]));
                        }
                    }
                    if let Some(upd) = mtp_upd {
                        pending_mtp.push(upd);
                    }
                    staged.push(StagedCommitLane {
                        seq_id: c.seq_id,
                        verify_len,
                        keep: c.keep,
                        expected_pre_commit_len,
                        kv_reconciled: false,
                        outcome: Ok(ready),
                    });
                }
                Err(err) => {
                    staged.push(StagedCommitLane {
                        seq_id: c.seq_id,
                        verify_len,
                        keep: c.keep,
                        expected_pre_commit_len,
                        kv_reconciled: false,
                        outcome: Err(err),
                    });
                }
            }
        }

        // Phase 1A-2: execute batched deferred GDP replay commits grouped by shared verify tape
        // (ONE `gdp_replay_commit_lanes` Metal dispatch per GDP layer across all lanes sharing a
        // tape!). On a rare batched failure, retry per lane so one bad lane never poisons peers.
        for (_, tape, items) in deferred_main_groups {
            let reqs: Vec<(usize, usize, usize)> = items
                .iter()
                .map(|it| (it.lane, it.keep, it.new_frontier))
                .collect();
            match tape.commit_lanes_batch(&reqs) {
                Ok(states) => {
                    for (it, next_rec) in items.into_iter().zip(states) {
                        let next_boundary = it
                            .boundary_row_if_eq
                            .map(|row| (row, next_rec.clone(), false));
                        staged[it.commit_idx].outcome = Ok(Some(ReadyCommit {
                            next_rec,
                            next_boundary,
                            next_mtp: None,
                        }));
                    }
                }
                Err(_) => {
                    for it in items {
                        match tape.commit_lanes_batch(&[(it.lane, it.keep, it.new_frontier)]) {
                            Ok(mut states) => {
                                if let Some(next_rec) = states.pop() {
                                    let next_boundary = it
                                        .boundary_row_if_eq
                                        .map(|row| (row, next_rec.clone(), false));
                                    staged[it.commit_idx].outcome = Ok(Some(ReadyCommit {
                                        next_rec,
                                        next_boundary,
                                        next_mtp: None,
                                    }));
                                } else {
                                    staged[it.commit_idx].outcome = Err(Error::from_reason(
                                        "nemochonk commit: empty GDP lane replay result",
                                    ));
                                }
                            }
                            Err(err) => {
                                staged[it.commit_idx].outcome = Err(err);
                            }
                        }
                    }
                }
            }
        }

        for (_, tape, items) in deferred_boundary_groups {
            let live_items: Vec<PendingGdpBoundaryCommit> = items
                .into_iter()
                .filter(|it| matches!(staged[it.commit_idx].outcome, Ok(Some(_))))
                .collect();
            if live_items.is_empty() {
                continue;
            }
            let reqs: Vec<(usize, usize, usize)> = live_items
                .iter()
                .map(|it| (it.lane, it.keep_at_block, it.highest_block))
                .collect();
            match tape.commit_lanes_batch(&reqs) {
                Ok(snaps) => {
                    for (it, snap) in live_items.into_iter().zip(snaps) {
                        if let Ok(Some(ready)) = &mut staged[it.commit_idx].outcome {
                            ready.next_boundary = Some((it.highest_block, snap, true));
                        }
                    }
                }
                Err(_) => {
                    for it in live_items {
                        match tape.commit_lanes_batch(&[(
                            it.lane,
                            it.keep_at_block,
                            it.highest_block,
                        )]) {
                            Ok(mut snaps) => {
                                if let Some(snap) = snaps.pop() {
                                    if let Ok(Some(ready)) = &mut staged[it.commit_idx].outcome {
                                        ready.next_boundary = Some((it.highest_block, snap, true));
                                    }
                                } else {
                                    staged[it.commit_idx].outcome = Err(Error::from_reason(
                                        "nemochonk commit: empty GDP boundary snapshot result",
                                    ));
                                }
                            }
                            Err(err) => {
                                staged[it.commit_idx].outcome = Err(err);
                            }
                        }
                    }
                }
            }
        }

        pending_mtp.retain(|upd| matches!(staged[upd.commit_idx].outcome, Ok(Some(_))));

        // Phase 1B: advance all speculative lanes' 1-layer MTP caches in ONE batched
        // `forward_mtp_kv_only_batched_segments` pass when >= 2 lanes commit together
        // (flattening all `(prev_h, prefix_h?)` into ONE `concatenate_many` and batching
        // all `3 * B` `(K, V, K_idx)` slab writes into ONE `mlx_kv_store_rows` primitive).
        // On a rare batched failure, fall back per lane from the untouched `self.seq_mtp`
        // so a single bad lane never poisons peers.
        if pending_mtp.len() == 1 {
            if let Some(mut upd) = pending_mtp.into_iter().next() {
                let single_res = (|| -> Result<()> {
                    let h_owned;
                    let h_ref = match upd.prefix_h.as_ref() {
                        Some(pref) => {
                            h_owned = MxArray::concatenate(&upd.prev_h, pref, 0)?;
                            &h_owned
                        }
                        None => &upd.prev_h,
                    };
                    forward_mtp_kv_only(
                        &self.weights,
                        &upd.tokens,
                        h_ref,
                        &mut upd.scratch_mtp_state,
                    )
                })();
                match single_res {
                    Ok(()) => {
                        if let Ok(Some(ready)) = &mut staged[upd.commit_idx].outcome {
                            ready.next_mtp = Some(NextMtpCommit {
                                frontier: upd.new_frontier,
                                seed_hidden: upd.new_seed_hidden,
                                mtp_state: upd.scratch_mtp_state,
                            });
                        }
                    }
                    Err(err) => {
                        staged[upd.commit_idx].outcome = Err(err);
                    }
                }
            }
        } else if pending_mtp.len() >= 2 {
            let batched_res = {
                let mut tok_slices: Vec<&[u32]> = Vec::with_capacity(pending_mtp.len());
                let mut h_pairs: Vec<(&MxArray, Option<&MxArray>)> =
                    Vec::with_capacity(pending_mtp.len());
                let mut state_refs: Vec<&mut NemoChonkMtpState> =
                    Vec::with_capacity(pending_mtp.len());
                for upd in &mut pending_mtp {
                    tok_slices.push(upd.tokens.as_slice());
                    h_pairs.push((&upd.prev_h, upd.prefix_h.as_ref()));
                    state_refs.push(&mut upd.scratch_mtp_state);
                }
                forward_mtp_kv_only_batched_segments(
                    &self.weights,
                    &tok_slices,
                    &h_pairs,
                    &mut state_refs,
                )
            };
            match batched_res {
                Ok(()) => {
                    for upd in pending_mtp {
                        if let Ok(Some(ready)) = &mut staged[upd.commit_idx].outcome {
                            ready.next_mtp = Some(NextMtpCommit {
                                frontier: upd.new_frontier,
                                seed_hidden: upd.new_seed_hidden,
                                mtp_state: upd.scratch_mtp_state,
                            });
                        }
                    }
                }
                Err(_) => {
                    for upd in pending_mtp {
                        let retry_res = (|| -> Result<NextMtpCommit> {
                            let orig = self.seq_mtp.get(&upd.seq_id).ok_or_else(|| {
                                Error::from_reason(format!(
                                    "nemochonk commit: seq {} missing MTP lane during fallback",
                                    upd.seq_id
                                ))
                            })?;
                            let mut scratch = orig.mtp_state.clone();
                            let h_owned;
                            let h_ref = match upd.prefix_h.as_ref() {
                                Some(pref) => {
                                    h_owned = MxArray::concatenate(&upd.prev_h, pref, 0)?;
                                    &h_owned
                                }
                                None => &upd.prev_h,
                            };
                            forward_mtp_kv_only(&self.weights, &upd.tokens, h_ref, &mut scratch)?;
                            Ok(NextMtpCommit {
                                frontier: upd.new_frontier,
                                seed_hidden: upd.new_seed_hidden,
                                mtp_state: scratch,
                            })
                        })();
                        match retry_res {
                            Ok(next_mtp) => {
                                if let Ok(Some(ready)) = &mut staged[upd.commit_idx].outcome {
                                    ready.next_mtp = Some(next_mtp);
                                }
                            }
                            Err(err) => {
                                staged[upd.commit_idx].outcome = Err(err);
                            }
                        }
                    }
                }
            }
        }

        // Phase 1C: wave-level rolling decode checkpoint pre-check.
        // If ANY lane in this verify wave is due for a rolling checkpoint, evaluate
        // ALL due boundary snapshots, ALL staged lanes' accepted recurrent/MTP states
        // (including shared Phase-1B projections), and pending pool writes in a single
        // GPU eval BEFORE mutating any lane. On GPU eval failure, fail every staged
        // commit lane together so no peer commits potentially invalid shared state.
        let mut due_rolling_checkpoints: Vec<Option<Vec<u32>>> = vec![None; staged.len()];
        let mut any_rolling_due = false;
        for (idx, stage) in staged.iter().enumerate() {
            if let Ok(Some(ready)) = &stage.outcome
                && let Some((row, ref snap, _)) = ready.next_boundary
                && let Some(tokens) = self.rolling_decode_checkpoint_tokens(stage.seq_id, row, snap)
            {
                due_rolling_checkpoints[idx] = Some(tokens);
                any_rolling_due = true;
            }
        }

        let mut any_eval_failed = false;
        if any_rolling_due {
            let mut eval_refs: Vec<MxArray> = Vec::new();
            for (idx, stage) in staged.iter().enumerate() {
                if let Ok(Some(ready)) = &stage.outcome {
                    if due_rolling_checkpoints[idx].is_some()
                        && let Some((_, ref snap, _)) = ready.next_boundary
                    {
                        for l in &snap.layers {
                            eval_refs.push(l.rec_state.clone());
                            eval_refs.push(l.conv_state.clone());
                        }
                    }
                    for l in &ready.next_rec.layers {
                        eval_refs.push(l.rec_state.clone());
                        eval_refs.push(l.conv_state.clone());
                    }
                    if let Some(mtp) = &ready.next_mtp {
                        eval_refs.push(mtp.seed_hidden.clone());
                        let mut mtp_refs: Vec<&MxArray> =
                            Vec::with_capacity(mtp.mtp_state.dsa_caches.len() * 6);
                        for c in &mtp.mtp_state.dsa_caches {
                            c.collect_arrays_for_eval(&mut mtp_refs);
                        }
                        eval_refs.extend(mtp_refs.into_iter().cloned());
                    }
                }
            }
            if let Some(adapter) = self.paged_adapter.as_ref() {
                eval_refs.extend(adapter.pending_pool_write_arrays_for_eval());
            }
            if let Err(err) = self.eval_rolling_checkpoint_arrays(&eval_refs) {
                any_eval_failed = true;
                for (idx, stage) in staged.iter_mut().enumerate() {
                    due_rolling_checkpoints[idx] = None;
                    if matches!(stage.outcome, Ok(Some(_))) {
                        stage.outcome = Err(Error::from_reason(err.reason.clone()));
                    }
                }
            } else if let Some(adapter) = self.paged_adapter.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        } else {
            // Phase 1.5 (transactional async flush BEFORE mutating live state):
            // Flush ONLY parked 32-tok boundary snapshots and pending pool writes
            // non-blockingly when at least one lane is committing verified tokens.
            // Deliberately do NOT flush `ready.next_rec` / `ready.next_mtp` here:
            // keeping `ready.next_rec` lazy until after Phase 2 overwrites
            // `self.seq_recurrent` drops the prior `rec_state_in` refcount to 1 so
            // `GdpReplayCommitLanesCuda::can_donate_inplace` updates state in place on
            // the next step while preserving 100% transactional rollback on any failure.
            let any_ready_commit = staged.iter().any(|s| matches!(s.outcome, Ok(Some(_))));
            let mut async_flush: Vec<MxArray> = Vec::new();
            if any_ready_commit {
                for (idx, stage) in staged.iter().enumerate() {
                    if let Ok(Some(ready)) = &stage.outcome
                        && due_rolling_checkpoints[idx].is_none()
                        && let Some((_, ref snap, true)) = ready.next_boundary
                    {
                        async_flush.reserve(snap.layers.len() * 2);
                        for layer in &snap.layers {
                            async_flush.push(layer.rec_state.clone());
                            async_flush.push(layer.conv_state.clone());
                        }
                    }
                }
                if let Some(adapter) = self.paged_adapter.as_ref() {
                    async_flush.extend(adapter.pending_pool_write_arrays_for_eval());
                }
            }
            if !async_flush.is_empty() {
                let flush_refs: Vec<&MxArray> = async_flush.iter().collect();
                if let Err(err) = MxArray::flush_single_stream_gpu_barrier_with_context(
                    &flush_refs,
                    "nemochonk_verify_commit_async",
                ) {
                    any_eval_failed = true;
                    for stage in &mut staged {
                        if matches!(stage.outcome, Ok(Some(_))) {
                            stage.outcome = Err(Error::from_reason(err.reason.clone()));
                        }
                    }
                } else if let Some(adapter) = self.paged_adapter.as_mut() {
                    adapter.mark_pending_pool_writes_submitted();
                }
            }
        }

        // Phase 2 & 3: reconcile rejected KV slots and atomically commit GDP, boundary
        // candidates, and updated MTP lanes; roll back all `verify_len` KV slots on error.
        let mut results = Vec::with_capacity(staged.len());
        let mut any_committed_keep = false;
        for (stage, rolling_checkpoint) in staged.into_iter().zip(due_rolling_checkpoints) {
            let mut kv_reconciled = stage.kv_reconciled;
            let res = match stage.outcome {
                Ok(None) => (|| -> Result<()> {
                    if stage.verify_len > 0 {
                        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                            Error::from_reason("nemochonk commit: paged adapter unavailable")
                        })?;
                        adapter
                            .rollback_last_tokens_for(stage.seq_id, stage.verify_len as u32)
                            .map_err(Error::from_reason)?;
                    }
                    kv_reconciled = true;
                    // Live `seq_recurrent`, `seq_boundary_candidate`, and `seq_mtp` remain
                    // at the exact pre-verify frontier (`pending.first_position`).
                    Ok(())
                })(),
                Ok(Some(ready)) => (|| -> Result<()> {
                    let discard = stage.verify_len - stage.keep;
                    if discard > 0 {
                        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                            Error::from_reason("nemochonk commit: paged adapter unavailable")
                        })?;
                        adapter
                            .rollback_last_tokens_for(stage.seq_id, discard as u32)
                            .map_err(Error::from_reason)?;
                    }
                    kv_reconciled = true;
                    any_committed_keep = true;

                    // Overwriting `self.seq_recurrent` drops the previous `rec_state`
                    // handle so its MLX refcount drops to 1 whenever no parked 32-token
                    // `seq_boundary_candidate` holds a ref, allowing CUDA's
                    // `GdpReplayCommitLanesCuda::can_donate_inplace` to update state in
                    // place when evaluated on the next step.
                    self.seq_recurrent.insert(stage.seq_id, ready.next_rec);
                    if let Some((row, snap, _need_async_eval)) = ready.next_boundary {
                        if let Some(tokens) = rolling_checkpoint {
                            let salt = self
                                .seq_cache_salts
                                .get(&stage.seq_id)
                                .copied()
                                .unwrap_or(0);
                            self.publish_prefix_state_at(
                                stage.seq_id,
                                &tokens,
                                salt,
                                row,
                                &snap,
                                StateClass::Checkpoint,
                                false,
                                false,
                                true,
                            );
                        }
                        if self
                            .seq_published_rows
                            .get(&stage.seq_id)
                            .is_none_or(|&prev| row > prev)
                        {
                            self.seq_boundary_candidate
                                .insert(stage.seq_id, (row, snap));
                        }
                    }
                    if let Some(next_mtp) = ready.next_mtp {
                        if let Some(lane) = self.seq_mtp.get_mut(&stage.seq_id) {
                            lane.frontier = next_mtp.frontier;
                            lane.seed_hidden = Some(next_mtp.seed_hidden);
                            lane.mtp_state = next_mtp.mtp_state;
                            // Reset solo-chain full-accept streak after a standard MTP-3 cycle.
                            lane.last_full_accept = false;
                        } else {
                            self.seq_mtp.insert(
                                stage.seq_id,
                                NemoChonkMtpLane::new(
                                    next_mtp.frontier,
                                    Some(next_mtp.seed_hidden),
                                    next_mtp.mtp_state,
                                ),
                            );
                        }
                    }
                    Ok(())
                })(),
                Err(err) => Err(err),
            };

            if res.is_err()
                && !kv_reconciled
                && stage.verify_len > 0
                && let Some(expected) = stage.expected_pre_commit_len
                && let Some(adapter) = self.paged_adapter.as_mut()
                && adapter.current_token_count_for(stage.seq_id) == Some(expected)
            {
                let _ = adapter.rollback_last_tokens_for(stage.seq_id, stage.verify_len as u32);
            }
            results.push(res);
        }

        // Defensively retract any stray unmentioned entries so nothing holds stale
        // verify references.
        if !self.pending_verify.is_empty() {
            let leftover: Vec<(SeqId, PendingVerifyLane)> = self.pending_verify.drain().collect();
            if let Some(adapter) = self.paged_adapter.as_mut() {
                for (seq_id, pending) in leftover {
                    let _ = adapter.rollback_last_tokens_for(seq_id, pending.tokens.len() as u32);
                }
            }
        }

        let saved_verify_pool = self.pending_verify_pool_snapshot.take();
        if !any_committed_keep {
            // No lane committed verified tokens (all lanes had keep == 0, failed Phase 1,
            // or failed Phase 1C/1.5 eval), so all speculative KV slots were rolled back.
            // Drain any failed GPU eval and restore the pre-wave pool write snapshot so
            // rolled-back pool writes do not outlive reusable pages.
            if any_eval_failed {
                crate::array::synchronize();
            }
            if let (Some(saved), Some(adapter)) = (saved_verify_pool, self.paged_adapter.as_mut()) {
                adapter.restore_pending_pool_writes(saved);
            }
        }

        Ok(results)
    }

    // -----------------------------------------------------------------------
    // Solo Chain-16/32 SAM Verify + JSON-Escaped `[TOOL_CALLS]...[ARGS]` Lookup
    // -----------------------------------------------------------------------

    /// Lazily maintain a capped (trailing 256 KiB) decoded text mirror of
    /// `token_history[..args_start]` on `lane` and attempt JSON-escaped
    /// `[TOOL_CALLS]...[ARGS]` reverse lookup when raw SAM missed (`match_len < 6`).
    ///
    /// Returns `Some((matched_json_escaped_bytes, continuation_tokens))` on a clean
    /// alignment ending at `anchor`, or `None` to fall back cleanly to MTP-3.
    fn try_json_escaped_tool_args_lookup(
        &mut self,
        seq_id: SeqId,
        token_history: &[u32],
        anchor: u32,
    ) -> Option<(usize, Vec<u32>)> {
        let (tool_calls_id, args_id, eos_id) = match self.tokenizer.tekken() {
            Some(t) => {
                let sp = t.special_ids();
                (
                    sp.tool_calls.unwrap_or(TEKKEN_TOOL_CALLS_ID),
                    sp.args.unwrap_or(TEKKEN_ARGS_ID),
                    t.eos_token_id(),
                )
            }
            None => (TEKKEN_TOOL_CALLS_ID, TEKKEN_ARGS_ID, TEKKEN_EOS_ID),
        };
        let args_start = self.seq_mtp.get_mut(&seq_id)?.tool_args_tracker.update(
            token_history,
            tool_calls_id,
            args_id,
            eos_id,
        )?;
        let hist_len = token_history.len();
        if args_start >= hist_len {
            return None;
        }
        let after_args_len = hist_len - args_start;
        let tokenizer = Arc::clone(&self.tokenizer);

        // Step 1: confirm odd unescaped `"` count after `[ARGS]` (inside a JSON string value)
        // and extract the trailing escaped string slice.
        let escaped_str_tail: String = if after_args_len <= JSON_LOOKUP_TAIL_TOKENS {
            let tail_text = tokenizer
                .decode_sync(&token_history[args_start..], true)
                .ok()?;
            let mut in_string = false;
            let mut escaped = false;
            let last_open = update_json_string_state(&tail_text, &mut in_string, &mut escaped);
            if let Some(lane) = self.seq_mtp.get_mut(&seq_id) {
                lane.json_args_parity = Some((args_start, hist_len, in_string, escaped));
            }
            if !in_string || escaped {
                return None;
            }
            tail_text[last_open.unwrap_or(0)..].to_string()
        } else {
            // Long `[ARGS]` payload (> 48 tokens): maintain quote parity incrementally in O(1)
            // so deep multi-hundred-token `write_file`/`edit_file` payloads keep hitting.
            const MAX_COLD_PARITY_SCAN_TOKENS: usize = 8192;
            let prev_parity = self
                .seq_mtp
                .get(&seq_id)
                .and_then(|l| l.json_args_parity)
                .filter(|&(p_start, p_len, _, _)| p_start == args_start && p_len <= hist_len);
            let (in_string, escaped) = match prev_parity {
                Some((_, synced_len, prev_in, prev_esc)) => {
                    let mut s_in = prev_in;
                    let mut s_esc = prev_esc;
                    if synced_len < hist_len {
                        let delta = tokenizer
                            .decode_sync(&token_history[synced_len..], true)
                            .ok()?;
                        update_json_string_state(&delta, &mut s_in, &mut s_esc);
                    }
                    (s_in, s_esc)
                }
                None => {
                    if after_args_len > MAX_COLD_PARITY_SCAN_TOKENS {
                        return None;
                    }
                    let full_args = tokenizer
                        .decode_sync(&token_history[args_start..], true)
                        .ok()?;
                    let mut s_in = false;
                    let mut s_esc = false;
                    update_json_string_state(&full_args, &mut s_in, &mut s_esc);
                    (s_in, s_esc)
                }
            };
            if let Some(lane) = self.seq_mtp.get_mut(&seq_id) {
                lane.json_args_parity = Some((args_start, hist_len, in_string, escaped));
            }
            if !in_string || escaped {
                return None;
            }
            let tail_start = hist_len.saturating_sub(JSON_LOOKUP_TAIL_TOKENS);
            let tail_text = tokenizer
                .decode_sync(&token_history[tail_start..], true)
                .ok()?;
            match last_unescaped_quote(&tail_text) {
                Some(q_pos) => tail_text[q_pos + 1..].to_string(),
                None => tail_text,
            }
        };

        // Step 2: JSON-unescape trailing 20..=128 escaped bytes into raw `needle`.
        let (escaped_window, needle) = json_unescape_tail(&escaped_str_tail)?;
        let matched_json_bytes = escaped_window.len();

        // Step 3: Lazily build/update the capped trailing 256 KiB decoded text mirror
        // covering prompt / tool-result tokens strictly before `[ARGS]`.
        let need_rebuild = match self
            .seq_mtp
            .get(&seq_id)
            .and_then(|l| l.decoded_text_mirror.as_ref())
        {
            Some((cached_len, _)) if *cached_len == args_start => None,
            Some((cached_len, _))
                if *cached_len < args_start
                    && args_start - *cached_len <= JSON_MIRROR_MAX_TOKENS / 4 =>
            {
                Some(Some(*cached_len))
            }
            _ => Some(None),
        };
        if let Some(incremental_from) = need_rebuild {
            match incremental_from {
                Some(prev_len) => {
                    let delta = tokenizer
                        .decode_sync(&token_history[prev_len..args_start], true)
                        .ok()?;
                    if let Some(lane) = self.seq_mtp.get_mut(&seq_id)
                        && let Some((cached_len, text)) = lane.decoded_text_mirror.as_mut()
                    {
                        text.push_str(&delta);
                        trim_front_to_max_bytes(text, JSON_MIRROR_MAX_BYTES);
                        *cached_len = args_start;
                    }
                }
                None => {
                    let decode_start = args_start.saturating_sub(JSON_MIRROR_MAX_TOKENS);
                    let mut text = tokenizer
                        .decode_sync(&token_history[decode_start..args_start], true)
                        .ok()?;
                    trim_front_to_max_bytes(&mut text, JSON_MIRROR_MAX_BYTES);
                    if let Some(lane) = self.seq_mtp.get_mut(&seq_id) {
                        lane.decoded_text_mirror = Some((args_start, text));
                    }
                }
            }
        }

        // Step 4: Reverse-search the mirror (most recent match wins), JSON-escape
        // ~16 raw prefix chars + ~240 raw suffix chars, re-tokenize, and verify
        // clean token alignment ending at `anchor`.
        let (esc_prefix, esc_suffix) = {
            let lane = self.seq_mtp.get(&seq_id)?;
            let (_, mirror_text) = lane.decoded_text_mirror.as_ref()?;
            find_json_escaped_lookup_window(mirror_text, &needle, escaped_window)?
        };
        let continuations = align_json_escaped_continuations(
            &esc_prefix,
            &esc_suffix,
            token_history,
            anchor,
            |s| tokenizer.encode_sync(s, Some(false)),
        )?;
        Some((matched_json_bytes, continuations))
    }

    /// Attempt a single-lane CUDA solo SAM Chain-8/16/32 verify step
    /// (`K in {8, 16, 32}`, skipping MTP-3 drafting completely when SAM or
    /// JSON-escaped `[TOOL_CALLS]...[ARGS]` lookup yields `>= 7` valid continuations).
    ///
    /// Returns `Ok(None)` cleanly (without consuming `req.rng` or mutating KV/GDP)
    /// whenever disabled, ineligible, lookup misses, or KV reservation refuses —
    /// falling straight through to zero-sync MTP-3.
    fn try_verify_scheduled_solo_tree_impl(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        if !nemochonk_chain32_enabled() {
            return Ok(None);
        }
        if !req.params.enable_mtp
            || !self.pending_verify.is_empty()
            || self.pending_solo_verify.is_some()
            || self.paged_adapter.is_none()
            || self.ssd_kv.is_some()
        {
            return Ok(None);
        }
        if req.params.repetition_penalty != 1.0
            || req.params.presence_penalty != 0.0
            || req.params.frequency_penalty != 0.0
        {
            return Ok(None);
        }

        let sampling_cfg = req.params.sampling_config.unwrap_or_default();
        let temperature = sampling_cfg.temperature.unwrap_or(1.0);
        let greedy = sampling::is_greedy_temperature(temperature);
        if !greedy {
            let top_k = sampling_cfg.top_k.unwrap_or(0);
            let top_p = sampling_cfg.top_p.unwrap_or(1.0);
            let min_p = sampling_cfg.min_p.unwrap_or(0.0);
            if !temperature.is_finite()
                || !(temperature as f32).is_finite()
                || !top_p.is_finite()
                || !(top_p as f32).is_finite()
                || !min_p.is_finite()
                || !(min_p as f32).is_finite()
                || !(0..=SAMPLED_TREE_MAX_TOP_K).contains(&top_k)
                || !sampling::default_filter_order()
                || !sampled_tree_active()
            {
                return Ok(None);
            }
        }

        if req.token_history.last() != Some(&req.anchor) {
            return Ok(None);
        }
        let seq_id = req.seq_id;
        let first_pos = req.first_position as usize;
        {
            let Some(adapter) = self.paged_adapter.as_ref() else {
                return Ok(None);
            };
            if adapter.current_token_count_for(seq_id) != Some(req.first_position) {
                return Ok(None);
            }
            let Some(rec) = self.seq_recurrent.get(&seq_id) else {
                return Ok(None);
            };
            if rec.seq_len != first_pos {
                return Ok(None);
            }
            let Some(lane) = self.seq_mtp.get(&seq_id) else {
                return Ok(None);
            };
            if lane.frontier != req.first_position || lane.seed_hidden.is_none() {
                return Ok(None);
            }
        }

        // O(1) amortized SAM sync (fast path for both already-synced solo commits
        // and <= 64-token incremental appends across MTP-3 fallback cycles).
        let (raw_match_len, raw_proposals, last_full_accept) = {
            let Some(lane) = self.seq_mtp.get_mut(&seq_id) else {
                return Ok(None);
            };
            let did_full_sync = sync_lookup_index_incremental(
                &mut lane.lookup_index,
                &mut lane.lookup_synced_len,
                req.token_history,
            );
            if did_full_sync {
                lane.tool_args_tracker.reset();
            }
            let (ml, props) = lane.lookup_index.propose_chain(MAX_VERIFY_WIDTH - 1);
            (ml, props, lane.last_full_accept)
        };

        let avail_window = (self
            .effective_window_tokens
            .min(self.physical_window_tokens) as usize)
            .saturating_sub(first_pos);
        let vocab_size = self.weights.config.vocab_size;

        let chain_tokens = if raw_match_len >= 6 {
            plan_nemochonk_sam_chain(
                SamChainSource::RawTokens(raw_match_len),
                last_full_accept,
                &raw_proposals,
                req.anchor,
                req.max_nodes,
                req.max_depth,
                avail_window,
                vocab_size,
                req.stop_tokens,
            )
        } else {
            // Raw SAM missed (< 6 tokens): try JSON-escaped `[TOOL_CALLS]...[ARGS]` lookup.
            match self.try_json_escaped_tool_args_lookup(seq_id, req.token_history, req.anchor) {
                Some((json_bytes, json_proposals)) => plan_nemochonk_sam_chain(
                    SamChainSource::JsonEscapedBytes(json_bytes),
                    last_full_accept,
                    &json_proposals,
                    req.anchor,
                    req.max_nodes,
                    req.max_depth,
                    avail_window,
                    vocab_size,
                    req.stop_tokens,
                ),
                None => None,
            }
        };

        let Some(chain_tokens) = chain_tokens else {
            return Ok(None);
        };
        let k_steps = chain_tokens.len();
        debug_assert!(k_steps == 8 || k_steps == 16 || k_steps == 32);

        // Reserve `K` KV slots BEFORE touching RNG or launching GPU forward;
        // if KV pressure refuses, decline cleanly back to MTP-3.
        {
            let _gov_scope = self.ensure_governor_scope();
            let Some(adapter) = self.paged_adapter.as_mut() else {
                return Ok(None);
            };
            if adapter
                .check_wave_fits(&[(seq_id, k_steps as u32)])
                .is_err()
            {
                return Ok(None);
            }
            if adapter.reserve_rows_for(seq_id, k_steps as u32).is_err() {
                return Ok(None);
            }
        }

        self.last_prefill_slice_synced = false;
        let saved_pool_snapshot = self
            .paged_adapter
            .as_ref()
            .map(PagedKVCacheAdapter::snapshot_pending_pool_writes);
        let mut recorded_kv = false;
        let mut gpu_work_launched = false;
        let use_fused_greedy = greedy && req.suppressed_open_token.is_none();
        let lm_head_mode = if use_fused_greedy {
            LmHeadMode::GreedyArgmax
        } else {
            LmHeadMode::LogitsF32
        };

        let verify_res = (|| -> Result<(
            Arc<NemoChonkGdpDeferredTape>,
            MxArray,
            Vec<usize>,
            Vec<u32>,
            Option<String>,
        )> {
            {
                let _gov_scope = self.ensure_governor_scope();
                let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason("nemochonk solo chain: paged adapter unavailable")
                })?;
                adapter
                    .record_tokens_for(seq_id, &chain_tokens)
                    .map_err(Error::from_reason)?;
                recorded_kv = true;
            }
            let mut scratch_state = self
                .seq_recurrent
                .get(&seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "nemochonk solo chain: missing GDP state for seq {seq_id}"
                    ))
                })?
                .clone();

            let host_i32: Vec<i32> = chain_tokens.iter().map(|&t| t as i32).collect();
            let toks_flat = MxArray::from_int32(&host_i32, &[k_steps as i64])?;
            let out = {
                let mut state_refs = [&mut scratch_state];
                let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason("nemochonk solo chain: paged adapter unavailable")
                })?;
                gpu_work_launched = true;
                forward_decode_paged_batched_device_cached(
                    &self.weights,
                    &toks_flat,
                    1,
                    k_steps,
                    &[seq_id],
                    &[first_pos],
                    adapter,
                    &mut state_refs,
                    true,
                    lm_head_mode,
                    Some(&mut self.block_table_cache),
                )?
            };

            let tape = Arc::new(out.gdp_tape.ok_or_else(|| {
                Error::from_reason("nemochonk solo chain: forward returned no GDP tape")
            })?);
            let k_i64 = k_steps as i64;
            let d_i64 = self.weights.config.dim as i64;
            let verify_hiddens = out.hidden_h_final.reshape(&[k_i64, d_i64])?;

            if greedy {
                let argmax = if use_fused_greedy {
                    let reshaped = out.head_output.reshape(&[k_i64])?;
                    if reshaped.dtype()? == DType::Int32 {
                        reshaped
                    } else {
                        reshaped.astype(DType::Int32)?
                    }
                } else {
                    let logits_2d = out.head_output.reshape(&[k_i64, -1])?;
                    let masked = match req.suppressed_open_token {
                        Some(open_id) => mask_suppressed_token(&logits_2d, open_id)?,
                        None => logits_2d,
                    };
                    masked.argmax(-1, None)?.astype(DType::Int32)?
                };
                MxArray::eval_arrays_with_context(&[&argmax], "nemochonk::solo_chain_greedy")?;
                let raw = argmax.to_int32()?;
                if raw.len() != k_steps {
                    return Err(Error::from_reason(format!(
                        "nemochonk solo chain greedy argmax len {} != K={k_steps}",
                        raw.len()
                    )));
                }
                let mut accepted_nodes = Vec::with_capacity(k_steps);
                let mut emitted_tokens = Vec::with_capacity(k_steps);
                accepted_nodes.push(0);
                for r in 0..k_steps {
                    let tok = raw[r] as u32;
                    emitted_tokens.push(tok);
                    if req.stop_tokens.contains(&tok) {
                        break;
                    }
                    if r + 1 < k_steps && tok == chain_tokens[r + 1] {
                        accepted_nodes.push(r + 1);
                    } else {
                        break;
                    }
                }
                Ok((tape, verify_hiddens, accepted_nodes, emitted_tokens, None))
            } else {
                let logits_2d = out.head_output.reshape(&[k_i64, -1])?;
                let masked = match req.suppressed_open_token {
                    Some(open_id) => mask_suppressed_token(&logits_2d, open_id)?,
                    None => logits_2d,
                };
                let drawn_arr = submit_sampled_point_mass_chain_rows(
                    &masked,
                    &chain_tokens,
                    sampling_cfg,
                    req.rng,
                )?;
                MxArray::eval_arrays_with_context(&[&drawn_arr], "nemochonk::solo_chain_sampled")?;
                let raw = drawn_arr.to_int32()?;
                if raw.len() != k_steps {
                    return Err(Error::from_reason(format!(
                        "nemochonk solo chain sampled drawn len {} != K={k_steps}",
                        raw.len()
                    )));
                }
                let walked = walk_sampled_chain(&chain_tokens, raw.as_ref(), req.stop_tokens)?;
                Ok((
                    tape,
                    verify_hiddens,
                    walked.walk.accepted_nodes,
                    walked.walk.emitted_tokens,
                    walked.trailing_empty_row_error,
                ))
            }
        })();

        let (tape, verify_hiddens, accepted_nodes, emitted_tokens, trailing_empty_row_error) =
            match verify_res {
                Ok(tuple) => tuple,
                Err(err) => {
                    if gpu_work_launched {
                        crate::array::synchronize();
                    }
                    if let Some(adapter) = self.paged_adapter.as_mut() {
                        if let Some(saved) = saved_pool_snapshot {
                            adapter.restore_pending_pool_writes(saved);
                        }
                        if recorded_kv {
                            let _ = adapter.rollback_last_tokens_for(seq_id, k_steps as u32);
                        }
                    }
                    if let Some(lane) = self.seq_mtp.get_mut(&seq_id) {
                        lane.last_full_accept = false;
                    }
                    return Err(err);
                }
            };

        let accepted_draft_count = accepted_nodes.len().saturating_sub(1);
        let draft_count = k_steps.saturating_sub(1);
        self.pending_solo_verify = Some(PendingSoloChainVerify {
            seq_id,
            anchor_pos: req.first_position,
            chain_tokens,
            tape,
            verify_hiddens,
            saved_pool_snapshot,
        });

        Ok(Some(ScheduledSoloTreeVerifyResult {
            tree: DsparkTreeGreedyResult {
                accepted_nodes,
                emitted_tokens,
                is_contiguous_prefix: true,
                draft_count,
                tree_nodes: k_steps,
                accepted_draft_count,
            },
            trailing_empty_row_error,
        }))
    }

    /// Commit the clamped contiguous prefix from [`Self::try_verify_scheduled_solo_tree_impl`]:
    /// replays the GDP tape, updates `seq_mtp` via `forward_mtp_kv_only` so the next cycle's
    /// MTP-3 fallback stays 100% synced, rolls back rejected KV slots, captures any crossed
    /// 32-token boundary snapshot (and rolling decode checkpoint if due), and appends
    /// `emitted_tokens` to `lane.lookup_index` in O(1), keeping `next_rec` and `seq_mtp`
    /// lazy into the next step so `can_donate_inplace` sees refcount 1.
    fn commit_scheduled_solo_verify_tree_impl(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        let Some(mut pending) = self.pending_solo_verify.take() else {
            return Err(Error::from_reason(format!(
                "nemochonk commit_solo_tree: no open solo verify for seq {seq_id}"
            )));
        };
        if pending.seq_id != seq_id {
            self.pending_solo_verify = Some(pending);
            return Err(Error::from_reason(format!(
                "nemochonk commit_solo_tree: seq mismatch for seq {seq_id}"
            )));
        }

        let k_steps = pending.chain_tokens.len();
        let keep = keep_nodes.len();
        let expected_pre_commit_len = u32::try_from(k_steps)
            .ok()
            .and_then(|k| pending.anchor_pos.checked_add(k));
        let first_pos = pending.anchor_pos as usize;
        let new_frontier = first_pos + keep;
        let d_i64 = self.weights.config.dim as i64;

        // Phase 1: validate and prepare GDP, boundary snapshot, and scratch MTP state
        // BEFORE mutating live `seq_recurrent`, `seq_mtp`, or `paged_adapter`.
        let mut any_eval_failed = false;
        let phase1_res = (|| -> Result<(
            u32,
            NemoChonkRecurrentState,
            Option<(usize, NemoChonkRecurrentState, bool)>,
            Option<Vec<u32>>,
            MxArray,
            NemoChonkMtpState,
        )> {
            if !is_contiguous_prefix
                || keep == 0
                || keep > k_steps
                || !keep_nodes.iter().enumerate().all(|(i, &n)| i == n)
            {
                return Err(Error::from_reason(format!(
                    "nemochonk commit_solo_tree: invalid keep_nodes={keep_nodes:?} (contiguous={is_contiguous_prefix}, K={k_steps})"
                )));
            }
            let new_frontier_u32 = u32::try_from(new_frontier).map_err(|_| {
                Error::from_reason(format!(
                    "nemochonk commit_solo_tree: seq {seq_id} frontier overflow"
                ))
            })?;
            let expected_pre_commit = expected_pre_commit_len.ok_or_else(|| {
                Error::from_reason(format!(
                    "nemochonk commit_solo_tree: frontier overflow for seq {seq_id}"
                ))
            })?;
            {
                let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                    Error::from_reason("nemochonk commit_solo_tree: paged adapter unavailable")
                })?;
                let live_len = adapter.current_token_count_for(seq_id);
                if live_len != Some(expected_pre_commit) {
                    return Err(Error::from_reason(format!(
                        "nemochonk commit_solo_tree: seq {seq_id} KV len {live_len:?} != expected {expected_pre_commit}"
                    )));
                }
            }
            let base_rec = self.seq_recurrent.get(&seq_id).ok_or_else(|| {
                Error::from_reason(format!(
                    "nemochonk commit_solo_tree: missing GDP state for seq {seq_id}"
                ))
            })?;
            if pending.tape.layers.len() != base_rec.layers.len() {
                return Err(Error::from_reason(format!(
                    "nemochonk commit_solo_tree: tape layer count {} != state {}",
                    pending.tape.layers.len(),
                    base_rec.layers.len()
                )));
            }

            let mut main_states = pending
                .tape
                .commit_lanes_batch(&[(0, keep, new_frontier)])?;
            let next_rec = main_states.pop().ok_or_else(|| {
                Error::from_reason("nemochonk commit_solo_tree: empty GDP replay result")
            })?;

            // At most ONE 32-token block boundary can be crossed because `keep <= 32 == BLOCK_ROWS`.
            let highest_block = (new_frontier / BLOCK_ROWS) * BLOCK_ROWS;
            let needs_boundary = highest_block > first_pos
                && highest_block <= new_frontier
                && self
                    .seq_published_rows
                    .get(&seq_id)
                    .is_none_or(|&prev| highest_block > prev);
            let next_boundary = if needs_boundary {
                let keep_at_block = highest_block - first_pos;
                if keep_at_block == keep {
                    Some((highest_block, next_rec.clone(), false))
                } else {
                    let mut snaps = pending.tape.commit_lanes_batch(&[(
                        0,
                        keep_at_block,
                        highest_block,
                    )])?;
                    let snap = snaps.pop().ok_or_else(|| {
                        Error::from_reason(
                            "nemochonk commit_solo_tree: empty GDP boundary snapshot",
                        )
                    })?;
                    Some((highest_block, snap, true))
                }
            } else {
                None
            };

            // Keep `seq_mtp` 100% synced over all `keep` committed tokens for next-cycle MTP-3 fallback.
            let (prev_h, mut scratch_mtp_state) = {
                let lane = self.seq_mtp.get(&seq_id).ok_or_else(|| {
                    Error::from_reason(format!(
                        "nemochonk commit_solo_tree: missing MTP lane for seq {seq_id}"
                    ))
                })?;
                let prev_h = lane.seed_hidden.as_ref().ok_or_else(|| {
                    Error::from_reason(format!(
                        "nemochonk commit_solo_tree: seq {seq_id} MTP lane missing seed_hidden"
                    ))
                })?;
                (prev_h.clone(), lane.mtp_state.clone())
            };
            let h_owned;
            let h_ref = if keep == 1 {
                &prev_h
            } else {
                let prefix_h = pending
                    .verify_hiddens
                    .slice(&[0, 0], &[(keep - 1) as i64, d_i64])?;
                h_owned = MxArray::concatenate(&prev_h, &prefix_h, 0)?;
                &h_owned
            };
            forward_mtp_kv_only(
                &self.weights,
                &pending.chain_tokens[..keep],
                h_ref,
                &mut scratch_mtp_state,
            )?;
            let new_seed_hidden = pending
                .verify_hiddens
                .slice(&[(keep - 1) as i64, 0], &[keep as i64, d_i64])?;

            // Rolling decode checkpoint pre-check (mirrors `commit_scheduled_verify_wave` Phase 1C).
            let due_rolling = next_boundary.as_ref().and_then(|(row, snap, _)| {
                self.rolling_decode_checkpoint_tokens(seq_id, *row, snap)
            });
            if due_rolling.is_some() {
                let mut eval_refs: Vec<MxArray> = Vec::new();
                if let Some((_, ref snap, _)) = next_boundary {
                    for l in &snap.layers {
                        eval_refs.push(l.rec_state.clone());
                        eval_refs.push(l.conv_state.clone());
                    }
                }
                for l in &next_rec.layers {
                    eval_refs.push(l.rec_state.clone());
                    eval_refs.push(l.conv_state.clone());
                }
                eval_refs.push(new_seed_hidden.clone());
                let mut mtp_refs: Vec<&MxArray> =
                    Vec::with_capacity(scratch_mtp_state.dsa_caches.len() * 6);
                for c in &scratch_mtp_state.dsa_caches {
                    c.collect_arrays_for_eval(&mut mtp_refs);
                }
                eval_refs.extend(mtp_refs.into_iter().cloned());
                if let Some(adapter) = self.paged_adapter.as_ref() {
                    eval_refs.extend(adapter.pending_pool_write_arrays_for_eval());
                }
                if let Err(err) = self.eval_rolling_checkpoint_arrays(&eval_refs) {
                    any_eval_failed = true;
                    return Err(err);
                }
                if let Some(adapter) = self.paged_adapter.as_mut() {
                    adapter.mark_pending_pool_writes_submitted();
                }
            } else {
                // Phase 1.5 (transactional async flush BEFORE mutating live state):
                // Flush ONLY parked mid-chain 32-tok boundary snapshots (`need_async_eval == true`)
                // and any unevaluated pending pool writes non-blockingly. Keep `next_rec` and
                // `scratch_mtp_state` lazy so overwriting `self.seq_recurrent` and dropping
                // `pending` drops the prior `rec_state` refcount to 1 (`can_donate_inplace == true`)
                // when evaluated on the next step.
                let mut async_flush: Vec<MxArray> = Vec::new();
                if let Some((_, ref snap, true)) = next_boundary {
                    async_flush.reserve(snap.layers.len() * 2);
                    for l in &snap.layers {
                        async_flush.push(l.rec_state.clone());
                        async_flush.push(l.conv_state.clone());
                    }
                }
                if let Some(adapter) = self.paged_adapter.as_ref() {
                    async_flush.extend(adapter.pending_pool_write_arrays_for_eval());
                }
                if !async_flush.is_empty() {
                    let refs: Vec<&MxArray> = async_flush.iter().collect();
                    if let Err(err) = MxArray::flush_single_stream_gpu_barrier_with_context(
                        &refs,
                        "nemochonk_solo_chain_boundary_async",
                    ) {
                        any_eval_failed = true;
                        return Err(err);
                    }
                    if let Some(adapter) = self.paged_adapter.as_mut() {
                        adapter.mark_pending_pool_writes_submitted();
                    }
                }
            }

            Ok((
                new_frontier_u32,
                next_rec,
                next_boundary,
                due_rolling,
                new_seed_hidden,
                scratch_mtp_state,
            ))
        })();

        let (
            new_frontier_u32,
            next_rec,
            next_boundary,
            due_rolling,
            new_seed_hidden,
            scratch_mtp_state,
        ) = match phase1_res {
            Ok(tuple) => tuple,
            Err(err) => {
                if any_eval_failed {
                    crate::array::synchronize();
                }
                if let Some(adapter) = self.paged_adapter.as_mut() {
                    if let Some(saved) = pending.saved_pool_snapshot.take() {
                        adapter.restore_pending_pool_writes(saved);
                    }
                    if let Some(expected) = expected_pre_commit_len
                        && adapter.current_token_count_for(seq_id) == Some(expected)
                    {
                        let _ = adapter.rollback_last_tokens_for(seq_id, k_steps as u32);
                    }
                }
                if let Some(lane) = self.seq_mtp.get_mut(&seq_id) {
                    lane.last_full_accept = false;
                }
                return Err(err);
            }
        };

        // Phase 2: roll back rejected KV slots and atomically commit GDP, boundary
        // snapshot, and updated MTP/SAM lane state.
        let discard = k_steps - keep;
        if discard > 0 {
            let rollback_res = self
                .paged_adapter
                .as_mut()
                .ok_or_else(|| {
                    Error::from_reason("nemochonk commit_solo_tree: paged adapter unavailable")
                })
                .and_then(|adapter| {
                    adapter
                        .rollback_last_tokens_for(seq_id, discard as u32)
                        .map_err(Error::from_reason)
                });
            if let Err(err) = rollback_res {
                if let Some(adapter) = self.paged_adapter.as_mut() {
                    if let Some(saved) = pending.saved_pool_snapshot.take() {
                        adapter.restore_pending_pool_writes(saved);
                    }
                    if let Some(expected) = expected_pre_commit_len
                        && adapter.current_token_count_for(seq_id) == Some(expected)
                    {
                        let _ = adapter.rollback_last_tokens_for(seq_id, k_steps as u32);
                    }
                }
                if let Some(lane) = self.seq_mtp.get_mut(&seq_id) {
                    lane.last_full_accept = false;
                }
                return Err(err);
            }
        }

        // Overwrite `seq_recurrent` and drop `pending.tape` / `pending.verify_hiddens`
        // so pre-verify `rec_state`/`conv_state` refcount drops to 1 (`can_donate_inplace == true`).
        self.seq_recurrent.insert(seq_id, next_rec);
        if let Some((row, snap, _)) = next_boundary {
            if let Some(tokens) = due_rolling {
                let salt = self.seq_cache_salts.get(&seq_id).copied().unwrap_or(0);
                self.publish_prefix_state_at(
                    seq_id,
                    &tokens,
                    salt,
                    row,
                    &snap,
                    StateClass::Checkpoint,
                    false,
                    false,
                    true,
                );
            }
            if self
                .seq_published_rows
                .get(&seq_id)
                .is_none_or(|&prev| row > prev)
            {
                self.seq_boundary_candidate.insert(seq_id, (row, snap));
            }
        }
        if let Some(lane) = self.seq_mtp.get_mut(&seq_id) {
            lane.frontier = new_frontier_u32;
            lane.seed_hidden = Some(new_seed_hidden);
            lane.mtp_state = scratch_mtp_state;
            if !emitted_tokens.is_empty() && lane.lookup_index.total_len() == first_pos + 1 {
                lane.lookup_index.append(emitted_tokens);
                lane.lookup_synced_len = lane.lookup_index.total_len();
            }
            lane.last_full_accept = keep == k_steps;
        }
        drop(pending);

        Ok(())
    }

    /// Abort and retract any uncommitted solo SAM chain verify cycle for `seq_id`.
    fn abort_scheduled_solo_verify_tree_impl(&mut self, seq_id: SeqId) {
        if let Some(lane) = self.seq_mtp.get_mut(&seq_id) {
            lane.last_full_accept = false;
        }
        let matches = self
            .pending_solo_verify
            .as_ref()
            .is_some_and(|p| p.seq_id == seq_id);
        if !matches {
            return;
        }
        let Some(pending) = self.pending_solo_verify.take() else {
            return;
        };
        let k_u32 = pending.chain_tokens.len() as u32;
        let expected_len = pending.anchor_pos.checked_add(k_u32);
        crate::array::synchronize();
        if let Some(adapter) = self.paged_adapter.as_mut() {
            if let Some(saved) = pending.saved_pool_snapshot {
                adapter.restore_pending_pool_writes(saved);
            }
            if let Some(expected) = expected_len
                && adapter.current_token_count_for(seq_id) == Some(expected)
            {
                let _ = adapter.rollback_last_tokens_for(seq_id, k_u32);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Flat / multimodal helpers
    // -----------------------------------------------------------------------

    fn ensure_flat_cache(&mut self) -> Result<&mut NemoChonkFlatCache> {
        if self.flat_cache.is_none() {
            self.flat_cache = Some(NemoChonkFlatCache::new(&self.weights.config)?);
        }
        self.flat_cache.as_mut().ok_or_else(|| {
            Error::from_reason("nemochonk: flat_cache missing after lazy initialization")
        })
    }

    fn reset_flat_cache_for_turn(&mut self) -> Result<()> {
        if let Some(fc) = self.flat_cache.as_mut() {
            fc.reset(&self.weights.config)
        } else {
            self.flat_cache = Some(NemoChonkFlatCache::new(&self.weights.config)?);
            Ok(())
        }
    }

    fn reset_or_drop_flat_cache(&mut self) -> Result<()> {
        if self.has_kv_pool() {
            self.flat_cache = None;
            Ok(())
        } else if let Some(fc) = self.flat_cache.as_mut() {
            fc.reset(&self.weights.config)
        } else {
            Ok(())
        }
    }

    fn flat_prefill_internal(
        &mut self,
        tokens: &[u32],
        inputs_embeds: Option<&MxArray>,
        stream: Stream,
        return_all_hiddens: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let total = match inputs_embeds {
            Some(e) => e.shape_at(0)? as usize,
            None => tokens.len(),
        };
        if total == 0 {
            return Err(Error::from_reason("nemochonk flat_prefill: empty input"));
        }
        let _cuda_graphs_guard =
            (total > 1).then(crate::accelerator::CudaGraphsGuard::disable_for_prefill);
        let d_i64 = self.weights.config.dim as i64;
        let _ = self.ensure_flat_cache()?;
        let mut start = 0usize;
        let mut last_logits: Option<MxArray> = None;
        let mut h_chunks: Vec<MxArray> = Vec::new();
        while start < total {
            if self
                .turn_cancel
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Relaxed))
            {
                return Err(Error::from_reason(PREFILL_CANCELLED));
            }
            let end = (start + PREFILL_CHUNK_TOKENS).min(total);
            let _stream_ctx = StreamContext::new(stream);
            let chunk_embeds = match inputs_embeds {
                Some(emb) => Some(emb.slice(&[start as i64, 0], &[end as i64, d_i64])?),
                None => None,
            };
            let flat_cache = self.flat_cache.as_mut().ok_or_else(|| {
                Error::from_reason("nemochonk flat_prefill: flat_cache missing after ensure")
            })?;
            let out = forward_flat(
                &self.weights,
                &tokens[start..end],
                chunk_embeds.as_ref(),
                flat_cache,
            )?;
            if end < total {
                let mut eval_arrs: Vec<MxArray> = Vec::new();
                for l in &flat_cache.gdp.layers {
                    eval_arrs.push(l.rec_state.clone());
                    eval_arrs.push(l.conv_state.clone());
                }
                let refs: Vec<&MxArray> = eval_arrs.iter().collect();
                MxArray::async_eval_arrays(&refs);
                crate::array::memory::soft_trim_cache(crate::array::memory::SoftTrimPhase::Prefill);
            }
            if return_all_hiddens {
                h_chunks.push(out.hidden_h_final);
            }
            last_logits = Some(out.last_logits_f32);
            start = end;
        }
        let all_h = if return_all_hiddens {
            Some(if h_chunks.len() == 1 {
                h_chunks
                    .into_iter()
                    .next()
                    .ok_or_else(|| Error::from_reason("nemochonk flat_prefill missing hidden"))?
            } else {
                let refs: Vec<&MxArray> = h_chunks.iter().collect();
                MxArray::concatenate_many(refs, Some(0))?
            })
        } else {
            None
        };
        let logits = last_logits
            .ok_or_else(|| Error::from_reason("nemochonk flat_prefill produced no logits"))?;
        Ok((logits, all_h))
    }

    fn flat_decode_one(&mut self, token_id: u32) -> Result<(MxArray, MxArray)> {
        if self.flat_cache.is_none() {
            self.flat_cache = Some(NemoChonkFlatCache::new(&self.weights.config)?);
        }
        let flat_cache = self
            .flat_cache
            .as_mut()
            .ok_or_else(|| Error::from_reason("nemochonk flat_decode_one: flat_cache missing"))?;
        let out = forward_flat(&self.weights, &[token_id], None, flat_cache)?;
        Ok((out.last_logits_f32, out.hidden_h_final))
    }

    fn async_eval_flat_caches(&self) {
        let Some(flat_cache) = self.flat_cache.as_ref() else {
            return;
        };
        let mut arrs: Vec<&MxArray> = Vec::with_capacity(flat_cache.gdp.layers.len() * 2);
        for l in &flat_cache.gdp.layers {
            arrs.push(&l.rec_state);
            arrs.push(&l.conv_state);
        }
        for c in &flat_cache.dsa {
            c.collect_arrays_for_eval(&mut arrs);
        }
        if !arrs.is_empty() {
            MxArray::async_eval_arrays(&arrs);
        }
    }

    #[inline]
    pub(crate) fn mtp_uses_fp8_index(&self) -> bool {
        let mtp_dsa = self
            .weights
            .config
            .mtp
            .as_ref()
            .and_then(|m| m.dsa.as_ref())
            .or(self.weights.config.dsa.as_ref());
        crate::kernels::nemochonk::cuda_kernels_available()
            && mtp_dsa.is_some_and(|d| d.fp8_indexer)
    }

    #[inline]
    pub(crate) fn mtp_bytes_per_token(&self) -> u64 {
        if self.weights.mtp.is_none() {
            return 0;
        }
        mtp_bytes_per_token_for(&self.weights.config, self.mtp_uses_fp8_index())
    }

    fn seed_mtp_state_over_prompt(
        &self,
        tokens: &[u32],
        prompt_hiddens: &MxArray,
        first_sampled_token: u32,
    ) -> Result<NemoChonkMtpState> {
        let mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| Error::from_reason("nemochonk: MTP weights not loaded"))?;
        let mut mtp_state =
            NemoChonkMtpState::new_with_index_mode(mtp.layers.len(), self.mtp_uses_fp8_index());
        let t = tokens.len();
        if t == 0 {
            return Ok(mtp_state);
        }
        // Pair prompt_hiddens[0..t] with [tokens[1..t], first_sampled_token] (length `t`).
        let mut shifted_ids = Vec::with_capacity(t);
        if t > 1 {
            shifted_ids.extend_from_slice(&tokens[1..]);
        }
        shifted_ids.push(first_sampled_token);
        forward_mtp_kv_only(&self.weights, &shifted_ids, prompt_hiddens, &mut mtp_state)?;
        Ok(mtp_state)
    }
}

// ===========================================================================
// Single-token flat decode stepper
// ===========================================================================

pub struct NemoChonkFlatDecode<'a> {
    inner: &'a mut NemoChonkInner,
}

impl DecodeStep for NemoChonkFlatDecode<'_> {
    fn forward(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
        input_ids.eval();
        let tid = input_ids.item_at_int32(0)? as u32;
        let (logits, _h) = self.inner.flat_decode_one(tid)?;
        Ok((logits, false))
    }

    fn eval_step(&mut self, next_y: &MxArray, next_logits: &MxArray, budget_forced: bool) {
        self.inner.async_eval_flat_caches();
        if budget_forced {
            MxArray::async_eval_arrays(&[next_y, next_logits]);
        } else {
            MxArray::async_eval_arrays(&[next_y]);
        }
    }
}

// ===========================================================================
// Single-sequence paged decode stepper (whole-turn `run_paged_turn`)
// ===========================================================================

pub struct NemoChonkPagedStep<'a> {
    inner: &'a mut NemoChonkInner,
}

impl PagedStepModel for NemoChonkPagedStep<'_> {
    const EVAL: EvalPolicy = EvalPolicy::AsyncTokenAndForcedLogits;
    const FINAL_TOKEN_POLICY: FinalTokenPolicy = FinalTokenPolicy::AlwaysDrop;

    fn paged_step(&mut self, token_id: u32) -> Result<MxArray> {
        if self.inner.ssd_kv.is_some() {
            return self.inner.run_ssd_kv_decode_step(token_id);
        }
        let seq = self.inner.active_paged_seq;
        // Returns [1, 1, vocab] Float32 logits.
        self.inner.run_batched_decode_step(&[(seq, token_id)])
    }

    fn eval_step(&mut self, next_token: &MxArray, logits: &MxArray, budget_forced: bool) {
        if self.inner.ssd_kv.is_some() {
            self.inner
                .eval_ssd_kv_decode_step(next_token, logits, budget_forced);
        } else {
            Self::EVAL.eval_step(next_token, logits, budget_forced);
        }
    }

    fn end_decode(&mut self) -> Result<()> {
        if self.inner.ssd_kv.is_some() {
            self.inner.end_ssd_kv_decode()?;
        }
        Ok(())
    }
}

// ===========================================================================
// Exclusive MTP stepper (supports BOTH Flat and Paged modes with exact rollback)
// ===========================================================================

pub struct NemoChonkMtpStepper<'a> {
    inner: &'a mut NemoChonkInner,
    embedding: Embedding,
    is_paged: bool,
    seq_id: SeqId,
    /// Persistent committed MTP state (1-layer flat DSA cache).
    committed_mtp: NemoChonkMtpState,
    /// Working draft state reset at `begin_cycle`.
    draft_mtp: NemoChonkMtpState,
    /// Number of committed slots in `committed_mtp`.
    committed_len: usize,
    /// Pre-verify flat GDP state + offset (flat mode; DSA slabs rewind in O(1) via `truncate`).
    pre_verify_flat_gdp: Option<NemoChonkRecurrentState>,
    pre_verify_flat_offset: usize,
    /// Pre-verify GDP state snapshot (paged mode).
    pre_verify_gdp: Option<NemoChonkRecurrentState>,
    /// Last verify wave's deferred-fold GDP tape (paged mode, enables O(1) rollback & unemitted rewind).
    last_verify_tape: Option<NemoChonkGdpDeferredTape>,
    /// Last verify wave's token IDs `[last_committed_id, d_0, ...]`.
    last_verify_ids: Vec<u32>,
    /// Last verify wave's starting logical position.
    last_verify_start: usize,
    /// Number of tokens kept by the last cycle (`accepted_drafts + 1`).
    last_cycle_keep: usize,
    /// Whether paged rollback already committed the GDP tape (so `restore_and_replay_main` is O(1)).
    tape_committed: bool,
    replay_err: Option<Error>,
}

impl NemoChonkMtpStepper<'_> {
    fn async_eval_draft(&self) {
        let mut arrs: Vec<&MxArray> = Vec::new();
        for c in &self.committed_mtp.dsa_caches {
            c.collect_arrays_for_eval(&mut arrs);
        }
        if !arrs.is_empty() {
            MxArray::async_eval_arrays(&arrs);
        }
    }
}

impl MtpStepper for NemoChonkMtpStepper<'_> {
    fn embedding(&self) -> &Embedding {
        &self.embedding
    }

    fn committed_history_active(&self) -> bool {
        true
    }

    fn chained_cycles_supported(&self) -> bool {
        true
    }

    fn forward_with_hidden(
        &mut self,
        ids: &MxArray,
        _embedding: &Embedding,
    ) -> Result<(MxArray, MxArray, bool)> {
        ids.eval();
        let tid = ids.item_at_int32(0)? as u32;
        if self.is_paged {
            let seq = self.seq_id;
            let start_pos = {
                let _gov_scope = self.inner.ensure_governor_scope();
                let adapter =
                    self.inner.paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("nemochonk paged MTP: adapter missing")
                    })?;
                let pos = adapter
                    .current_token_count_for(seq)
                    .ok_or_else(|| Error::from_reason("nemochonk paged MTP: seq not active"))?
                    as usize;
                adapter
                    .record_tokens_for(seq, &[tid])
                    .map_err(Error::from_reason)?;
                pos
            };
            let mut gdp = self
                .inner
                .seq_recurrent
                .remove(&seq)
                .ok_or_else(|| Error::from_reason("nemochonk paged MTP: missing GDP state"))?;
            let res = {
                let adapter =
                    self.inner.paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("nemochonk paged MTP: adapter missing")
                    })?;
                forward_decode_paged_batched_cached(
                    &self.inner.weights,
                    &[&[tid]],
                    &[seq],
                    &[start_pos],
                    adapter,
                    &mut [&mut gdp],
                    false,
                    Some(&mut self.inner.block_table_cache),
                )
            };
            self.inner.seq_recurrent.insert(seq, gdp);
            let out = res?;
            // logits: [1, 1, V] -> [1, V]; hidden: [1, 1, D] -> [1, D]
            let logits = out.logits_f32.squeeze(Some(&[1]))?;
            let hidden = out.hidden_h_final.squeeze(Some(&[1]))?;
            Ok((logits, hidden, false))
        } else {
            let (logits, hidden) = self.inner.flat_decode_one(tid)?;
            Ok((logits, hidden, false))
        }
    }

    fn draft_step(&mut self, prev_h: &MxArray, prev_emb: &MxArray) -> Result<(MxArray, MxArray)> {
        let d = self.inner.weights.config.dim as i64;
        let h_2d = prev_h.reshape(&[1, d])?;
        let emb_2d = prev_emb.reshape(&[1, d])?;
        let (h_next, logits) = forward_mtp_step_with_embeds(
            &self.inner.weights,
            &[],
            Some(&emb_2d),
            &h_2d,
            &mut self.draft_mtp,
            false,
        )?;
        Ok((h_next.reshape(&[1, 1, d])?, logits))
    }

    fn verify_step(
        &mut self,
        ids: &[u32],
        _embedding: &Embedding,
        depth: usize,
    ) -> Result<MtpVerifyOutput> {
        if ids.len() != depth + 1 {
            return Err(Error::from_reason(format!(
                "nemochonk MTP verify_step: ids len {} != depth + 1 ({})",
                ids.len(),
                depth + 1
            )));
        }
        self.last_verify_ids = ids.to_vec();
        self.tape_committed = false;

        if self.is_paged {
            let seq = self.seq_id;
            let start_pos = {
                let _gov_scope = self.inner.ensure_governor_scope();
                let adapter = self.inner.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason("nemochonk paged MTP verify: adapter missing")
                })?;
                let pos = adapter.current_token_count_for(seq).ok_or_else(|| {
                    Error::from_reason("nemochonk paged MTP verify: seq not active")
                })? as usize;
                adapter
                    .record_tokens_for(seq, ids)
                    .map_err(Error::from_reason)?;
                pos
            };
            self.last_verify_start = start_pos;
            let mut gdp = self.inner.seq_recurrent.remove(&seq).ok_or_else(|| {
                Error::from_reason("nemochonk paged MTP verify: missing GDP state")
            })?;
            let res = {
                let adapter = self.inner.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason("nemochonk paged MTP verify: adapter missing")
                })?;
                forward_decode_paged_batched_cached(
                    &self.inner.weights,
                    &[ids],
                    &[seq],
                    &[start_pos],
                    adapter,
                    &mut [&mut gdp],
                    true,
                    Some(&mut self.inner.block_table_cache),
                )
            };
            self.inner.seq_recurrent.insert(seq, gdp);
            let out = res?;
            self.last_verify_tape = out.gdp_tape;
            Ok(MtpVerifyOutput::logits_only(
                out.logits_f32,
                out.hidden_h_final,
            ))
        } else {
            let flat_cache = self.inner.flat_cache.as_mut().ok_or_else(|| {
                Error::from_reason("nemochonk flat MTP verify: flat_cache missing")
            })?;
            self.last_verify_start = flat_cache.offset();
            let out = forward_flat(&self.inner.weights, ids, None, flat_cache)?;
            let k_i64 = ids.len() as i64;
            let d_i64 = self.inner.weights.config.dim as i64;
            let all_logits = compute_lm_logits(&self.inner.weights, &out.hidden_h_final)?;
            let vocab = all_logits.shape_at(1)?;
            let logits_3d = all_logits.reshape(&[1, k_i64, vocab])?;
            let hiddens_3d = out.hidden_h_final.reshape(&[1, k_i64, d_i64])?;
            Ok(MtpVerifyOutput::logits_only(logits_3d, hiddens_3d))
        }
    }

    fn snapshot_main_linear(&mut self) {
        if self.is_paged {
            self.pre_verify_gdp = self.inner.seq_recurrent.get(&self.seq_id).cloned();
        } else if let Some(fc) = self.inner.flat_cache.as_ref() {
            self.pre_verify_flat_gdp = Some(fc.gdp.clone());
            self.pre_verify_flat_offset = fc.offset();
        }
    }

    fn rollback(&mut self, accepted_drafts: usize, depth: usize) {
        if self.replay_err.is_some() {
            return;
        }
        let keep = accepted_drafts + 1;
        self.last_cycle_keep = keep;
        let discard = depth.saturating_sub(accepted_drafts);

        if self.is_paged {
            let verify_len = self.last_verify_ids.len();
            let res: Result<()> = (|| {
                let next_rec = if let Some(ref tape) = self.last_verify_tape {
                    let base_rec = self.inner.seq_recurrent.get(&self.seq_id).ok_or_else(|| {
                        Error::from_reason("nemochonk paged MTP rollback: missing GDP state")
                    })?;
                    let mut candidate = base_rec.clone();
                    let new_len = self.last_verify_start + keep;
                    tape.commit_lane_step(0, keep, &mut candidate, new_len)?;
                    Some(candidate)
                } else {
                    None
                };
                if discard > 0 {
                    let adapter = self.inner.paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("nemochonk paged MTP rollback: adapter missing")
                    })?;
                    adapter
                        .rollback_last_tokens_for(self.seq_id, discard as u32)
                        .map_err(Error::from_reason)?;
                }
                if let Some(rec) = next_rec {
                    self.inner.seq_recurrent.insert(self.seq_id, rec);
                    self.tape_committed = true;
                }
                Ok(())
            })();
            if let Err(e) = res {
                // Retract the full speculative verify window from the paged adapter so
                // KV and GDP stay aligned at `last_verify_start` (or invalidate the
                // sequence if retraction fails) BEFORE latching `replay_err`.
                let expected_pre_commit = self
                    .last_verify_start
                    .checked_add(verify_len)
                    .and_then(|v| u32::try_from(v).ok());
                let retracted = if verify_len > 0
                    && let Some(expected) = expected_pre_commit
                    && let Some(adapter) = self.inner.paged_adapter.as_mut()
                    && adapter.current_token_count_for(self.seq_id) == Some(expected)
                {
                    u32::try_from(verify_len)
                        .ok()
                        .and_then(|n| adapter.rollback_last_tokens_for(self.seq_id, n).ok())
                        .is_some()
                } else {
                    self.inner
                        .paged_adapter
                        .as_ref()
                        .and_then(|a| a.current_token_count_for(self.seq_id))
                        .is_some_and(|n| n as usize == self.last_verify_start)
                };
                if !retracted {
                    if let Some(adapter) = self.inner.paged_adapter.as_mut()
                        && adapter.block_table_for(self.seq_id).is_some()
                    {
                        let _ = adapter.release_request_for(self.seq_id);
                    }
                    self.inner.release_seq_state(self.seq_id);
                }
                self.last_verify_tape = None;
                self.last_verify_ids.clear();
                self.replay_err = Some(e);
            }
        } else if accepted_drafts < depth {
            // Flat rejection: rewind DSA slabs in O(1) via cursor `truncate` and restore
            // pre-verify GDP state; `restore_and_replay_main` replays `&replay_ids`.
            let res: Result<()> = (|| {
                let pre_gdp = self.pre_verify_flat_gdp.as_ref().ok_or_else(|| {
                    Error::from_reason(
                        "nemochonk flat MTP rollback: missing pre-verify GDP snapshot",
                    )
                })?;
                let target = self.pre_verify_flat_offset;
                let flat_cache = self.inner.flat_cache.as_mut().ok_or_else(|| {
                    Error::from_reason("nemochonk flat MTP rollback: flat_cache missing")
                })?;
                flat_cache.gdp = pre_gdp.clone();
                flat_cache.offset = target;
                for c in &mut flat_cache.dsa {
                    c.truncate(target)?;
                }
                Ok(())
            })();
            if let Err(e) = res {
                self.replay_err = Some(e);
            }
        }
    }

    fn restore_and_replay_main(
        &mut self,
        replay_ids: &[u32],
        _embedding: &Embedding,
    ) -> Result<()> {
        if let Some(e) = self.replay_err.take() {
            return Err(e);
        }
        if self.is_paged && self.tape_committed {
            // O(1) GDP tape commit already restored exact post-accept state.
            return Ok(());
        }
        if replay_ids.is_empty() {
            return Err(Error::from_reason(
                "nemochonk MTP restore_and_replay_main: empty replay prefix",
            ));
        }
        let flat_cache =
            self.inner.flat_cache.as_mut().ok_or_else(|| {
                Error::from_reason("nemochonk flat MTP replay: flat_cache missing")
            })?;
        let _ = forward_flat(&self.inner.weights, replay_ids, None, flat_cache)?;
        Ok(())
    }

    fn commit_mtp(
        &mut self,
        anchor: MtpCommitAnchor,
        seed_h: &MxArray,
        verify_hiddens: &MxArray,
        committed_ids: &[u32],
        _k_accepted: usize,
        _embedding: &Embedding,
    ) -> Result<()> {
        let m = committed_ids.len();
        if m == 0 {
            return Ok(());
        }
        let d_i64 = verify_hiddens.shape_at(2)?;
        let hidden_2d = match anchor {
            MtpCommitAnchor::IncludeAnchor => {
                let seed_2d = seed_h.reshape(&[1, d_i64])?;
                if m == 1 {
                    seed_2d
                } else {
                    let vh_prefix = verify_hiddens
                        .slice(&[0, 0, 0], &[1, (m - 1) as i64, d_i64])?
                        .reshape(&[(m - 1) as i64, d_i64])?;
                    MxArray::concatenate(&seed_2d, &vh_prefix, 0)?
                }
            }
            MtpCommitAnchor::SkipAlreadyCommittedAnchor => verify_hiddens
                .slice(&[0, 0, 0], &[1, m as i64, d_i64])?
                .reshape(&[m as i64, d_i64])?,
        };
        // Release the finished cycle's draft overlay before updating `committed_mtp`
        // so `committed_mtp`'s base slab refcount drops to 1 for in-place donation.
        self.draft_mtp.reset();
        self.committed_mtp.truncate(self.committed_len)?;
        forward_mtp_kv_only(
            &self.inner.weights,
            committed_ids,
            &hidden_2d,
            &mut self.committed_mtp,
        )?;
        self.committed_len += m;
        Ok(())
    }

    fn begin_cycle(&mut self, chained_anchor: bool) {
        let target = if chained_anchor {
            self.committed_len.saturating_sub(1)
        } else {
            self.committed_len
        };
        self.draft_mtp = self.committed_mtp.clone_snapshot();
        let _ = self.draft_mtp.truncate(target);
    }

    fn reserve_cycle_lookahead(&mut self, rows: usize) -> Result<bool> {
        if !self.is_paged || rows == 0 {
            return Ok(true);
        }
        let _gov_scope = self.inner.ensure_governor_scope();
        let adapter =
            self.inner.paged_adapter.as_mut().ok_or_else(|| {
                Error::from_reason("nemochonk paged MTP reserve: adapter missing")
            })?;
        match adapter.reserve_rows_for(self.seq_id, rows as u32) {
            Ok(_) => Ok(true),
            Err(err) if err.starts_with("context_length_exceeded:") => Ok(false),
            Err(err) => Err(Error::from_reason(err)),
        }
    }

    fn eval_step(&self, token: &MxArray, logits: &MxArray, budget_forced: bool) {
        if !self.is_paged {
            self.inner.async_eval_flat_caches();
        }
        self.async_eval_draft();
        token.eval();
        if budget_forced {
            logits.eval();
        }
    }

    fn eval_step_with_chained_hidden(&self, token: &MxArray, chained_h: &MxArray) {
        if !self.is_paged {
            self.inner.async_eval_flat_caches();
        }
        self.async_eval_draft();
        MxArray::async_eval_arrays(&[token, chained_h]);
    }

    fn rollback_unemitted(&mut self, unemitted: usize) {
        if unemitted == 0 {
            return;
        }
        let target_keep = self.last_cycle_keep.saturating_sub(unemitted);
        let new_len = self.last_verify_start + target_keep;
        if self.is_paged {
            let res: Result<()> = (|| {
                let next_rec = if target_keep > 0 {
                    if let Some(ref tape) = self.last_verify_tape {
                        let base_rec =
                            self.inner.seq_recurrent.get(&self.seq_id).ok_or_else(|| {
                                Error::from_reason(
                                    "nemochonk paged MTP unemitted rollback: missing GDP",
                                )
                            })?;
                        let mut candidate = base_rec.clone();
                        tape.commit_lane_step(0, target_keep, &mut candidate, new_len)?;
                        Some(candidate)
                    } else {
                        None
                    }
                } else {
                    self.pre_verify_gdp.clone()
                };
                if let Some(adapter) = self.inner.paged_adapter.as_mut() {
                    adapter
                        .rollback_last_tokens_for(self.seq_id, unemitted as u32)
                        .map_err(Error::from_reason)?;
                }
                if let Some(rec) = next_rec {
                    self.inner.seq_recurrent.insert(self.seq_id, rec);
                }
                Ok(())
            })();
            if let Err(e) = res {
                self.replay_err = Some(e);
            }
        } else {
            let res: Result<()> = (|| {
                let pre_gdp = self.pre_verify_flat_gdp.as_ref().ok_or_else(|| {
                    Error::from_reason(
                        "nemochonk flat MTP unemitted rollback: missing GDP snapshot",
                    )
                })?;
                let target = self.pre_verify_flat_offset;
                let flat_cache = self.inner.flat_cache.as_mut().ok_or_else(|| {
                    Error::from_reason("nemochonk flat MTP unemitted rollback: flat_cache missing")
                })?;
                flat_cache.gdp = pre_gdp.clone();
                flat_cache.offset = target;
                for c in &mut flat_cache.dsa {
                    c.truncate(target)?;
                }
                if target_keep > 0 {
                    let replay =
                        &self.last_verify_ids[..target_keep.min(self.last_verify_ids.len())];
                    let _ = forward_flat(&self.inner.weights, replay, None, flat_cache)?;
                }
                Ok(())
            })();
            if let Err(e) = res {
                self.replay_err = Some(e);
            }
        }
    }

    fn frontier(&self) -> Option<SpecFrontier> {
        if self.is_paged {
            let attn = self
                .inner
                .paged_adapter
                .as_ref()?
                .current_token_count_for(self.seq_id)? as u64;
            let rec = self
                .inner
                .seq_recurrent
                .get(&self.seq_id)
                .map(|s| s.seq_len as u64);
            Some(SpecFrontier {
                attn_tokens: attn,
                recurrent_tokens: rec,
            })
        } else {
            let flat_cache = self.inner.flat_cache.as_ref()?;
            Some(SpecFrontier {
                attn_tokens: flat_cache.offset() as u64,
                recurrent_tokens: Some(flat_cache.gdp.seq_len as u64),
            })
        }
    }

    fn take_rollback_error(&mut self) -> Option<Error> {
        self.replay_err.take()
    }

    fn take_replay_error(&mut self) -> Option<Error> {
        self.replay_err.take()
    }

    fn into_desynced(self) -> bool {
        // Both paged (O(1) tape) and flat (exact snapshot + short replay) rewind
        // both attention KV and GDP state to the exact emitted frontier.
        false
    }
}

// ===========================================================================
// ChatBackend implementation
// ===========================================================================

impl ChatBackend for NemoChonkInner {
    type Decode<'a>
        = NemoChonkFlatDecode<'a>
    where
        Self: 'a;

    const REASONING_CLOSE_TAG: &'static str = "[/THINK]";

    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        Ok(Arc::clone(&self.tokenizer))
    }

    fn family_name(&self) -> &'static str {
        "nemochonk"
    }

    fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
        Ok(self.eos_id())
    }

    fn uses_jinja_continuation(&self) -> bool {
        false
    }

    fn policy(&self) -> ThinkingPolicy {
        ThinkingPolicy::OpenTokenHonoring
    }

    fn generation_defaults(&self) -> Option<&ModelGenerationDefaults> {
        Some(&self.generation_defaults)
    }

    fn resolve_params(&self, config: &ChatConfig) -> ChatParams {
        let mut merged = config.clone();
        apply_generation_defaults(&mut merged, &self.generation_defaults);
        let mut p = extract_chat_params(&merged);
        if self.weights.mtp.is_some() {
            p.mtp_depth = match config.mtp_depth {
                Some(d) => (d.max(1) as usize).min(MAX_MTP_DEPTH),
                None => DEFAULT_MTP_DEPTH,
            };
        }
        p
    }

    fn prompt_prerenderer(&self) -> Option<PromptPrerenderer> {
        Some(PromptPrerenderer::new(
            Arc::clone(&self.tokenizer),
            PromptDialect::NemoChonk,
            false,
            Self::REASONING_CLOSE_TAG,
        ))
    }

    fn render_prompt_counted(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>, Option<PendingPromptParts>)> {
        if let Some(rendered) =
            tok.encode_tekken_chat_counted_with_breakpoints(messages, config, preserve_thinking)?
        {
            *self.pending_image_order.borrow_mut() =
                (!rendered.image_order.is_empty()).then_some(rendered.image_order);
            return Ok((
                rendered.tokens,
                rendered.prefix_breakpoints,
                rendered.prompt_parts,
            ));
        }
        *self.pending_image_order.borrow_mut() = None;
        let (tokens, parts) =
            tok.apply_chat_template_counted(messages, config, preserve_thinking)?;
        Ok((tokens, Vec::new(), parts))
    }

    fn render_prompt_with_breakpoints(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let (tokens, breakpoints, _) =
            self.render_prompt_counted(tok, messages, config, preserve_thinking)?;
        Ok((tokens, breakpoints))
    }

    fn render_prompt(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        let (tokens, _, _) =
            self.render_prompt_counted(tok, messages, config, preserve_thinking)?;
        Ok(tokens)
    }

    fn set_pending_prefix_breakpoints(&mut self, prompt_tokens: u32, breakpoints: &[u32]) {
        let seq_id = self.active_paged_seq;
        self.set_seq_prefix_breakpoints_inner(seq_id, prompt_tokens, breakpoints);
    }

    fn validate_image_messages_budget(&self, messages: &[ChatMessage]) -> Result<()> {
        if self.pending_image_order.borrow().is_none() {
            let order = chat_image_order_v15(messages);
            *self.pending_image_order.borrow_mut() = (!order.is_empty()).then_some(order);
        }
        Ok(())
    }

    fn context_window(&self) -> Option<u32> {
        Some(self.effective_window_tokens)
    }

    fn context_token_limit(&self) -> Option<usize> {
        Some(self.effective_window_tokens as usize)
    }

    fn eos_before_emit(&self) -> bool {
        true
    }

    fn stream_skip_special_tokens(&self) -> bool {
        false
    }

    fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
        match self.tokenizer.tekken() {
            Some(tekken) => Box::new(MistralStreamEmitter::with_tekken(tekken)),
            None => Box::new(MistralStreamEmitter::new()),
        }
    }

    fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
        let raw_text = args.tokenizer.decode_sync(args.generated_tokens, false)?;
        let parsed = match args.tokenizer.tekken() {
            Some(tekken) => parse_mistral_tokens(tekken, args.generated_tokens),
            None => parse_mistral_output(&raw_text),
        };
        let reasoning_tokens = count_mistral_reasoning_tokens(args.generated_tokens) as u32;
        let finish_reason = if args.finish_reason == "stop"
            && parsed.tool_calls.iter().any(|tc| tc.status == "ok")
        {
            "tool_calls".to_string()
        } else {
            args.finish_reason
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

    fn execution_plan(&self) -> ExecutionPlan {
        let media = if self.weights.vision.is_some() {
            MediaPlan::with_backend_validation(MediaCapabilities::IMAGES, MediaCapabilities::IMAGES)
        } else {
            MediaPlan::NONE
        };
        let paged_active = self.has_kv_pool() && !self.force_serial;
        let paged_attention = paged_active.then_some(PagedAttentionPlan {
            supports_delta: true,
        });
        let speculative = self.weights.mtp.as_ref().map(|_| SpeculativePlan {
            kind: SpeculativeKind::NativeMtp,
            supported_input_media: MediaCapabilities::NONE,
            supported_context_media: MediaCapabilities::NONE,
            supports_paged_attention: paged_active,
            supports_streaming: true,
        });
        ExecutionPlan {
            media,
            paged_attention,
            speculative,
        }
    }

    fn cached_token_history(&self) -> &[u32] {
        &self.cached_token_history
    }

    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        if matches!(scope, ResetScope::Command) {
            if let Some(adapter) = self.paged_adapter.as_mut() {
                if let Err(err) = drain_paged_writes_before_release(adapter) {
                    tracing::warn!(
                        target: "mlx_core::nemochonk",
                        error = %err,
                        "NemoChonk reset_caches: pending paged KV write drain failed before full cache reset; discarding"
                    );
                }
            } else {
                synchronize_gpu_streams_if_available();
            }
        }
        self.reset_or_drop_flat_cache()?;
        self.flat_caches_desynced = false;
        self.cached_token_history.clear();
        *self.pending_image_order.borrow_mut() = None;
        if matches!(scope, ResetScope::Command) {
            self.turn_explicit_max_new_tokens = None;
            self.pending_ssd_wave_sel_next.clear();
            self.pending_ssd_wave_pinned_block = None;
            self.ssd_kv_decode_step = 0;
            if self.ssd_kv.is_some() || self.paged_restore_pending {
                self.deactivate_ssd_kv_and_restore_paged()?;
            }
            self.block_table_cache = NemoChonkBlockTableCache::default();
            self.prefill_block_table_cache = NemoChonkBlockTableCache::default();
            self.pending_verify_pool_snapshot = None;
            self.pending_solo_verify = None;
            self.pending_mtp_seed = None;
            self.prefill_runs.clear();
            self.seq_recurrent.clear();
            self.seq_mtp.clear();
            self.pending_verify.clear();
            self.seq_published_rows.clear();
            self.seq_cache_salts.clear();
            self.seq_reuse_cache.clear();
            self.seq_prompt_lens.clear();
            self.seq_static_breaks.clear();
            self.seq_dynamic_breaks.clear();
            self.seq_prefill_anchor.clear();
            self.seq_boundary_candidate.clear();
            self.pending_prefill_publishes.clear();
            self.open_turns.clear();
            self.active_scheduled_seqs.clear();
            self.clear_all_seq_used_states();
            self.clear_disk_flush_deferred();
            self.last_prefill_slice_synced = false;
            #[cfg(any(test, feature = "test-hooks"))]
            self.recorded_prefill_chunk_ranges.clear();
            if self.warmup_active {
                self.state_counters = NemoChonkStateCounters::default();
                self.prefill_ms_per_block_tok = None;
            }
            if let Some(disk) = self.disk.as_mut() {
                disk.reset();
            }
            self.states.clear();
            self.sync_state_marks_impl();
            if let Some(adapter) = self.paged_adapter.as_mut() {
                let _ = adapter.release_request_and_purge_prefix_cache();
            }
            if !self.warmup_active {
                self.release_idle_vmm_pool_extents();
            }
            self.publish_disk_progress_to_governor(false);
            if !self.warmup_active
                && !crate::accelerator::host_has_metal()
                && crate::accelerator::cuda_ops_available()
            {
                unsafe {
                    mlx_sys::mlx_cuda_release_static_workspaces();
                }
                let _ = crate::array::trim_cuda_cache_on_reset();
            }
        }
        Ok(())
    }

    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        let Some(flat_cache) = self.flat_cache.as_ref() else {
            return 0;
        };
        if !reuse_cache
            || self.cached_token_history.is_empty()
            || flat_cache.offset() != self.cached_token_history.len()
        {
            return 0;
        }
        let h_len = self.cached_token_history.len();
        if tokens.len() > h_len && tokens[..h_len] == self.cached_token_history[..] {
            h_len
        } else {
            0
        }
    }

    fn flat_caches_desynced(&self) -> bool {
        self.flat_caches_desynced
    }

    fn clear_flat_caches_desynced(&mut self) {
        self.flat_caches_desynced = false;
    }

    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        if !args.reuse_cache {
            self.cached_token_history.clear();
            return;
        }
        save_history_tokens(
            &mut self.cached_token_history,
            args.is_delta,
            args.save_tokens,
            args.generated_tokens,
            /* drop_last */ true,
        );
    }

    fn eval_caches(&self) -> Result<()> {
        self.async_eval_flat_caches();
        Ok(())
    }

    fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.turn_cancel = flag;
    }

    fn wired_limit_bytes(&self) -> Option<usize> {
        self.wired_limit_bytes_val
            .and_then(|b| usize::try_from(b).ok())
    }

    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        let (logits, _h) = self.flat_prefill_internal(prompt_tokens, None, stream, false)?;
        Ok(logits)
    }

    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        Ok(NemoChonkFlatDecode { inner: self })
    }

    fn run_paged_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        let explicit_max_new = args
            .config
            .explicit_max_new_tokens()
            .filter(|&m| m > 0)
            .map(|m| m as usize);
        let will_use_ssd_kv = self.turn_needs_ssd_kv(args.tokens.len(), explicit_max_new);
        if !will_use_ssd_kv && (self.ssd_kv.is_some() || self.paged_restore_pending) {
            self.deactivate_ssd_kv_and_restore_paged()?;
        }

        self.turn_explicit_max_new_tokens = explicit_max_new;
        let res = if will_use_ssd_kv {
            let max_output =
                context_output_budget(args.tokens.len(), self.effective_window_tokens)?;
            let mut clamped_params = args.params.clone();
            clamped_params.max_new_tokens = clamped_params
                .max_new_tokens
                .min(i32::try_from(max_output).unwrap_or(i32::MAX));
            let mut clamped_config = args.config.clone();
            if clamped_config.max_new_tokens.is_none() {
                clamped_config.max_new_tokens_is_default = Some(true);
            }
            clamped_config.max_new_tokens = Some(clamped_params.max_new_tokens);
            let mut plan = args.plan;
            if matches!(
                plan.decoder,
                DecoderPlan::Speculative(SpeculativeKind::NativeMtp)
            ) {
                plan.decoder = DecoderPlan::Autoregressive;
            }
            let mut ssd_args = WholeTurnArgs {
                tokens: args.tokens,
                tokenizer: args.tokenizer,
                eos_id: args.eos_id,
                config: &clamped_config,
                params: &clamped_params,
                thinking: args.thinking,
                plan,
                sink: args.sink,
                cancelled: args.cancelled,
                media: args.media,
            };
            crate::engine::paged_turn::run_paged_turn(self, &mut ssd_args)
        } else if self.ssd_kv_plan.is_some() {
            let max_output = context_output_budget(args.tokens.len(), self.physical_window_tokens)?;
            let mut clamped_params = args.params.clone();
            clamped_params.max_new_tokens = clamped_params
                .max_new_tokens
                .min(i32::try_from(max_output).unwrap_or(i32::MAX));
            let mut clamped_config = args.config.clone();
            if clamped_config.max_new_tokens.is_none() {
                clamped_config.max_new_tokens_is_default = Some(true);
            }
            clamped_config.max_new_tokens = Some(clamped_params.max_new_tokens);
            let mut ram_args = WholeTurnArgs {
                tokens: args.tokens,
                tokenizer: args.tokenizer,
                eos_id: args.eos_id,
                config: &clamped_config,
                params: &clamped_params,
                thinking: args.thinking,
                plan: args.plan,
                sink: args.sink,
                cancelled: args.cancelled,
                media: args.media,
            };
            crate::engine::paged_turn::run_paged_turn(self, &mut ram_args)
        } else {
            crate::engine::paged_turn::run_paged_turn(self, args)
        };
        self.turn_explicit_max_new_tokens = None;
        res
    }

    fn run_speculative_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        run_flat_mtp_turn(self, args)
    }

    fn run_multimodal_turn_owned(
        &mut self,
        args: WholeTurnArgs<'_>,
        images: Vec<Vec<u8>>,
    ) -> Result<TurnOutput> {
        let image_order = self.pending_image_order.borrow_mut().take();
        let is_cancelled = |turn_cancel: &Option<Arc<AtomicBool>>| -> bool {
            args.cancelled.is_some_and(|f| f.load(Ordering::Relaxed))
                || turn_cancel
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Relaxed))
        };
        // Check cancellation upfront before running ViT or touching any session/cache state.
        if is_cancelled(&self.turn_cancel) {
            return Err(Error::from_reason(PREFILL_CANCELLED));
        }

        // Enforce `physical_window_tokens` upfront before running ViT or touching caches:
        // flat multimodal prefill holds full KV in VRAM and cannot spill to SSD-KV.
        let max_output = context_output_budget(args.tokens.len(), self.physical_window_tokens)?;
        let clamped_max_new_tokens = args
            .params
            .max_new_tokens
            .min(i32::try_from(max_output).unwrap_or(i32::MAX));

        if self.weights.vision.is_none() {
            return Err(Error::from_reason(
                "NemoChonk: image inputs require a loaded vision encoder",
            ));
        }
        if self.weights.config.vision_encoder.is_none() {
            return Err(Error::from_reason(
                "NemoChonk: vision_encoder config missing",
            ));
        }

        let images = match image_order {
            Some(order) => apply_image_order(images, &order)?,
            None => images,
        };

        // Release any active SSD-KV pool upfront before ViT encoding and flat KV
        // allocation so multimodal prefill never overlaps with SSD-KV VRAM planes.
        if self.ssd_kv.is_some() || self.paged_restore_pending {
            self.deactivate_ssd_kv_and_restore_paged()?;
        }

        let vision_w = self.weights.vision.as_ref().ok_or_else(|| {
            Error::from_reason("NemoChonk: image inputs require a loaded vision encoder")
        })?;
        let vcfg = self
            .weights
            .config
            .vision_encoder
            .as_ref()
            .ok_or_else(|| Error::from_reason("NemoChonk: vision_encoder config missing"))?;

        let generation_start = args.params.report_performance.then(Instant::now);
        let mut first_token_instant: Option<Instant> = None;

        // Preprocess & encode all attached images through Pixtral ViT + spatial merger.
        let mut pixel_tensors = Vec::with_capacity(images.len());
        for img_bytes in &images {
            if is_cancelled(&self.turn_cancel) {
                return Err(Error::from_reason(PREFILL_CANCELLED));
            }
            let (pixels, _w_tok, _h_tok) = preprocess_mistral_image(img_bytes, vcfg)?;
            pixel_tensors.push(pixels);
        }
        let merged_embeds = {
            let _cuda_graphs_guard = crate::accelerator::CudaGraphsGuard::disable_for_prefill();
            let vision_embeds =
                encode_images(vision_w, vcfg, self.weights.config.norm_eps, &pixel_tensors)?;

            // Embed prompt token IDs and scatter vision embeddings onto `[IMG]` positions.
            let ids_i32: Vec<i32> = args.tokens.iter().map(|&t| t as i32).collect();
            let ids_arr = MxArray::from_int32(&ids_i32, &[ids_i32.len() as i64])?;
            let text_embeds = self.weights.tok_embeddings.take(&ids_arr, 0)?;
            merge_image_embeddings(
                args.tokens,
                &text_embeds,
                &vision_embeds,
                vcfg.image_token_id,
            )?
        };

        // Re-check cancellation before touching `flat_cache`. Preserve prior
        // `cached_token_history` and any warm paged owner state until commit so a
        // cancelled or pre-commit-failed image follow-up never erases the session
        // (in either serial/flat mode or paged owner barrier mode).
        if is_cancelled(&self.turn_cancel) {
            return Err(Error::from_reason(PREFILL_CANCELLED));
        }

        // Reset transient flat cache for a clean multimodal prefill.
        self.reset_flat_cache_for_turn()?;

        let tokenizer = Arc::clone(&self.tokenizer);
        let p = args.params;
        let max_new_tokens = clamped_max_new_tokens;
        let eos_id = args.eos_id;
        let extra_eos_ids = self.extra_eos_ids();
        let eos_before_emit = self.eos_before_emit();
        let close = self.think_end_for_turn(args.config, &tokenizer);
        let mut reasoning_tracker = ReasoningTracker::from_setup(&args.thinking, &close);
        let stream_skip_special = self.stream_skip_special_tokens();
        let mut turn_streaming = args.sink.map(|_| {
            TurnStreaming::new(
                self,
                tokenizer.as_ref(),
                args.thinking.enabled,
                stream_skip_special,
            )
        });
        let turn_token_observer = self.turn_token_observer();

        let generation_stream = Stream::generation();
        let _wired_ctx = self
            .wired_limit_bytes()
            .map(|bytes| WiredLimitContext::new(bytes, vec![generation_stream]));

        let mut profiler = DecodeProfiler::new_for_turn(
            "nemochonk_multimodal",
            self.family_name(),
            p.perf_metrics,
            p.report_performance,
        );
        profiler.set_prompt_tokens(args.tokens.len() as u32);
        profiler.snapshot_memory_before();

        let mut token_history = args.tokens.to_vec();
        let mut generated_tokens = Vec::with_capacity(generated_capacity_hint(max_new_tokens));
        let mut finish_reason = String::from("length");

        let run_res: Result<()> = (|| {
            if is_cancelled(&self.turn_cancel) {
                return Err(Error::from_reason(PREFILL_CANCELLED));
            }
            profiler.begin_prefill();
            let (last_logits, _h) = self.flat_prefill_internal(
                args.tokens,
                Some(&merged_embeds),
                generation_stream,
                false,
            )?;
            profiler.end_prefill();

            let y = {
                let _stream_ctx = StreamContext::new(generation_stream);
                let last_logits = apply_all_penalties_with_prompt_len(
                    last_logits,
                    &token_history,
                    token_history.len(),
                    p,
                )?;
                let last_logits = apply_suppressed_open_token(last_logits, &reasoning_tracker)?;
                let y = sampling::sample(&last_logits, p.sampling_config)?;
                MxArray::eval_arrays_with_context(
                    &[&y],
                    "nemochonk multimodal: first-token sample",
                )?;
                synchronize_stream_checked(
                    generation_stream,
                    "nemochonk multimodal: first-token sync",
                )?;
                y
            };
            self.async_eval_flat_caches();
            if p.report_performance {
                first_token_instant = Some(Instant::now());
            }

            {
                let turn_setup = TurnSetup {
                    params: p,
                    is_delta: false,
                    total_seq_len: args.tokens.len(),
                };
                let mut step = ChatBackend::begin_decode(self, &turn_setup)?;
                let streaming_ctx = turn_streaming
                    .as_mut()
                    .and_then(|ts| ts.ctx(args.sink, args.cancelled));
                run_decode_loop(
                    &mut step,
                    crate::engine::decode::DecodeLoopArgs {
                        y,
                        params: p,
                        reasoning_tracker: &mut reasoning_tracker,
                        profiler: &mut profiler,
                        max_new_tokens,
                        eos_id,
                        extra_eos_ids: &extra_eos_ids,
                        eos_before_emit,
                        generated_tokens: &mut generated_tokens,
                        token_history: &mut token_history,
                        finish_reason: &mut finish_reason,
                        first_token_instant: &mut first_token_instant,
                        report_perf: p.report_performance,
                        generation_stream,
                        cancel_flag: args.cancelled,
                        turn_token_observer,
                    },
                    streaming_ctx,
                )?;
                step.end_decode()?;
            }
            Ok(())
        })();
        // Release transient flat multimodal KV/GDP buffers immediately: subsequent
        // multimodal continuations replay the full transcript with image embeddings,
        // and dropping/resetting `flat_cache` guarantees `verify_cache_prefix` never reuses
        // image-conditioned KV for a plain-text flat turn.
        let flat_reset_ok = self.reset_or_drop_flat_cache().is_ok();
        if !flat_reset_ok {
            self.flat_caches_desynced = true;
        }
        run_res?;

        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(flag) = self.multimodal_cancel_before_commit.take() {
            flag.store(true, Ordering::Relaxed);
        }

        // For a cancelled sync turn, `sync_turn_reply` rejects with
        // `CHAT_SESSION_CANCELLED` and discards `TurnOutput`; recheck live
        // cancellation flags before commit so a cancellation arriving after
        // the final decode poll leaves the prior committed session history and
        // warm paged owner state untouched.
        let should_commit = args.sink.is_some()
            || (finish_reason != "cancelled" && !is_cancelled(&self.turn_cancel));
        if !should_commit {
            return Err(Error::from_reason(
                crate::engine::session::CHAT_SESSION_CANCELLED,
            ));
        }

        // Commit point: release any stale pre-image paged request belonging to this
        // owner so a later text turn cannot match pre-image paged KV (other sequences'
        // paged KV stays untouched), then persist committed session history when
        // `reuse_cache` is enabled so both `has_live_session()` and
        // `execute_exclusive_owner_barrier` retain the owner session for follow-ups.
        let active_seq = self.active_paged_seq;
        if self.ssd_kv.is_some() || self.paged_restore_pending {
            let _ = self.deactivate_ssd_kv_and_restore_paged();
        }
        if let Some(adapter) = self.paged_adapter.as_mut()
            && adapter.block_table_for(active_seq).is_some()
        {
            let _ = adapter.release_request_for(active_seq);
        }
        self.release_seq_state(active_seq);
        if flat_reset_ok {
            self.flat_caches_desynced = false;
        }

        self.save_cache_state(SaveStateArgs {
            reuse_cache: p.reuse_cache,
            is_delta: false,
            has_images: true,
            generated_tokens: &generated_tokens,
            finish_reason: &finish_reason,
            save_tokens: args.tokens,
            save_expanded_tokens: None,
            image_cache_key: 0,
        });

        if let (Some(sink), Some(ts)) = (args.sink, turn_streaming.as_mut()) {
            let full_text = tokenizer
                .decode_sync(&generated_tokens, stream_skip_special)
                .unwrap_or_default();
            ts.flush_residual(&full_text, p.include_reasoning, sink);
        }

        let performance = p
            .report_performance
            .then(|| {
                compute_performance_metrics(
                    generation_start,
                    first_token_instant,
                    args.tokens.len(),
                    generated_tokens.len(),
                )
                .map(|mut m| {
                    profiler.fill_request_perf_metrics(&mut m);
                    m
                })
            })
            .flatten();

        let think_end_str = close.think_end_str.clone();
        let mut result = self.finalize_turn(FinalizeArgs {
            tokenizer: &tokenizer,
            generated_tokens: &generated_tokens,
            finish_reason,
            think_end_id: close.think_end_id,
            think_end_str: think_end_str.as_deref(),
            think_end_extra_ids: &close.think_end_extra_ids,
            performance,
            include_reasoning: p.include_reasoning,
            thinking_enabled: args.thinking.enabled,
            prompt_tokens: args.tokens.len() as u32,
            reasoning: reasoning_tracker.outcome(),
        })?;
        result.cached_tokens = 0;

        if let (Some(sink), Some(ts)) = (args.sink, turn_streaming.as_mut()) {
            ts.emitter.finish(&result, sink);
            Ok(TurnOutput::Streamed)
        } else {
            Ok(TurnOutput::Complete(Box::new(result)))
        }
    }
}

// ===========================================================================
// PagedBackend implementation
// ===========================================================================

impl PagedBackend for NemoChonkInner {
    type PagedDecode<'a>
        = PagedStepper<NemoChonkPagedStep<'a>>
    where
        Self: 'a;
    type PrefixState = NemoChonkPrefixInfo;

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        reuse_cache: bool,
        _block_size: usize,
        _extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        let seq = self.active_paged_seq;
        self.preserve_warm_paged_on_abort = false;
        let owner_history = self.cached_token_history.clone();
        let explicit_max_new = self.turn_explicit_max_new_tokens;
        if self.turn_needs_ssd_kv(plan.len(), explicit_max_new) {
            if plan.is_empty() {
                if self.ssd_kv.is_none() && self.paged_adapter.is_some() {
                    self.preserve_warm_paged_on_abort = true;
                }
                return Err(Error::from_reason("nemochonk: empty prompt tokens"));
            }
            if plan.len() > self.effective_window_tokens as usize {
                if self.ssd_kv.is_none() && self.paged_adapter.is_some() {
                    self.preserve_warm_paged_on_abort = true;
                }
                return Err(Error::from_reason(format!(
                    "context_length_exceeded: prompt ({}) exceeds effective context window ({})",
                    plan.len(),
                    self.effective_window_tokens
                )));
            }
            let warm_candidate = reuse_cache
                && !owner_history.is_empty()
                && plan.len() > owner_history.len()
                && plan.starts_with(&owner_history)
                && if let Some(pool) = self.ssd_kv.as_ref() {
                    self.ssd_kv_owner == Some((seq, cache_salt))
                        && pool.check_health().is_ok()
                        && pool.request_tokens() == owner_history.as_slice()
                        && self
                            .seq_recurrent
                            .get(&seq)
                            .is_some_and(|r| r.seq_len == owner_history.len())
                } else {
                    self.paged_adapter.as_ref().is_some_and(|a| {
                        a.request_cache_salt_for(seq) == Some(cache_salt)
                            && a.current_token_count_for(seq)
                                .is_some_and(|n| n as usize == owner_history.len())
                            && a.request_tokens_for(seq)
                                .is_some_and(|toks| toks == owner_history.as_slice())
                    }) && self
                        .seq_recurrent
                        .get(&seq)
                        .is_some_and(|r| r.seq_len == owner_history.len())
                };
            let preserved = self.activate_ssd_kv(seq, cache_salt, warm_candidate)?;
            if preserved {
                let cached = self
                    .ssd_kv
                    .as_ref()
                    .map_or(0, |pool| pool.request_tokens().len());
                if cached > 0
                    && cached < plan.len()
                    && self
                        .ssd_kv
                        .as_ref()
                        .is_some_and(|pool| plan.starts_with(pool.request_tokens()))
                {
                    return Ok(NemoChonkPrefixInfo {
                        effective_cached_prefix_len: cached,
                        suffix_len: plan.len() - cached,
                        full_tokens: plan.to_vec(),
                        cache_salt,
                        state_aligned: true,
                        match_source: "warm_live",
                    });
                }
                // Guard fallback: if warm tokens somehow diverged, reset clean to 0.
                let _ = self.activate_ssd_kv(seq, cache_salt, false)?;
            }
            self.reset_seq_recurrent(seq)?;
            return Ok(NemoChonkPrefixInfo {
                effective_cached_prefix_len: 0,
                suffix_len: plan.len(),
                full_tokens: plan.to_vec(),
                cache_salt,
                state_aligned: true,
                match_source: "none",
            });
        }
        if self.ssd_kv.is_some() || self.paged_restore_pending {
            self.deactivate_ssd_kv_and_restore_paged()?;
        }
        self.prime_prefix_state_for(seq, plan, &owner_history, reuse_cache, cache_salt, true)
    }

    fn paged_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        stream: Stream,
    ) -> Result<MxArray> {
        if suffix_tokens.is_empty() {
            return Err(Error::from_reason(
                "nemochonk paged_prefill called with empty suffix",
            ));
        }
        let seq = self.active_paged_seq;
        let start = prefix.effective_cached_prefix_len;
        let end = start + suffix_tokens.len();
        if self.ssd_kv.is_some() {
            return self.ssd_kv_prefill_range(seq, &prefix.full_tokens, start, end, stream);
        }
        self.paged_prefill_range(
            seq,
            &prefix.full_tokens,
            start,
            end,
            prefix.cache_salt,
            stream,
            true,
            true,
        )?
        .ok_or_else(|| Error::from_reason("nemochonk paged_prefill produced no logits"))
    }

    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        let seq = self.active_paged_seq;
        self.drain_pending_prefill_publishes(Some(seq));
        Ok(PagedStepper(NemoChonkPagedStep { inner: self }))
    }

    fn admit_paged_speculative_decode(&mut self, params: &ChatParams) -> Result<bool> {
        let seq = self.active_paged_seq;
        self.drain_pending_prefill_publishes(Some(seq));
        if self.ssd_kv.is_some() || self.weights.mtp.is_none() || self.paged_adapter.is_none() {
            return Ok(false);
        }
        let lookahead = (params.mtp_depth.clamp(1, MAX_MTP_DEPTH) + 1) as u32;
        let _gov_scope = self.ensure_governor_scope();
        let adapter = self.paged_adapter.as_mut().ok_or_else(|| {
            Error::from_reason("nemochonk: paged adapter missing in admit_paged_speculative_decode")
        })?;
        match adapter.reserve_rows_for(seq, lookahead) {
            Ok(_) => Ok(true),
            Err(err) if err.starts_with("context_length_exceeded:") => Ok(false),
            Err(err) => Err(Error::from_reason(err)),
        }
    }

    fn run_paged_speculative_decode(
        &mut self,
        args: PagedSpeculativeArgs<'_, '_, '_>,
    ) -> Result<()> {
        let seq = self.active_paged_seq;
        let mtp_layers = self
            .weights
            .mtp
            .as_ref()
            .map_or(1, |m| m.layers.len().max(1));
        let use_fp8_index = self.mtp_uses_fp8_index();
        let mtp_state = self
            .seq_mtp
            .remove(&seq)
            .map(|l| l.mtp_state)
            .unwrap_or_else(|| NemoChonkMtpState::new_with_index_mode(mtp_layers, use_fp8_index));
        let committed_len = mtp_state.committed_len();

        self.pending_mtp_seed = Some(ExclusiveMtpSeed {
            mtp_state,
            committed_len,
            is_paged: true,
            seq_id: seq,
        });

        let depth = args.params.mtp_depth.clamp(1, MAX_MTP_DEPTH);
        let mut rng = rand::rng();
        let _outcome = run_mtp_turn(
            self,
            &mut rng,
            MtpTurnArgs {
                y: args.y,
                depth,
                params: args.params,
                reasoning_tracker: args.reasoning_tracker,
                profiler: args.profiler,
                max_new_tokens: args.max_new_tokens,
                eos_id: args.eos_id,
                generated_tokens: args.generated_tokens,
                token_history: args.token_history,
                finish_reason: args.finish_reason,
                first_token_instant: args.first_token_instant,
                report_perf: args.report_perf,
                generation_stream: args.generation_stream,
                prompt_hidden: None,
                prompt_hidden_ids: None,
                cancel_flag: args.cancel_flag,
            },
            args.streaming,
        )?;
        Ok(())
    }

    fn reconcile_paged_request_tokens(
        &mut self,
        prompt_len: usize,
        generated: &[u32],
        _keep_all: bool,
    ) -> bool {
        let seq = self.active_paged_seq;
        // AlwaysDrop policy: final sampled token is never forwarded into cache.
        let target_len = prompt_len + generated.len().saturating_sub(1);
        if let Some(pool) = self.ssd_kv.as_ref() {
            return pool.check_health().is_ok() && pool.request_tokens().len() == target_len;
        }
        let Some(adapter) = self.paged_adapter.as_mut() else {
            return true;
        };
        let Some(current) = adapter.current_token_count_for(seq).map(|n| n as usize) else {
            return true;
        };
        if current > target_len {
            let surplus = (current - target_len) as u32;
            adapter.rollback_last_tokens_for(seq, surplus).is_ok()
        } else {
            true
        }
    }

    fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64) {
        let host_has_metal = self.effective_host_has_metal();
        let is_test_build = self.effective_is_test_build();
        self.finalize_paged_turn_with_env(reuse_cache, cache_salt, host_has_metal, is_test_build);
    }

    fn save_paged_history(
        &mut self,
        save_tokens: &[u32],
        generated: &[u32],
        _keep_all: bool,
        reuse_cache: bool,
    ) -> Result<()> {
        if !reuse_cache {
            self.cached_token_history.clear();
            return Ok(());
        }
        save_history_tokens(
            &mut self.cached_token_history,
            false,
            save_tokens,
            generated,
            /* drop_last */ true,
        );
        Ok(())
    }

    fn abort_paged_turn(&mut self) {
        let seq = self.active_paged_seq;
        let preserve_warm_paged = std::mem::take(&mut self.preserve_warm_paged_on_abort);
        self.turn_explicit_max_new_tokens = None;
        self.pending_ssd_wave_sel_next.clear();
        self.pending_ssd_wave_pinned_block = None;
        self.ssd_kv_decode_step = 0;
        self.open_turns.remove(&seq);
        self.active_scheduled_seqs.remove(&seq);
        self.last_prefill_slice_synced = false;
        self.rollback_paused_prefill(seq);
        if self.ssd_kv.is_some() || self.paged_restore_pending {
            self.release_seq_state(seq);
            self.cached_token_history.clear();
            let _ = self.deactivate_ssd_kv_and_restore_paged();
            return;
        }
        if preserve_warm_paged {
            self.flush_deferred_disk_if_idle();
            return;
        }
        if let Some(adapter) = self.paged_adapter.as_mut() {
            let _ = adapter.release_request_for(seq);
        }
        self.release_seq_state(seq);
        self.cached_token_history.clear();
        self.flush_deferred_disk_if_idle();
    }
}

// ===========================================================================
// HybridSchedulerBackend implementation (Multi-lane Batching + Scheduled MTP)
// ===========================================================================

impl HybridSchedulerBackend for NemoChonkInner {
    type FamilyCommand = std::convert::Infallible;
    type RestoreTicket = NoRestoreTicket;
    type OwnerState = Vec<u32>;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;

    const SCHEDULER_NAME: &'static str = "NemoChonk";

    fn wired_residency(&self) -> Option<Arc<WiredResidency>> {
        self.wired_residency.clone()
    }

    fn reclaims_in_order(&self) -> bool {
        self.memory_registration.is_some()
    }

    fn memory_model(&self) -> u64 {
        self.memory_registration
            .as_ref()
            .map_or(0, ModelGuard::model_id)
    }

    fn memory_governor(&self) -> Option<&'static Governor> {
        self.memory_registration.as_ref().map(ModelGuard::governor)
    }

    fn sync_state_marks(&mut self) {
        self.sync_state_marks_impl();
    }

    fn set_active_scheduled_seqs(&mut self, active: &[SeqId]) {
        self.active_scheduled_seqs.clear();
        self.active_scheduled_seqs.extend(active.iter().copied());
    }

    fn victim_units(&self, query: &VictimQuery, kept: &[u32]) -> UnitRuns {
        self.nemochonk_victim_units(query, kept)
    }

    fn take_victim(&mut self, query: &VictimQuery, victim: &Victim, kept: &[u32]) -> LedgerTaken {
        self.nemochonk_take_victim(query, victim, kept)
    }

    fn memory_accounts(&self) -> Option<MemoryAccounts> {
        self.nemochonk_memory_accounts()
    }

    fn dflash2_state_status(&self) -> Option<DFlash2StateStatus> {
        self.nemochonk_state_status()
    }

    fn hold_state_tier(&mut self) -> Option<HeldTier> {
        self.paged_adapter.as_ref()?;
        self.warmup_active = true;
        let mut stand_in = NemoChonkStateStore::new(self.paged_block_size);
        if let Some(saved) = self.saved_pool_init.as_ref() {
            stand_in.share_recency(Arc::clone(&saved.recency));
        }
        let disk = self.disk.take();
        let cold = self
            .paged_adapter
            .as_mut()
            .and_then(PagedKVCacheAdapter::take_cold_tier);
        let states = std::mem::replace(&mut self.states, stand_in);
        let counters = std::mem::take(&mut self.state_counters);
        let prefill_rate = self.prefill_ms_per_block_tok.take();
        self.sync_state_marks_impl();
        Some(HeldTier::new(HeldNemoChonkTier {
            disk,
            cold,
            states,
            counters,
            prefill_rate,
        }))
    }

    fn release_state_tier(&mut self, held: HeldTier) {
        self.warmup_active = false;
        let Some(HeldNemoChonkTier {
            disk,
            cold,
            states,
            counters,
            prefill_rate,
        }) = held.downcast::<HeldNemoChonkTier>()
        else {
            return;
        };
        self.disk = disk;
        self.states = states;
        self.state_counters = counters;
        self.prefill_ms_per_block_tok = prefill_rate;
        if let (Some(cold), Some(adapter)) = (cold, self.paged_adapter.as_mut()) {
            adapter.set_cold_tier(cold);
        }
        self.sync_state_marks_impl();
    }

    fn token_vocab_size(&self) -> u32 {
        let model_vocab = self.weights.config.vocab_size.min(u32::MAX as usize) as u32;
        let tok_vocab = self.tokenizer.vocab_size();
        model_vocab.min(tok_vocab).max(1)
    }

    fn retained_state_entries(&self) -> usize {
        self.states.entries().count()
    }

    fn per_sequence_entries(&self) -> usize {
        self.paged_adapter
            .as_ref()
            .map_or(0, PagedKVCacheAdapter::per_sequence_entries)
            + self.seq_recurrent.len()
            + self.seq_mtp.len()
            + self.pending_verify.len()
            + usize::from(self.pending_solo_verify.is_some())
            + self.prefill_runs.len()
            + self.open_turns.len()
            + self.active_scheduled_seqs.len()
            + self.seq_published_rows.len()
            + self.seq_cache_salts.len()
            + self.seq_reuse_cache.len()
            + self.seq_prompt_lens.len()
            + self.seq_static_breaks.len()
            + self.seq_dynamic_breaks.len()
            + self.seq_prefill_anchor.len()
            + self.seq_boundary_candidate.len()
            + self.pending_prefill_publishes.len()
            + self.seq_used_state_block.len()
    }

    fn claim_step_rows(state: &mut HybridSchedulerState<Self>, plan: &StepPlan) -> StepClaims {
        for row in &plan.rows {
            state.inner.active_scheduled_seqs.insert(row.seq_id);
        }
        if state.inner.reclaims_in_order() {
            state.claim_rows_in_order(plan)
        } else {
            StepClaims::granted(plan)
        }
    }

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.paged_adapter.as_ref()
    }

    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.paged_adapter.as_mut()
    }

    fn ownerless_session_in_owner_tables(&self) -> bool {
        true
    }

    fn scheduler_capacity(&self) -> usize {
        self.max_lanes.max(1) as usize
    }

    fn scheduler_books_on_demand(&self) -> bool {
        true
    }

    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        PREFILL_CHUNK_TOKENS as u32
    }

    fn scheduler_whole_prompt_prefill(&self, prompt_tokens: u32, cached_prefix: u32) -> bool {
        self.paged_adapter.is_some() && self.open_turns.len() <= 1 && prompt_tokens > cached_prefix
    }

    fn scheduler_prefill_ends(
        &self,
        _seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Option<Vec<u32>> {
        if self.scheduler_whole_prompt_prefill(prompt_tokens, cached_prefix) {
            return Some(vec![prompt_tokens]);
        }
        compute_scheduler_prefill_ends(prompt_tokens, cached_prefix)
    }

    fn measured_prefill_cut(&self) -> Option<MeasuredConfig> {
        let native_window = self
            .weights
            .config
            .max_position_embeddings
            .min(u32::MAX as usize) as u32;
        Some(MeasuredConfig {
            native_window: native_window.max(self.effective_window_tokens),
            decode_share: 0.45,
        })
    }

    fn measured_prefill_pass_ms(&self) -> u32 {
        if crate::accelerator::cuda_ops_available() {
            160
        } else {
            55
        }
    }

    fn measured_decode_share_per_extra_lane(&self) -> f64 {
        0.20
    }

    fn planned_turn_window(&self, _speculative: bool) -> Option<u32> {
        Some(self.physical_window_tokens)
    }

    fn supports_exclusive_ssd_kv(&self) -> bool {
        self.ssd_kv_plan.is_some()
    }

    fn has_active_ssd_kv(&self) -> bool {
        self.ssd_kv.is_some() || self.paged_restore_pending
    }

    fn turn_requires_exclusive_ssd_kv(
        &self,
        _seq: SeqId,
        prompt_tokens: u32,
        explicit_max_new: Option<i32>,
    ) -> bool {
        if self.ssd_kv_plan.is_none() && !self.paged_restore_pending {
            return false;
        }
        if self.ssd_kv.is_some() || self.paged_restore_pending {
            return true;
        }
        let max_new = explicit_max_new.filter(|&m| m > 0).map(|m| m as usize);
        self.turn_needs_ssd_kv(prompt_tokens as usize, max_new)
    }

    /// Conservative admission estimate for a speculative lane's flat 1-layer
    /// MTP DSA KV+index cache (~1.28 KiB/tok) plus (when CUDA solo SAM Chain-32
    /// is active) its capped host SAM lookup index and decoded text mirror.
    ///
    /// `HybridSchedulerState` invokes this at turn preparation *before* prefix
    /// priming (without `seq_id` or `cached_prefix`): while warm continuations
    /// reset `mtp_state` to 0 in `begin_scheduled_speculation` and only hold
    /// `suffix_tokens + generated_tokens`, cold prefills genuinely allocate
    /// `total_tokens` rows. Keeping `per_tok * total_tokens` avoids
    /// under-booking cold long-context prompts at admission.
    fn scheduled_draft_state_bytes(&self, total_tokens: u32) -> u64 {
        let base = self
            .mtp_bytes_per_token()
            .saturating_mul(u64::from(total_tokens));
        if total_tokens > 0 && self.weights.mtp.is_some() && nemochonk_chain32_enabled() {
            // Conservative host RAM estimate for per-lane solo SAM lookup index
            // (~160 B/tok across tokens/states/edges/slots, capped at
            // `LookupIndex::MAX_WINDOW_TOKENS` = 128K -> ~20 MiB) plus the
            // capped 256 KiB JSON-escaped decoded text mirror.
            let sam_tokens = u64::from(total_tokens).min(LookupIndex::MAX_WINDOW_TOKENS as u64);
            let sam_host_bytes = sam_tokens
                .saturating_mul(160)
                .saturating_add(JSON_MIRROR_MAX_BYTES as u64);
            base.saturating_add(sam_host_bytes)
        } else {
            base
        }
    }

    fn scheduled_prefix_probe(&self, tokens: &[u32], cache_salt: u64) -> u32 {
        if tokens.len() <= BLOCK_ROWS || self.states.entries().next().is_none() {
            return 0;
        }
        let Some(adapter) = self.paged_adapter.as_ref() else {
            return 0;
        };
        let max_depth = tokens.len() - 1;
        let prompt = Lineage::text(tokens, cache_salt);
        self.states
            .deepest_accepted_within(prompt, max_depth, |entry_id| {
                let Some(entry) = self.states.get(entry_id) else {
                    return false;
                };
                if entry.ram().is_none() {
                    return false;
                }
                let row = entry.depth();
                if row == 0 || !row.is_multiple_of(BLOCK_ROWS) {
                    return false;
                }
                entry.chain().iter().all(|&h| adapter.prefix_cached(h))
            })
            .and_then(|hit| u32::try_from(hit.depth).ok())
            .unwrap_or(0)
    }

    fn scheduled_prefix_probe_generation(&self) -> u64 {
        let store_gen = self.states.generation();
        let removal_epoch = self
            .paged_adapter
            .as_ref()
            .map_or(0, PagedKVCacheAdapter::prefix_cache_removal_epoch);
        (removal_epoch << 32) | (store_gen & 0xFFFF_FFFF)
    }

    fn max_position_embeddings(&self) -> i32 {
        self.weights
            .config
            .max_position_embeddings
            .min(i32::MAX as usize) as i32
    }

    fn recurrent_state_bytes(&self) -> u64 {
        NemoChonkRecurrentState::byte_size(&self.weights.config) as u64
    }

    fn scheduled_recurrent_bytes(&self) -> u64 {
        self.recurrent_state_bytes()
            .saturating_mul(self.seq_recurrent.len() as u64)
    }

    fn has_scheduled_recurrent(&self, seq_id: SeqId) -> bool {
        self.seq_recurrent.contains_key(&seq_id)
    }

    fn can_activate_scheduled_recurrent(&self, seq_id: SeqId) -> bool {
        self.has_scheduled_recurrent(seq_id)
            || self.seq_recurrent.len() < self.scheduler_capacity().saturating_mul(2).max(8)
    }

    fn activate_scheduled_recurrent(&mut self, seq_id: SeqId) -> Result<()> {
        let _ = self.ensure_seq_recurrent(seq_id)?;
        Ok(())
    }

    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.active_paged_seq = seq_id;
        if let Some(adapter) = self.paged_adapter.as_mut() {
            ensure_adapter_seq(adapter, seq_id)?;
        }
        let _ = self.ensure_seq_recurrent(seq_id)?;
        Ok(())
    }

    fn release_scheduled_recurrent_for(&mut self, seq_id: SeqId) {
        self.release_seq_state(seq_id);
        if self
            .ssd_kv_owner
            .is_some_and(|(owner_seq, _)| owner_seq == seq_id)
        {
            let _ = self.deactivate_ssd_kv_and_restore_paged();
            return;
        }
        self.flush_deferred_disk_if_idle();
    }

    fn scheduled_turn_opened(&mut self, seq_id: SeqId) {
        self.open_turns.insert(seq_id);
    }

    fn scheduled_turn_closed(&mut self, seq_id: SeqId) {
        self.open_turns.remove(&seq_id);
        self.active_scheduled_seqs.remove(&seq_id);
        self.last_prefill_slice_synced = false;
        // Roll back any in-flight paused layer-pass prefill run before
        // `finalize_paged_turn` / `abort_paged_turn` / `release_scheduled_cache`.
        // Boundary publication remains exclusively in `finalize_paged_turn` (and
        // `preempt_scheduled_cache`): `HybridSchedulerState::finish_completed_impl`
        // invokes `scheduled_turn_closed` before inspecting `turn.payload.failure`,
        // so flushing here would publish un-evaluated decode/prefill boundary
        // candidates from failed turns into the shared prefix cache before
        // `abort_paged_turn` discards them.
        self.rollback_paused_prefill(seq_id);
        self.maybe_trim_cuda_on_idle();
    }

    fn tick_state_disk(&mut self, tick: Tick) -> bool {
        let active_metal_turn = self.should_defer_disk_tick(
            self.effective_host_has_metal(),
            self.effective_is_test_build(),
        );
        self.tick_state_disk_with_defer(tick, active_metal_turn)
    }

    fn release_scheduled_cache(&mut self, seq_id: SeqId) -> Result<()> {
        self.open_turns.remove(&seq_id);
        self.active_scheduled_seqs.remove(&seq_id);
        self.last_prefill_slice_synced = false;
        self.rollback_paused_prefill(seq_id);
        if self
            .ssd_kv_owner
            .is_some_and(|(owner_seq, _)| owner_seq == seq_id)
        {
            self.release_seq_state(seq_id);
            return self.deactivate_ssd_kv_and_restore_paged();
        }
        let release_res = if let Some(adapter) = self.paged_adapter.as_mut()
            && adapter.block_table_for(seq_id).is_some()
        {
            adapter
                .release_request_for(seq_id)
                .map(|_| ())
                .map_err(Error::from_reason)
        } else {
            Ok(())
        };
        self.release_seq_state(seq_id);
        self.flush_deferred_disk_if_idle();
        release_res
    }

    fn preempt_scheduled_cache(
        &mut self,
        seq_id: SeqId,
        cache_salt: u64,
        mode: PreemptionMode,
    ) -> Result<()> {
        self.preempt_scheduled_cache_impl(seq_id, cache_salt, mode)
    }

    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.run_batched_decode_step(rows)
    }

    fn supports_greedy_scheduled_decode(&self) -> bool {
        self.paged_adapter.is_some()
    }

    fn run_scheduled_decode_greedy(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.run_batched_decode_step_greedy(rows)
    }

    // --- Scheduled MTP hooks ---

    fn supports_scheduled_speculation(&self) -> bool {
        self.weights.mtp.is_some() && self.paged_adapter.is_some()
    }

    fn scheduled_draft_allowance(&self, params: &ChatParams) -> u32 {
        params.mtp_depth.clamp(1, MAX_MTP_DEPTH) as u32
    }

    fn scheduled_speculation_owners(&self) -> usize {
        self.seq_mtp.len()
    }

    fn begin_scheduled_speculation(&mut self, seq_id: SeqId, position: u32) -> Result<bool> {
        if self.weights.mtp.is_none()
            || !self.pending_verify.is_empty()
            || self.pending_solo_verify.is_some()
        {
            return Ok(false);
        }
        // NemoChonk MTP is 100% NoPE (`rope_head_dim == 0`), so even after a warm
        // continuation or RAM/SSD prefix restore (`position > 0`) a fresh suffix-seeded
        // MTP lane has zero RoPE position drift and stays 100% lossless under verify!
        let n_layers = self
            .weights
            .mtp
            .as_ref()
            .map_or(1, |m| m.layers.len().max(1));
        let use_fp8_index = self.mtp_uses_fp8_index();
        self.seq_mtp.insert(
            seq_id,
            NemoChonkMtpLane::new(
                position,
                None,
                NemoChonkMtpState::new_with_index_mode(n_layers, use_fp8_index),
            ),
        );
        Ok(true)
    }

    fn reserve_scheduled_speculation(&mut self, seq_id: SeqId, queries: usize) -> Result<bool> {
        let _gov_scope = self.ensure_governor_scope();
        let Some(adapter) = self.paged_adapter.as_mut() else {
            return Ok(false);
        };
        let rows = u32::try_from(queries)
            .map_err(|_| Error::from_reason("nemochonk MTP reservation overflow"))?;
        match adapter.reserve_rows_for(seq_id, rows) {
            Ok(_) => Ok(true),
            Err(err) if err.starts_with("context_length_exceeded:") => Ok(false),
            Err(err) => Err(Error::from_reason(err)),
        }
    }

    fn propose_scheduled(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &ChatParams,
        rng: &mut dyn Rng,
        _confidence: bool,
    ) -> Result<DsparkProposal> {
        self.propose_scheduled_mtp_lane(seq_id, anchor, max_drafts, params, rng)
    }

    fn propose_scheduled_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<DsparkProposal>> {
        self.propose_scheduled_mtp_batch(requests)
    }

    fn validate_scheduled_verify_row(&mut self, row: &ScheduledVerifyRow) -> Result<()> {
        let live_pos = self
            .paged_adapter
            .as_ref()
            .and_then(|a| a.current_token_count_for(row.seq_id))
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "nemochonk validate_scheduled_verify_row: seq {} not active",
                    row.seq_id
                ))
            })?;
        if live_pos != row.first_position {
            return Err(Error::from_reason(format!(
                "nemochonk verify row frontier mismatch for seq {}: {live_pos} != {}",
                row.seq_id, row.first_position
            )));
        }
        if row.tokens.is_empty() || row.tokens.len() > MAX_VERIFY_WIDTH {
            return Err(Error::from_reason(format!(
                "nemochonk verify row width {} out of bounds for seq {}",
                row.tokens.len(),
                row.seq_id
            )));
        }
        if row.speculative {
            let lane = self.seq_mtp.get(&row.seq_id).ok_or_else(|| {
                Error::from_reason(format!(
                    "nemochonk verify row: speculative seq {} has no MTP lane",
                    row.seq_id
                ))
            })?;
            if lane.frontier != row.first_position || lane.seed_hidden.is_none() {
                return Err(Error::from_reason(format!(
                    "nemochonk verify row: MTP lane frontier {} != {}",
                    lane.frontier, row.first_position
                )));
            }
        }
        Ok(())
    }

    fn supports_device_scheduled_verify(&self) -> bool {
        self.paged_adapter.is_some() && self.weights.mtp.is_some()
    }

    fn scheduled_sampled_rows(&self) -> bool {
        self.paged_adapter.is_some() && self.weights.mtp.is_some()
    }

    fn supports_greedy_scheduled_verify(&self) -> bool {
        self.paged_adapter.is_some()
    }

    fn run_scheduled_verify(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        self.run_scheduled_verify_wave(rows)
    }

    fn run_scheduled_verify_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.run_scheduled_verify_wave_device(rows, device_draft_ids, greedy_argmax)
    }

    fn patch_scheduled_verify_tokens(&mut self, seq_id: SeqId, tokens: &[u32]) -> Result<()> {
        self.patch_scheduled_verify_tokens_impl(seq_id, tokens)
    }

    fn commit_scheduled_verify(
        &mut self,
        rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_verify_wave(rows)
    }

    fn note_scheduled_verify_failed(&mut self, seq_ids: &[SeqId], _reason: &str) {
        if let Some(saved) = self.pending_verify_pool_snapshot.take()
            && let Some(adapter) = self.paged_adapter.as_mut()
        {
            adapter.restore_pending_pool_writes(saved);
        }
        for &seq_id in seq_ids {
            if let Some(pending) = self.pending_verify.remove(&seq_id)
                && let Some(adapter) = self.paged_adapter.as_mut()
            {
                let _ = adapter.rollback_last_tokens_for(seq_id, pending.tokens.len() as u32);
            }
        }
    }

    fn solo_tree_max_nodes(&self) -> usize {
        if nemochonk_chain32_enabled() {
            MAX_VERIFY_WIDTH
        } else {
            16
        }
    }

    fn try_verify_scheduled_solo_tree(
        &mut self,
        req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        self.try_verify_scheduled_solo_tree_impl(req)
    }

    fn commit_scheduled_solo_verify_tree(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_impl(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
        )
    }

    fn commit_scheduled_solo_verify_tree_with_continue(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
        _will_continue: bool,
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree_impl(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
        )
    }

    fn abort_scheduled_solo_verify_tree(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_impl(seq_id);
    }

    fn release_scheduled_speculation(&mut self, seq_id: SeqId) {
        self.abort_scheduled_solo_verify_tree_impl(seq_id);
        self.seq_mtp.remove(&seq_id);
        if let Some(pending) = self.pending_verify.remove(&seq_id)
            && let Some(adapter) = self.paged_adapter.as_mut()
        {
            let _ = adapter.rollback_last_tokens_for(seq_id, pending.tokens.len() as u32);
        }
        if self.pending_verify.is_empty() {
            self.pending_verify_pool_snapshot = None;
        }
    }

    // --- Owner state & prefill slicing ---

    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.cached_token_history = history;
    }

    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        state
    }

    fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
        self.cached_token_history.clone()
    }

    fn build_scheduled_prefix(
        &self,
        base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        full_tokens: Vec<u32>,
        _first_chunk: bool,
    ) -> Self::PrefixState {
        NemoChonkPrefixInfo {
            effective_cached_prefix_len,
            suffix_len,
            full_tokens,
            cache_salt: base.cache_salt,
            state_aligned: true,
            match_source: base.match_source,
        }
    }

    fn prepare_scheduled_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        self.prime_prefix_state_for(seq_id, tokens, owner_history, reuse_cache, cache_salt, true)
            .map(ScheduledPrefixAdmission::Ready)
    }

    fn prepare_contended_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        // Under contention (peer lanes actively decoding on the model thread),
        // restrict prefix reuse to RAM-resident states with 100%-hot KV chains so
        // blocking SSD state/KV reads never stall unrelated active lanes.
        self.prime_prefix_state_for(
            seq_id,
            tokens,
            owner_history,
            reuse_cache,
            cache_salt,
            false,
        )
        .map(ScheduledPrefixAdmission::Ready)
    }

    fn prefill_slice_already_synchronized(&self) -> bool {
        self.last_prefill_slice_synced
    }

    fn prefill_runs_in_passes(&self, _seq_id: SeqId) -> bool {
        self.paged_adapter.is_some()
    }

    fn prefill_rows_done(&self, seq_id: SeqId) -> Option<u32> {
        self.prefill_runs
            .get(&seq_id)
            .map(NemoChonkPrefillRun::progress_rows)
    }

    fn run_scheduled_prefill_pass(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        base: &Self::PrefixState,
        start: usize,
        end: usize,
        generation_stream: Stream,
        _first_chunk: bool,
        budget_ms: Option<f64>,
    ) -> Result<ScheduledPrefillPass> {
        self.run_scheduled_prefill_pass_impl(
            seq_id,
            source,
            base,
            start,
            end,
            generation_stream,
            budget_ms,
        )
    }

    fn run_scheduled_prefill_slice(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        base: &Self::PrefixState,
        start: usize,
        end: usize,
        generation_stream: Stream,
        _first_chunk: bool,
    ) -> Result<Option<MxArray>> {
        self.active_paged_seq = seq_id;
        let need_logits = end == source.len();
        self.paged_prefill_range(
            seq_id,
            source,
            start,
            end,
            base.cache_salt,
            generation_stream,
            need_logits,
            false,
        )
    }

    fn prefix_coalesce_min_tokens(&self) -> Option<u32> {
        self.paged_adapter
            .is_some()
            .then_some(PREFILL_CHUNK_TOKENS as u32)
    }

    fn can_lead_prefix_coalesce(&self, seq_id: SeqId) -> bool {
        self.paged_adapter.is_some() && self.seq_reuse_cache.get(&seq_id).copied().unwrap_or(false)
    }

    fn set_seq_prefix_breakpoints(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        self.set_seq_prefix_breakpoints_inner(seq_id, prompt_tokens, breakpoints);
    }

    fn register_shared_prefill_break(&mut self, leader_seq: SeqId, boundary: u32) -> bool {
        if self.paged_adapter.is_none() {
            return false;
        }
        let row = boundary as usize;
        if row == 0 || !row.is_multiple_of(BLOCK_ROWS) {
            return false;
        }
        // Reject when cache reuse was explicitly disabled for this sequence.
        // During preemption resume, `register_shared_prefill_break` runs before
        // `prepare_preemption_prefix` (when `seq_reuse_cache` is absent);
        // `prime_prefix_state_for` prunes dynamic breaks if `!reuse_cache`.
        if self.seq_reuse_cache.get(&leader_seq) == Some(&false) {
            return false;
        }
        if self
            .seq_prompt_lens
            .get(&leader_seq)
            .is_some_and(|&len| row >= len)
        {
            return false;
        }
        let already_published = self
            .seq_published_rows
            .get(&leader_seq)
            .copied()
            .unwrap_or(0);
        if row <= already_published {
            return false;
        }
        // If `leader_seq` is paused mid-way through an active sub-chunk `[sub_start..sub_end)`,
        // we can capture `row` iff `row >= sub_end` (either right when the active sub-chunk
        // finishes at `sub_end`, or in a later sub-chunk/slice). We cannot split an already
        // in-flight sub-chunk strictly inside `(sub_start, sub_end)`.
        if let Some(run) = self.prefill_runs.get(&leader_seq) {
            if let Some(active) = run.active_chunk.as_ref() {
                if row < active.sub_end() {
                    return false;
                }
            } else if row <= run.next_subchunk_start {
                return false;
            }
        } else if let Some(recorded) = self
            .paged_adapter
            .as_ref()
            .and_then(|a| a.current_token_count_for(leader_seq))
            && row <= recorded as usize
        {
            return false;
        }
        let entry = self.seq_dynamic_breaks.entry(leader_seq).or_default();
        if let Err(idx) = entry.binary_search(&row) {
            entry.insert(idx, row);
        }
        true
    }

    fn unregister_shared_prefill_break(&mut self, leader_seq: SeqId, boundary: u32) {
        let row = boundary as usize;
        if let Some(breaks) = self.seq_dynamic_breaks.get_mut(&leader_seq) {
            if let Ok(idx) = breaks.binary_search(&row) {
                breaks.remove(idx);
            }
            if breaks.is_empty() {
                self.seq_dynamic_breaks.remove(&leader_seq);
            }
        }
    }

    fn extra_prefill_breaks_for(
        &self,
        seq_id: SeqId,
        prompt_tokens: u32,
        computed: u32,
    ) -> Vec<u32> {
        let total = prompt_tokens as usize;
        let start = computed as usize;
        let anchor = self
            .seq_prefill_anchor
            .get(&seq_id)
            .copied()
            .unwrap_or(start)
            .min(start);
        let rolling_base = (anchor / BLOCK_ROWS) * BLOCK_ROWS;
        let mut breaks = Vec::new();
        // 1. Rolling checkpoints every 4,096 tokens aligned to the turn's prefill
        //    anchor strictly in `(computed, prompt_tokens)` so 2048-token delta
        //    slices land cleanly on checkpoints without mid-slice splits.
        let mut rolling = rolling_base.saturating_add(super::persist::ROLLING_CHECKPOINT_STRIDE);
        while rolling < total {
            if rolling > start {
                breaks.push(rolling as u32);
            }
            rolling = rolling.saturating_add(super::persist::ROLLING_CHECKPOINT_STRIDE);
        }
        // 2. Static structural breakpoints installed via `set_seq_prefix_breakpoints`.
        if let Some(static_bps) = self.seq_static_breaks.get(&seq_id) {
            for &bp in static_bps {
                if bp > start && bp < total && bp.is_multiple_of(BLOCK_ROWS) {
                    breaks.push(bp as u32);
                }
            }
        }
        // 3. Dynamic shared coalescing breaks installed via `register_shared_prefill_break`.
        if let Some(dyn_bps) = self.seq_dynamic_breaks.get(&seq_id) {
            for &bp in dyn_bps {
                if bp > start && bp < total && bp.is_multiple_of(BLOCK_ROWS) {
                    breaks.push(bp as u32);
                }
            }
        }
        breaks.sort_unstable();
        breaks.dedup();
        breaks
    }

    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        HybridStepExecutor::new(self)
    }

    fn execute_chat_barrier(
        &mut self,
        command: ChatCmd,
        owners: SchedulerOwnerContext<'_, Self::OwnerState>,
    ) {
        let prior_history = crate::engine::hybrid_scheduler::chat_cmd_config(&command)
            .and_then(|cfg| {
                let owner = cfg.cache_owner_id.as_deref().unwrap_or("");
                owners.owner_states.get(owner)
            })
            .cloned()
            .unwrap_or_default();
        execute_exclusive_owner_barrier(
            self,
            command,
            owners,
            |inner, seq| {
                inner.activate_paged_seq(seq)?;
                inner.cached_token_history = prior_history;
                Ok(())
            },
            |inner| inner.cached_token_history.clone(),
            |inner| {
                let seq = inner.active_paged_seq;
                inner.flush_turn_boundary_state(seq);
            },
        );
    }
}

// ===========================================================================
// Exclusive Flat + Paged MTP traits (`MtpBackend` & `FlatMtpBackend`)
// ===========================================================================

impl MtpBackend for NemoChonkInner {
    type MtpDecode<'a>
        = NemoChonkMtpStepper<'a>
    where
        Self: 'a;

    fn begin_mtp_decode(&mut self, _setup: &MtpTurnSetup<'_>) -> Result<Self::MtpDecode<'_>> {
        let seed = self.pending_mtp_seed.take().ok_or_else(|| {
            Error::from_reason("nemochonk MTP decode started without seeded MTP state")
        })?;
        let embedding = self.embedding.clone();
        let draft_mtp = seed.mtp_state.clone_snapshot();
        Ok(NemoChonkMtpStepper {
            inner: self,
            embedding,
            is_paged: seed.is_paged,
            seq_id: seed.seq_id,
            committed_mtp: seed.mtp_state,
            draft_mtp,
            committed_len: seed.committed_len,
            pre_verify_flat_gdp: None,
            pre_verify_flat_offset: 0,
            pre_verify_gdp: None,
            last_verify_tape: None,
            last_verify_ids: Vec::new(),
            last_verify_start: 0,
            last_cycle_keep: 0,
            tape_committed: false,
            replay_err: None,
        })
    }
}

impl FlatMtpBackend for NemoChonkInner {
    fn prepare_flat_mtp_params(&self, params: &mut ChatParams) -> usize {
        params.mtp_depth.clamp(1, MAX_MTP_DEPTH)
    }

    fn prefill_flat_mtp(
        &mut self,
        args: &mut WholeTurnArgs<'_>,
        params: &ChatParams,
        history: &[u32],
        stream: Stream,
        profiler: &mut DecodeProfiler,
        _wired: &mut Option<WiredLimitContext>,
    ) -> Result<FlatMtpPrefill> {
        let tokens = args.tokens;
        self.reset_flat_cache_for_turn()?;
        self.flat_caches_desynced = false;

        profiler.set_prompt_tokens(tokens.len() as u32);
        profiler.begin_prefill();
        let (last_logits, prompt_hiddens) =
            self.flat_prefill_internal(tokens, None, stream, true)?;
        let prompt_hiddens = prompt_hiddens.ok_or_else(|| {
            Error::from_reason("nemochonk flat MTP prefill missing prompt hidden states")
        })?;
        profiler.end_prefill();

        let close = self.think_end_for_turn(args.config, args.tokenizer);
        let reasoning_tracker = ReasoningTracker::from_setup(&args.thinking, &close);
        let y = {
            let _stream_ctx = StreamContext::new(stream);
            let last_logits =
                apply_all_penalties_with_prompt_len(last_logits, history, history.len(), params)?;
            let last_logits = apply_suppressed_open_token(last_logits, &reasoning_tracker)?;
            let y = sampling::sample(&last_logits, params.sampling_config)?;
            MxArray::eval_arrays_with_context(&[&y], "nemochonk flat MTP: first-token sample")?;
            synchronize_stream_checked(stream, "nemochonk flat MTP: first-token sync")?;
            y
        };
        let first_id = y.item_at_int32(0)? as u32;
        let mtp_state = self.seed_mtp_state_over_prompt(tokens, &prompt_hiddens, first_id)?;
        let committed_len = mtp_state.committed_len();
        self.pending_mtp_seed = Some(ExclusiveMtpSeed {
            mtp_state,
            committed_len,
            is_paged: false,
            seq_id: 0,
        });

        Ok(FlatMtpPrefill::Ready {
            y,
            cached_prefix_len: 0,
            prefill_len: tokens.len(),
            first_token_instant: None,
        })
    }

    fn fail_closed_flat_mtp(&mut self, error: Error) -> Error {
        self.pending_mtp_seed = None;
        let _ = self.reset_or_drop_flat_cache();
        self.cached_token_history.clear();
        error
    }

    fn flat_mtp_cancel_flag(&self) -> Option<Arc<AtomicBool>> {
        self.turn_cancel.clone()
    }

    fn save_flat_mtp_state(
        &mut self,
        args: &WholeTurnArgs<'_>,
        params: &ChatParams,
        generated_tokens: &[u32],
        finish_reason: &str,
        outcome: &MtpTurnOutcome,
    ) {
        if outcome.desynced {
            self.flat_caches_desynced = true;
        }
        let drop_last =
            !outcome.last_in_cache || finish_reason != "length" || outcome.rollback_unemitted > 0;
        if !params.reuse_cache {
            self.cached_token_history.clear();
            return;
        }
        save_history_tokens(
            &mut self.cached_token_history,
            false,
            args.tokens,
            generated_tokens,
            drop_last,
        );
    }
}

// ===========================================================================
// Helpers
// ===========================================================================

/// Compute canonical 32-token-aligned scheduler prefill slice ends strictly
/// inside `(cached_prefix, prompt_tokens]` ending at `prompt_tokens`.
///
/// - When the remaining suffix fits within one `PREFILL_CHUNK_TOKENS` (`2048`)
///   chunk, returns `Some(vec![prompt_tokens])` with zero spurious tail split.
/// - Otherwise aligns the first slice end to
///   `((cached_prefix / BLOCK_ROWS) * BLOCK_ROWS) + PREFILL_CHUNK_TOKENS`
///   and steps by `PREFILL_CHUNK_TOKENS`, so even a non-32-aligned warm
///   continuation (e.g. `cached_prefix = 12,689 = 396 * 32 + 17`) realigns on
///   slice 1 (`14,720`, length `2,031`) and lands squarely on every `4,096`-token
///   rolling checkpoint (`16,768`, `20,864`, ...) with zero tiny mid-prompt splits.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn compute_scheduler_prefill_ends(
    prompt_tokens: u32,
    cached_prefix: u32,
) -> Option<Vec<u32>> {
    compute_scheduler_prefill_ends_impl(prompt_tokens, cached_prefix)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn compute_scheduler_prefill_ends(prompt_tokens: u32, cached_prefix: u32) -> Option<Vec<u32>> {
    compute_scheduler_prefill_ends_impl(prompt_tokens, cached_prefix)
}

fn compute_scheduler_prefill_ends_impl(prompt_tokens: u32, cached_prefix: u32) -> Option<Vec<u32>> {
    if prompt_tokens == 0 || cached_prefix >= prompt_tokens {
        return None;
    }
    let block = BLOCK_ROWS as u32;
    let chunk = PREFILL_CHUNK_TOKENS as u32;
    if prompt_tokens.saturating_sub(cached_prefix) <= chunk {
        return Some(vec![prompt_tokens]);
    }
    let rolling_base = (cached_prefix / block) * block;
    let mut boundary = rolling_base.saturating_add(chunk).min(prompt_tokens);
    if boundary <= cached_prefix {
        boundary = cached_prefix.saturating_add(chunk).min(prompt_tokens);
    }
    let mut ends = Vec::new();
    ends.push(boundary);
    while boundary < prompt_tokens {
        let next = boundary.saturating_add(chunk).min(prompt_tokens);
        if next <= boundary {
            break;
        }
        ends.push(next);
        boundary = next;
    }
    Some(ends)
}

/// Choose the next sub-chunk end strictly inside `(cursor, end]`:
/// - Caps at `PREFILL_CHUNK_TOKENS` (`2048`).
/// - When `cursor` is not block-aligned (`cursor % BLOCK_ROWS != 0`) and more
///   tokens remain past one chunk (`cursor + PREFILL_CHUNK_TOKENS < end`),
///   rounds the first chunk end down to a multiple of `BLOCK_ROWS` (`32`) so
///   every subsequent 2,048-token chunk aligns onto the 32-token rolling
///   checkpoint grid with zero tiny mid-prompt splits.
/// - Stops earlier at the first planned publish boundary strictly inside
///   `(cursor, next)`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn next_prefill_subchunk_end(
    cursor: usize,
    end: usize,
    publish_points: &[usize],
) -> usize {
    next_prefill_subchunk_end_impl(cursor, end, publish_points)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn next_prefill_subchunk_end(cursor: usize, end: usize, publish_points: &[usize]) -> usize {
    next_prefill_subchunk_end_impl(cursor, end, publish_points)
}

fn next_prefill_subchunk_end_impl(cursor: usize, end: usize, publish_points: &[usize]) -> usize {
    let max_end = cursor.saturating_add(PREFILL_CHUNK_TOKENS);
    let mut next = if max_end < end && !cursor.is_multiple_of(BLOCK_ROWS) {
        let aligned = (max_end / BLOCK_ROWS) * BLOCK_ROWS;
        if aligned > cursor { aligned } else { max_end }
    } else {
        max_end.min(end)
    };
    if let Some(&bp) = publish_points.iter().find(|&&p| p > cursor && p < next) {
        next = bp;
    }
    next
}

/// Geometric KV pool growth step cap scaled to the planned pool budget
/// (mirrors `qwen4_exp/paged.rs::geometric_max_step_blocks`).
///
/// Tight pools (`< 16 GiB`) use `8 * extent` (~1 GiB) max step; larger pools
/// (`>= 16 GiB`, `>= 32 GiB`) scale to `16 * extent` (~2 GiB) and `32 * extent`
/// (~4 GiB) while `try_grow_pool` clamps by `max_num_blocks` and steps down
/// under tight memory probes.
#[inline]
fn geometric_max_step_blocks(extent: u32, max_blocks: u32, bytes_per_block: u64) -> u32 {
    const GIB: u64 = 1u64 << 30;
    let max_pool_bytes = u64::from(max_blocks).saturating_mul(bytes_per_block);
    let mult = if max_pool_bytes >= 32 * GIB {
        32
    } else if max_pool_bytes >= 16 * GIB {
        16
    } else {
        8
    };
    extent.saturating_mul(mult)
}

/// Relative prefill compute cost weight for one NemoChonk decoder block at
/// context length `ctx_tokens`:
/// - `M` (GDP, no FFN): `0.4`
/// - `M-` (GDP + Dense FFN): `0.7`
/// - `ME` (GDP + MoE): `1.0`
/// - `*E` (DSA + MoE): `1.3 + 0.02 * (ctx_tokens / 1000.0)`
/// - `*` / `*-` (hypothetical DSA without MoE): `0.7` / `1.0 + 0.02 * ctx_k`
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn prefill_block_weight(spec: &BlockSpec, ctx_tokens: usize) -> f64 {
    prefill_block_weight_impl(spec, ctx_tokens)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn prefill_block_weight(spec: &BlockSpec, ctx_tokens: usize) -> f64 {
    prefill_block_weight_impl(spec, ctx_tokens)
}

fn prefill_block_weight_impl(spec: &BlockSpec, ctx_tokens: usize) -> f64 {
    let ctx_k = (ctx_tokens as f64) / 1000.0;
    // Reflect steeper DSA indexer + sparse attention cost past 16K context
    // while preserving exact <= 16K relative weights.
    let dsa_ctx_term = 0.02 * ctx_k + 0.04 * (ctx_k - 16.0).max(0.0);
    match (spec.mixer, spec.ffn) {
        (MixerKind::Gdp, FfnKind::None) => 0.4,
        (MixerKind::Gdp, FfnKind::Dense) => 0.7,
        (MixerKind::Gdp, FfnKind::Moe) => 1.0,
        (MixerKind::Dsa, FfnKind::None) => 0.7 + dsa_ctx_term,
        (MixerKind::Dsa, FfnKind::Dense) => 1.0 + dsa_ctx_term,
        (MixerKind::Dsa, FfnKind::Moe) => 1.3 + dsa_ctx_term,
    }
}

/// Update the per-weighted-block-unit per-token prefill latency EMA
/// (`ms / (weighted_block_unit * tok)`).
///
/// Gated strictly on `t_len >= 1024 && ran_blocks >= 2` so bandwidth-bound
/// short sub-chunks (`t_len = 64..480`) never poison the 2048-token chunk
/// estimator by 5–20x.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn update_prefill_rate_ema_weighted(
    prev: Option<f64>,
    ran_blocks: usize,
    ran_weight: f64,
    t_len: usize,
    window_ms: f64,
) -> Option<f64> {
    update_prefill_rate_ema_weighted_impl(prev, ran_blocks, ran_weight, t_len, window_ms)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn update_prefill_rate_ema_weighted(
    prev: Option<f64>,
    ran_blocks: usize,
    ran_weight: f64,
    t_len: usize,
    window_ms: f64,
) -> Option<f64> {
    update_prefill_rate_ema_weighted_impl(prev, ran_blocks, ran_weight, t_len, window_ms)
}

fn update_prefill_rate_ema_weighted_impl(
    prev: Option<f64>,
    ran_blocks: usize,
    ran_weight: f64,
    t_len: usize,
    window_ms: f64,
) -> Option<f64> {
    if t_len < 1024
        || ran_blocks < 2
        || !ran_weight.is_finite()
        || ran_weight <= 0.0
        || !window_ms.is_finite()
        || window_ms <= 0.0
    {
        return prev;
    }
    let obs_rate = window_ms / (ran_weight * (t_len as f64));
    Some(match prev {
        Some(old) => old * 0.7 + obs_rate * 0.3,
        None => obs_rate,
    })
}

/// Unit-weight convenience wrapper around [`update_prefill_rate_ema_weighted`].
#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) fn update_prefill_rate_ema(
    prev: Option<f64>,
    ran_blocks: usize,
    t_len: usize,
    window_ms: f64,
) -> Option<f64> {
    update_prefill_rate_ema_weighted_impl(prev, ran_blocks, ran_blocks as f64, t_len, window_ms)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn update_prefill_rate_ema(
    prev: Option<f64>,
    ran_blocks: usize,
    t_len: usize,
    window_ms: f64,
) -> Option<f64> {
    update_prefill_rate_ema_weighted_impl(prev, ran_blocks, ran_blocks as f64, t_len, window_ms)
}

/// Choose how many upcoming transformer blocks to run in one contended layer-pass
/// prefill window by accumulating per-block relative cost weights
/// ([`prefill_block_weight`]) against the remaining pass time budget.
///
/// - Tiny tail sub-chunks (`t_len <= 64`) run all remaining blocks in ONE window.
/// - Medium sub-chunks (`64 < t_len < 1024`) respect pass pacing with a `512`-token
///   weight-read bandwidth floor when estimating per-unit time.
/// - Full chunks (`t_len >= 1024`) clamp to `1..=16` blocks per pass so `~90 ms`
///   interleaved decode slices stay smooth while light `M` runs pack more blocks
///   and heavy `*E` runs pack fewer blocks.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn compute_prefill_pass_max_blocks_weighted(
    effective_budget: Option<f64>,
    elapsed_ms: f64,
    rate_ms_per_unit_tok: Option<f64>,
    remaining_specs: &[BlockSpec],
    ctx_tokens: usize,
    t_len: usize,
) -> usize {
    compute_prefill_pass_max_blocks_weighted_impl(
        effective_budget,
        elapsed_ms,
        rate_ms_per_unit_tok,
        remaining_specs,
        ctx_tokens,
        t_len,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn compute_prefill_pass_max_blocks_weighted(
    effective_budget: Option<f64>,
    elapsed_ms: f64,
    rate_ms_per_unit_tok: Option<f64>,
    remaining_specs: &[BlockSpec],
    ctx_tokens: usize,
    t_len: usize,
) -> usize {
    compute_prefill_pass_max_blocks_weighted_impl(
        effective_budget,
        elapsed_ms,
        rate_ms_per_unit_tok,
        remaining_specs,
        ctx_tokens,
        t_len,
    )
}

fn compute_prefill_pass_max_blocks_weighted_impl(
    effective_budget: Option<f64>,
    elapsed_ms: f64,
    rate_ms_per_unit_tok: Option<f64>,
    remaining_specs: &[BlockSpec],
    ctx_tokens: usize,
    t_len: usize,
) -> usize {
    let rem_blocks = remaining_specs.len();
    if rem_blocks == 0 {
        return 1;
    }
    let Some(budget) = effective_budget else {
        return rem_blocks;
    };
    if t_len <= 64 {
        return rem_blocks;
    }
    let rem_ms = (budget - elapsed_ms).max(0.0);
    if let Some(rate) = rate_ms_per_unit_tok {
        let eff_toks = if t_len < 1024 {
            t_len.max(512) as f64
        } else {
            t_len as f64
        };
        let ms_per_unit = (rate * eff_toks).max(0.05);
        let target_units = rem_ms / ms_per_unit;
        let cap = if t_len >= 1024 {
            rem_blocks.min(16)
        } else {
            rem_blocks
        };
        let mut acc_units = 0.0f64;
        let mut chosen = 0usize;
        for spec in remaining_specs.iter().take(cap) {
            let w = prefill_block_weight_impl(spec, ctx_tokens);
            if chosen > 0 && acc_units + w > target_units {
                let under = target_units - acc_units;
                let over = (acc_units + w) - target_units;
                if over < under {
                    chosen += 1;
                }
                break;
            }
            acc_units += w;
            chosen += 1;
        }
        chosen.clamp(1, cap)
    } else if t_len >= 1024 {
        2.min(rem_blocks)
    } else if t_len >= 256 {
        4.min(rem_blocks)
    } else {
        8.min(rem_blocks)
    }
}

/// Unit-weight convenience wrapper for `ME` (`weight = 1.0`) pass sizing.
#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) fn compute_prefill_pass_max_blocks(
    effective_budget: Option<f64>,
    elapsed_ms: f64,
    rate_ms_per_block_tok: Option<f64>,
    remaining_blocks: usize,
    t_len: usize,
) -> usize {
    compute_prefill_pass_max_blocks_impl(
        effective_budget,
        elapsed_ms,
        rate_ms_per_block_tok,
        remaining_blocks,
        t_len,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn compute_prefill_pass_max_blocks(
    effective_budget: Option<f64>,
    elapsed_ms: f64,
    rate_ms_per_block_tok: Option<f64>,
    remaining_blocks: usize,
    t_len: usize,
) -> usize {
    compute_prefill_pass_max_blocks_impl(
        effective_budget,
        elapsed_ms,
        rate_ms_per_block_tok,
        remaining_blocks,
        t_len,
    )
}

fn compute_prefill_pass_max_blocks_impl(
    effective_budget: Option<f64>,
    elapsed_ms: f64,
    rate_ms_per_block_tok: Option<f64>,
    remaining_blocks: usize,
    t_len: usize,
) -> usize {
    let rem_blocks = remaining_blocks.max(1);
    let Some(budget) = effective_budget else {
        return rem_blocks;
    };
    if t_len <= 64 {
        return rem_blocks;
    }
    let rem_ms = (budget - elapsed_ms).max(0.0);
    if let Some(rate) = rate_ms_per_block_tok {
        let eff_toks = if t_len < 1024 {
            t_len.max(512) as f64
        } else {
            t_len as f64
        };
        let est_ms_per_block = (rate * eff_toks).max(0.05);
        let cap = if t_len >= 1024 {
            rem_blocks.min(16)
        } else {
            rem_blocks
        };
        ((rem_ms / est_ms_per_block).round() as usize).clamp(1, cap)
    } else if t_len >= 1024 {
        2.min(rem_blocks)
    } else if t_len >= 256 {
        4.min(rem_blocks)
    } else {
        8.min(rem_blocks)
    }
}

fn parse_max_context_tokens(value: Option<i64>) -> Result<Option<u32>> {
    match value {
        None => Ok(None),
        Some(v) if v <= 0 => Err(Error::from_reason(format!(
            "nemochonk load: maxContextTokens must be positive, got {v}"
        ))),
        Some(v) => Ok(Some(u32::try_from(v).unwrap_or(u32::MAX))),
    }
}

fn ensure_adapter_seq(adapter: &mut PagedKVCacheAdapter, seq_id: SeqId) -> Result<()> {
    if adapter.active_seq_id() == Some(seq_id) {
        return Ok(());
    }
    if adapter.activate_request(seq_id).is_ok() {
        return Ok(());
    }
    adapter.begin_request(seq_id).map_err(Error::from_reason)
}

fn save_history_tokens(
    history: &mut Vec<u32>,
    is_delta: bool,
    save_tokens: &[u32],
    generated_tokens: &[u32],
    drop_last: bool,
) {
    let keep_gen = if drop_last {
        generated_tokens.len().saturating_sub(1)
    } else {
        generated_tokens.len()
    };
    if is_delta {
        history.extend_from_slice(save_tokens);
        history.extend_from_slice(&generated_tokens[..keep_gen]);
    } else {
        history.clear();
        history.reserve(save_tokens.len() + keep_gen);
        history.extend_from_slice(save_tokens);
        history.extend_from_slice(&generated_tokens[..keep_gen]);
    }
}

fn load_nemochonk_tokenizer(model_dir: &Path) -> Result<Arc<Qwen3Tokenizer>> {
    let tekken_path = model_dir.join("tekken.json");
    if tekken_path.is_file() {
        let tok = Qwen3Tokenizer::from_tekken_file(&tekken_path)?;
        return Ok(Arc::new(tok));
    }
    let tok_json = model_dir.join("tokenizer.json");
    let tok = Qwen3Tokenizer::from_file(&tok_json).map_err(Error::from_reason)?;
    Ok(Arc::new(tok))
}

/// Count tokens strictly inside `[THINK] ... [/THINK]` blocks (excluding delimiter tokens).
fn count_mistral_reasoning_tokens(tokens: &[u32]) -> usize {
    let mut in_think = false;
    let mut count = 0usize;
    for &t in tokens {
        if t == TEKKEN_BEGIN_THINK_ID {
            in_think = true;
        } else if t == TEKKEN_END_THINK_ID {
            in_think = false;
        } else if in_think {
            count += 1;
        }
    }
    count
}

// ===========================================================================
// Solo Chain-8/16/32 SAM Verify & JSON-Escaped `[TOOL_CALLS]...[ARGS]` Helpers
// ===========================================================================

const JSON_LOOKUP_TAIL_TOKENS: usize = 48;
const JSON_LOOKUP_MIN_ESCAPED_BYTES: usize = 20;
const JSON_LOOKUP_MAX_ESCAPED_BYTES: usize = 128;
const JSON_MIRROR_MAX_BYTES: usize = 256 * 1024;
const JSON_MIRROR_MAX_TOKENS: usize = 65_536;
const JSON_LOOKUP_PREFIX_CHARS: usize = 16;
const JSON_LOOKUP_SUFFIX_CHARS: usize = 240;

/// Whether NemoChonk solo CUDA Chain-8/16/32 SAM verify is enabled
/// (`cuda_ops_available() && MLX_NEMOCHONK_CHAIN32 != "0"`).
fn nemochonk_chain32_enabled() -> bool {
    crate::accelerator::cuda_ops_available()
        && std::env::var("MLX_NEMOCHONK_CHAIN32")
            .map(|v| {
                let t = v.trim();
                !(t == "0"
                    || t.eq_ignore_ascii_case("false")
                    || t.eq_ignore_ascii_case("off")
                    || t.eq_ignore_ascii_case("no"))
            })
            .unwrap_or(true)
}

/// Lookup match source & strength for [`plan_nemochonk_sam_chain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SamChainSource {
    /// Raw token-level suffix automaton match (strength = matched token count).
    RawTokens(usize),
    /// JSON-escaped `[TOOL_CALLS]...[ARGS]` reverse lookup (strength = matched JSON-escaped bytes).
    JsonEscapedBytes(usize),
}

/// Choose a bucketed solo SAM verify chain (`K in {8, 16, 32}`) for NemoChonk.
///
/// Bucketing strictly to `{8, 16, 32}` keeps the CUDA Graph cache to at most 3
/// solo-chain shape keys while never exceeding `MAX_VERIFY_WIDTH = 32` (`<= BLOCK_ROWS`).
///
/// - `K = 32`: `last_full_accept && match_len >= 16` (or `>= 32` JSON bytes) and `>= 31` valid continuations.
/// - `K = 16`: `match_len >= 6` (or `>= 24` JSON bytes) and `>= 15` valid continuations.
/// - `K = 8`:  `match_len >= 6` (or `>= 20` JSON bytes) and `>= 7` valid continuations.
///
/// Truncates proposals before the first token in `stop_tokens` or any out-of-vocab
/// token (`>= vocab_size` or non-`i32`); returns `None` when fewer than 7 valid
/// continuations remain (cleanly falling back to MTP-3 without touching RNG).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_nemochonk_sam_chain(
    source: SamChainSource,
    last_full_accept: bool,
    proposals: &[u32],
    anchor: u32,
    req_max_nodes: usize,
    max_depth: usize,
    avail_window: usize,
    vocab_size: usize,
    stop_tokens: &[u32],
) -> Option<Vec<u32>> {
    if (anchor as usize) >= vocab_size || i32::try_from(anchor).is_err() {
        return None;
    }
    let max_k = req_max_nodes
        .min(MAX_VERIFY_WIDTH)
        .min(avail_window)
        .min(max_depth.saturating_add(1));
    if max_k < 8 {
        return None;
    }

    let mut valid_len = proposals.len().min(max_k - 1);
    if !stop_tokens.is_empty()
        && let Some(eos_idx) = proposals[..valid_len]
            .iter()
            .position(|t| stop_tokens.contains(t))
    {
        valid_len = eos_idx;
    }
    if let Some(bad_idx) = proposals[..valid_len]
        .iter()
        .position(|&t| (t as usize) >= vocab_size || i32::try_from(t).is_err())
    {
        valid_len = bad_idx;
    }

    let bucket_k = match source {
        SamChainSource::RawTokens(match_len) => {
            if last_full_accept && match_len >= 16 && max_k >= 32 && valid_len >= 31 {
                32
            } else if match_len >= 6 && max_k >= 16 && valid_len >= 15 {
                16
            } else if match_len >= 6 && valid_len >= 7 {
                8
            } else {
                return None;
            }
        }
        SamChainSource::JsonEscapedBytes(json_bytes) => {
            if last_full_accept && json_bytes >= 32 && max_k >= 32 && valid_len >= 31 {
                32
            } else if json_bytes >= 24 && max_k >= 16 && valid_len >= 15 {
                16
            } else if json_bytes >= 20 && valid_len >= 7 {
                8
            } else {
                return None;
            }
        }
    };

    let mut chain_tokens = Vec::with_capacity(bucket_k);
    chain_tokens.push(anchor);
    chain_tokens.extend_from_slice(&proposals[..bucket_k - 1]);
    Some(chain_tokens)
}

/// O(1) fast-path / incremental synchronization of `lookup_index` against
/// `token_history`.
///
/// Returns `true` if a full `sync_history` fallback ran (first init, truncation,
/// large jump > 64 tokens, or prefix/middle/tail divergence), and `false` when
/// handled in O(1) (already synced or incremental append of `<= 64` new tokens
/// across MTP-3 fallback cycles).
fn sync_lookup_index_incremental(
    lookup_index: &mut LookupIndex,
    lookup_synced_len: &mut usize,
    token_history: &[u32],
) -> bool {
    const MAX_INCREMENTAL_GAP: usize = 64;
    let hist_len = token_history.len();
    let synced = *lookup_synced_len;
    if synced > 0
        && synced <= hist_len
        && hist_len - synced <= MAX_INCREMENTAL_GAP
        && lookup_index.total_len() == synced
    {
        let lt = lookup_index.tokens();
        if !lt.is_empty()
            && let Some(win_start) = synced.checked_sub(lt.len())
        {
            let check = lt.len().min(32);
            let anchors_match = lt[0] == token_history[win_start]
                && lt[lt.len() / 2] == token_history[win_start + lt.len() / 2]
                && lt[lt.len() - check..] == token_history[synced - check..synced];
            if anchors_match {
                if hist_len > synced {
                    lookup_index.append(&token_history[synced..]);
                    *lookup_synced_len = lookup_index.total_len();
                }
                return false;
            }
        }
    }
    lookup_index.sync_history(token_history);
    *lookup_synced_len = lookup_index.total_len();
    true
}

#[inline]
fn is_tool_args_turn_boundary(tok: u32, eos_id: u32) -> bool {
    tok == eos_id
        || tok == TEKKEN_BEGIN_INST_ID
        || tok == TEKKEN_END_INST_ID
        || tok == TEKKEN_BEGIN_TOOL_RESULTS_ID
        || tok == TEKKEN_END_TOOL_RESULTS_ID
}

/// Reference backward scan used in unit tests to verify [`ToolArgsTracker`]
/// equivalence across all control boundaries.
#[cfg(test)]
fn find_open_tool_args_start(
    token_history: &[u32],
    tool_calls_id: u32,
    args_id: u32,
    eos_id: u32,
) -> Option<usize> {
    const MAX_TOOL_NAME_TOKENS: usize = 64;
    let mut args_idx = None;
    for (idx, &tok) in token_history.iter().enumerate().rev() {
        if tok == args_id {
            args_idx = Some(idx);
            break;
        }
        if tok == tool_calls_id || is_tool_args_turn_boundary(tok, eos_id) {
            return None;
        }
    }
    let args_idx = args_idx?;
    let search_lo = args_idx.saturating_sub(MAX_TOOL_NAME_TOKENS);
    for &tok in token_history[search_lo..args_idx].iter().rev() {
        if tok == tool_calls_id {
            return Some(args_idx + 1);
        }
        if tok == args_id || is_tool_args_turn_boundary(tok, eos_id) {
            return None;
        }
    }
    None
}

/// Advance JSON string-quote parity across `text`, returning the byte offset
/// strictly after the last opening `"` observed in `text` (if any).
fn update_json_string_state(text: &str, in_string: &mut bool, escaped: &mut bool) -> Option<usize> {
    let mut last_open_end = None;
    for (idx, &b) in text.as_bytes().iter().enumerate() {
        if *escaped {
            *escaped = false;
        } else if *in_string && b == b'\\' {
            *escaped = true;
        } else if b == b'"' {
            *in_string = !*in_string;
            if *in_string {
                last_open_end = Some(idx + 1);
            }
        }
    }
    last_open_end
}

/// Return the byte index of the last unescaped `"` in `text` (scanning backward
/// and counting consecutive preceding `\`), or `None` if none exists.
fn last_unescaped_quote(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    for idx in (0..bytes.len()).rev() {
        if bytes[idx] == b'"' {
            let mut backslashes = 0usize;
            let mut j = idx;
            while j > 0 && bytes[j - 1] == b'\\' {
                backslashes += 1;
                j -= 1;
            }
            if backslashes.is_multiple_of(2) {
                return Some(idx);
            }
        }
    }
    None
}

/// Trim `text` from the front on a UTF-8 char boundary so `text.len() <= max_bytes`.
fn trim_front_to_max_bytes(text: &mut String, max_bytes: usize) {
    if text.len() <= max_bytes {
        return;
    }
    let mut cut = text.len() - max_bytes;
    while cut < text.len() && !text.is_char_boundary(cut) {
        cut += 1;
    }
    text.drain(..cut);
}

/// Slice the trailing `20..=128` JSON-escaped bytes of `escaped_str` (without
/// splitting a UTF-8 char or `\x` escape sequence) and JSON-unescape
/// (`\n`, `\t`, `\r`, `\"`, `\\`, `\/`, `\b`, `\f`) into a raw search needle.
///
/// Returns `Some((escaped_window, raw_needle))`, or `None` if shorter than 20
/// escaped bytes or containing unsupported/incomplete escapes (e.g. `\uXXXX`).
fn json_unescape_tail(escaped_str: &str) -> Option<(&str, String)> {
    if escaped_str.len() < JSON_LOOKUP_MIN_ESCAPED_BYTES {
        return None;
    }
    let mut start = escaped_str
        .len()
        .saturating_sub(JSON_LOOKUP_MAX_ESCAPED_BYTES);
    while start < escaped_str.len() && !escaped_str.is_char_boundary(start) {
        start += 1;
    }
    if start > 0 {
        let bytes = escaped_str.as_bytes();
        let mut backslashes = 0usize;
        let mut j = start;
        while j > 0 && bytes[j - 1] == b'\\' {
            backslashes += 1;
            j -= 1;
        }
        if !backslashes.is_multiple_of(2) {
            // `start` landed on the second byte of a `\x` escape sequence; advance past it.
            let step = escaped_str[start..].chars().next()?.len_utf8();
            start = start.saturating_add(step);
        }
    }
    let window = &escaped_str[start..];
    if window.len() < JSON_LOOKUP_MIN_ESCAPED_BYTES {
        return None;
    }
    let mut raw = String::with_capacity(window.len());
    let mut chars = window.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            let esc = chars.next()?;
            match esc {
                'n' => raw.push('\n'),
                't' => raw.push('\t'),
                'r' => raw.push('\r'),
                '"' => raw.push('"'),
                '\\' => raw.push('\\'),
                '/' => raw.push('/'),
                'b' => raw.push('\u{0008}'),
                'f' => raw.push('\u{000C}'),
                _ => return None,
            }
        } else {
            raw.push(c);
        }
    }
    if raw.is_empty() {
        return None;
    }
    Some((window, raw))
}

/// JSON-escape raw text using standard JSON string escapes (`\n`, `\t`, `\r`, `\"`, `\\`).
fn json_escape_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + raw.len() / 8);
    for c in raw.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Reverse-search `mirror_text` for `needle` (most recent match wins), then
/// JSON-escape ~16 raw chars before `match_end` and ~240 raw chars after
/// `match_end`, confirming escaping style consistency with `escaped_window`.
fn find_json_escaped_lookup_window(
    mirror_text: &str,
    needle: &str,
    escaped_window: &str,
) -> Option<(String, String)> {
    if needle.is_empty() {
        return None;
    }
    let match_start = mirror_text.rfind(needle)?;
    let match_end = match_start + needle.len();
    if mirror_text.len().saturating_sub(match_end) < 8 {
        return None;
    }
    let prefix_start = mirror_text[..match_end]
        .char_indices()
        .rev()
        .nth(JSON_LOOKUP_PREFIX_CHARS.saturating_sub(1))
        .map_or(0, |(idx, _)| idx);
    let suffix_rel_end = mirror_text[match_end..]
        .char_indices()
        .nth(JSON_LOOKUP_SUFFIX_CHARS)
        .map_or(mirror_text.len() - match_end, |(idx, _)| idx);
    let suffix_end = match_end + suffix_rel_end;
    let esc_prefix = json_escape_str(&mirror_text[prefix_start..match_end]);
    let esc_suffix = json_escape_str(&mirror_text[match_end..suffix_end]);
    if esc_prefix.is_empty() || esc_suffix.is_empty() {
        return None;
    }
    if !escaped_window.ends_with(&esc_prefix) && !esc_prefix.ends_with(escaped_window) {
        return None;
    }
    Some((esc_prefix, esc_suffix))
}

/// Tokenize `(esc_prefix, esc_suffix)` via `encode`, verify the encoded prefix
/// aligns cleanly ending at `anchor` against `token_history`, and extract the
/// continuation tokens strictly following `anchor`.
fn align_json_escaped_continuations<F>(
    esc_prefix: &str,
    esc_suffix: &str,
    token_history: &[u32],
    anchor: u32,
    mut encode: F,
) -> Option<Vec<u32>>
where
    F: FnMut(&str) -> Result<Vec<u32>>,
{
    if esc_prefix.is_empty() || esc_suffix.is_empty() || token_history.last() != Some(&anchor) {
        return None;
    }
    let prefix_toks = encode(esc_prefix).ok()?;
    if prefix_toks.is_empty() || *prefix_toks.last()? != anchor {
        return None;
    }
    // Skip `prefix_toks[0]` when `prefix_toks.len() >= 2` because the ~16-char
    // prefix slice boundary may split a preceding token in `token_history`.
    let suffix_to_check = if prefix_toks.len() >= 2 {
        &prefix_toks[1..]
    } else {
        &prefix_toks[..]
    };
    let check = suffix_to_check.len().min(token_history.len()).min(4);
    if check == 0
        || suffix_to_check[suffix_to_check.len() - check..]
            != token_history[token_history.len() - check..]
    {
        return None;
    }
    let mut combined = String::with_capacity(esc_prefix.len() + esc_suffix.len());
    combined.push_str(esc_prefix);
    combined.push_str(esc_suffix);
    let combined_toks = encode(&combined).ok()?;
    if combined_toks.len() > prefix_toks.len()
        && combined_toks[..prefix_toks.len()] == prefix_toks[..]
    {
        return Some(combined_toks[prefix_toks.len()..].to_vec());
    }
    // If BPE merged across `esc_prefix | esc_suffix`, the model already emitted
    // `anchor` as a standalone token, so tokenize `esc_suffix` directly when we
    // have >= 2 aligned prefix tokens.
    if check >= 2 {
        let suffix_toks = encode(esc_suffix).ok()?;
        if !suffix_toks.is_empty() {
            return Some(suffix_toks);
        }
    }
    None
}

#[cfg(test)]
mod solo_chain_tests {
    use super::*;

    #[test]
    fn plan_sam_chain_buckets_and_promotes_on_last_full_accept() {
        let props: Vec<u32> = (100..140).collect();
        let anchor = 42u32;
        let vocab = 131_072usize;

        // RawTokens < 6 declines cleanly.
        assert!(
            plan_nemochonk_sam_chain(
                SamChainSource::RawTokens(5),
                true,
                &props,
                anchor,
                32,
                31,
                1024,
                vocab,
                &[2],
            )
            .is_none()
        );

        // RawTokens >= 16 WITHOUT last_full_accept buckets to K = 16 (not 32).
        let c16 = plan_nemochonk_sam_chain(
            SamChainSource::RawTokens(20),
            false,
            &props,
            anchor,
            32,
            31,
            1024,
            vocab,
            &[2],
        )
        .expect("should bucket to 16");
        assert_eq!(c16.len(), 16);
        assert_eq!(c16[0], anchor);
        assert_eq!(&c16[1..], &props[..15]);

        // RawTokens >= 16 WITH last_full_accept promotes to K = 32.
        let c32 = plan_nemochonk_sam_chain(
            SamChainSource::RawTokens(16),
            true,
            &props,
            anchor,
            32,
            31,
            1024,
            vocab,
            &[2],
        )
        .expect("should promote to 32");
        assert_eq!(c32.len(), 32);
        assert_eq!(c32[0], anchor);
        assert_eq!(&c32[1..], &props[..31]);

        // RawTokens in 6..16 stays at K = 16 even with last_full_accept.
        let c16_mid = plan_nemochonk_sam_chain(
            SamChainSource::RawTokens(12),
            true,
            &props,
            anchor,
            32,
            31,
            1024,
            vocab,
            &[2],
        )
        .expect("match_len < 16 should stay at 16");
        assert_eq!(c16_mid.len(), 16);

        // 7..14 valid continuations bucket strictly to K = 8.
        let c8 = plan_nemochonk_sam_chain(
            SamChainSource::RawTokens(6),
            true,
            &props[..10],
            anchor,
            32,
            31,
            1024,
            vocab,
            &[2],
        )
        .expect("should bucket to 8");
        assert_eq!(c8.len(), 8);
        assert_eq!(&c8[1..], &props[..7]);

        // < 7 valid continuations decline cleanly back to MTP-3.
        assert!(
            plan_nemochonk_sam_chain(
                SamChainSource::RawTokens(20),
                true,
                &props[..6],
                anchor,
                32,
                31,
                1024,
                vocab,
                &[2],
            )
            .is_none()
        );
    }

    #[test]
    fn plan_sam_chain_stop_token_vocab_and_window_clamps() {
        let mut props: Vec<u32> = (100..140).collect();
        let anchor = 42u32;
        let vocab = 1000usize;

        // Stop token at index 10 truncates to 10 continuations -> K = 8.
        props[10] = TEKKEN_EOS_ID;
        let c8 = plan_nemochonk_sam_chain(
            SamChainSource::RawTokens(20),
            true,
            &props,
            anchor,
            32,
            31,
            1024,
            vocab,
            &[TEKKEN_EOS_ID],
        )
        .expect("stop at idx 10 -> K=8");
        assert_eq!(c8.len(), 8);
        assert!(!c8.contains(&TEKKEN_EOS_ID));

        // Stop token at index 6 leaves < 7 continuations -> None.
        props[6] = TEKKEN_EOS_ID;
        assert!(
            plan_nemochonk_sam_chain(
                SamChainSource::RawTokens(20),
                true,
                &props,
                anchor,
                32,
                31,
                1024,
                vocab,
                &[TEKKEN_EOS_ID],
            )
            .is_none()
        );

        // Out-of-vocab token at index 15 caps to 15 continuations -> K = 16.
        let mut oov_props: Vec<u32> = (100..140).collect();
        oov_props[15] = vocab as u32;
        let c16 = plan_nemochonk_sam_chain(
            SamChainSource::RawTokens(20),
            true,
            &oov_props,
            anchor,
            32,
            31,
            1024,
            vocab,
            &[TEKKEN_EOS_ID],
        )
        .expect("oov at idx 15 -> K=16");
        assert_eq!(c16.len(), 16);

        // req_max_nodes = 16 clamps promotion from 32 -> 16.
        let clean: Vec<u32> = (100..140).collect();
        let clamped = plan_nemochonk_sam_chain(
            SamChainSource::JsonEscapedBytes(48),
            true,
            &clean,
            anchor,
            16,
            31,
            1024,
            vocab,
            &[TEKKEN_EOS_ID],
        )
        .expect("req_max_nodes=16 clamps to 16");
        assert_eq!(clamped.len(), 16);

        // JsonEscapedBytes thresholds: 19 -> None, 20 -> 8, 24 -> 16, 32+full_accept -> 32.
        assert!(
            plan_nemochonk_sam_chain(
                SamChainSource::JsonEscapedBytes(19),
                true,
                &clean,
                anchor,
                32,
                31,
                1024,
                vocab,
                &[],
            )
            .is_none()
        );
        assert_eq!(
            plan_nemochonk_sam_chain(
                SamChainSource::JsonEscapedBytes(20),
                true,
                &clean,
                anchor,
                32,
                31,
                1024,
                vocab,
                &[],
            )
            .expect("20 bytes -> K=8")
            .len(),
            8
        );
        assert_eq!(
            plan_nemochonk_sam_chain(
                SamChainSource::JsonEscapedBytes(24),
                false,
                &clean,
                anchor,
                32,
                31,
                1024,
                vocab,
                &[],
            )
            .expect("24 bytes -> K=16")
            .len(),
            16
        );
        assert_eq!(
            plan_nemochonk_sam_chain(
                SamChainSource::JsonEscapedBytes(32),
                true,
                &clean,
                anchor,
                32,
                31,
                1024,
                vocab,
                &[],
            )
            .expect("32 bytes + full_accept -> K=32")
            .len(),
            32
        );
    }

    #[test]
    fn json_escaped_tool_args_detection_unescape_search_and_alignment() {
        // 1. Detect open `[TOOL_CALLS] ... [ARGS]` region properly.
        let history_open = vec![10, TEKKEN_TOOL_CALLS_ID, 200, 201, TEKKEN_ARGS_ID, 300, 301];
        assert_eq!(
            find_open_tool_args_start(
                &history_open,
                TEKKEN_TOOL_CALLS_ID,
                TEKKEN_ARGS_ID,
                TEKKEN_EOS_ID,
            ),
            Some(5)
        );
        // Before `[ARGS]` (inside tool name) -> None.
        let history_name = vec![10, TEKKEN_TOOL_CALLS_ID, 200, 201];
        assert_eq!(
            find_open_tool_args_start(
                &history_name,
                TEKKEN_TOOL_CALLS_ID,
                TEKKEN_ARGS_ID,
                TEKKEN_EOS_ID,
            ),
            None
        );
        // After EOS -> None.
        let history_closed = vec![
            10,
            TEKKEN_TOOL_CALLS_ID,
            200,
            TEKKEN_ARGS_ID,
            300,
            TEKKEN_EOS_ID,
            400,
        ];
        assert_eq!(
            find_open_tool_args_start(
                &history_closed,
                TEKKEN_TOOL_CALLS_ID,
                TEKKEN_ARGS_ID,
                TEKKEN_EOS_ID,
            ),
            None
        );

        // 2. Odd vs even unescaped `"` count + JSON unescape (`\n`, `\t`, `\r`, `\"`, `\\`).
        let args_tail =
            r#"{"path": "a.rs", "content": "fn greet() {\n\tprintln!(\"hi\\\\there\");\r\n"#;
        let mut in_str = false;
        let mut esc = false;
        let open_pos = update_json_string_state(args_tail, &mut in_str, &mut esc)
            .expect("should find opening quote");
        assert!(
            in_str && !esc,
            "odd unescaped quote means inside JSON string"
        );
        let str_slice = &args_tail[open_pos..];
        let (win, needle) = json_unescape_tail(str_slice).expect("should unescape needle");
        assert_eq!(win, str_slice);
        assert_eq!(needle, "fn greet() {\n\tprintln!(\"hi\\\\there\");\r\n");

        // Closed JSON string (even unescaped quotes) -> in_str == false.
        let closed_tail = r#"{"path": "a.rs", "content": "done"}"#;
        let mut in_str2 = false;
        let mut esc2 = false;
        let _ = update_json_string_state(closed_tail, &mut in_str2, &mut esc2);
        assert!(!in_str2);

        // Trailing lone backslash -> escaped == true -> decline cleanly.
        let trailing_bs = r#"{"content": "hello world with long text \"#;
        let mut in_str3 = false;
        let mut esc3 = false;
        let _ = update_json_string_state(trailing_bs, &mut in_str3, &mut esc3);
        assert!(in_str3 && esc3);

        // Slice-boundary escape safety (> 128 bytes where cut lands inside `\n`).
        let long_escaped = format!("{}\\n{}", "a".repeat(20), "b".repeat(127));
        let (long_win, long_raw) =
            json_unescape_tail(&long_escaped).expect("should skip split escape cleanly");
        assert_eq!(long_win, "b".repeat(127));
        assert_eq!(long_raw, "b".repeat(127));

        // 3. Reverse-search mirror (most recent match wins!) + escape + tokenize + align.
        let mirror = concat!(
            "OLD COPY:\n",
            "fn greet() {\n\tprintln!(\"hi\\\\there\");\r\n",
            "    let old_val = 1;\n",
            "}\n",
            "NEW COPY:\n",
            "fn greet() {\n\tprintln!(\"hi\\\\there\");\r\n",
            "    let new_val = 42;\n    return new_val;\n}\n",
        );
        let (esc_prefix, esc_suffix) = find_json_escaped_lookup_window(mirror, &needle, win)
            .expect("should match most recent copy in mirror");
        assert!(
            esc_suffix.starts_with("    let new_val = 42;\\n"),
            "most recent match must win, got: {esc_suffix}"
        );

        // Deterministic byte-level tokenizer to verify clean alignment & continuation extraction.
        let byte_encode = |s: &str| -> Result<Vec<u32>> {
            Ok(s.as_bytes().iter().map(|&b| 100 + u32::from(b)).collect())
        };
        let mut hist = vec![TEKKEN_TOOL_CALLS_ID, 50, TEKKEN_ARGS_ID];
        hist.extend(byte_encode(args_tail).expect("encode"));
        let anchor = *hist.last().expect("anchor");

        let cont =
            align_json_escaped_continuations(&esc_prefix, &esc_suffix, &hist, anchor, byte_encode)
                .expect("clean alignment should yield continuations");
        let expected_suffix_toks = byte_encode(&esc_suffix).expect("encode suffix");
        assert_eq!(cont, expected_suffix_toks);

        // Feed continuations straight into `plan_nemochonk_sam_chain` -> K = 32 with full accept.
        let chain = plan_nemochonk_sam_chain(
            SamChainSource::JsonEscapedBytes(win.len()),
            true,
            &cont,
            anchor,
            32,
            31,
            1024,
            1024,
            &[TEKKEN_EOS_ID],
        )
        .expect("should produce K=32 chain from JSON-escaped continuations");
        assert_eq!(chain.len(), 32);
        assert_eq!(chain[0], anchor);
        assert_eq!(&chain[1..], &expected_suffix_toks[..31]);

        // Mismatched anchor declines cleanly to None (zero-sync MTP-3 fallback).
        let wrong_anchor = anchor + 1;
        let mut bad_hist = hist.clone();
        *bad_hist.last_mut().expect("last") = wrong_anchor;
        assert!(
            align_json_escaped_continuations(
                &esc_prefix,
                &esc_suffix,
                &bad_hist,
                wrong_anchor,
                byte_encode,
            )
            .is_none()
        );
    }

    #[test]
    fn incremental_tool_args_tracker_matches_full_scan_every_step() {
        let mut stream: Vec<u32> = vec![
            TEKKEN_BEGIN_INST_ID,
            100,
            101,
            TEKKEN_END_INST_ID,
            // Stray `[ARGS]` with no `[TOOL_CALLS]` -> None.
            TEKKEN_ARGS_ID,
            102,
            // Valid `[TOOL_CALLS] name [ARGS] payload` -> Some.
            TEKKEN_TOOL_CALLS_ID,
            200,
            201,
            TEKKEN_ARGS_ID,
            300,
            301,
            // Second `[ARGS]` without a fresh `[TOOL_CALLS]` -> None.
            TEKKEN_ARGS_ID,
            302,
            // Consecutive `[TOOL_CALLS]` then `[ARGS]` -> Some.
            TEKKEN_TOOL_CALLS_ID,
            TEKKEN_TOOL_CALLS_ID,
            202,
            TEKKEN_ARGS_ID,
            303,
            // Closed by `</s>`.
            TEKKEN_EOS_ID,
            304,
            // Closed by `[TOOL_RESULTS]` / `[/TOOL_RESULTS]`.
            TEKKEN_TOOL_CALLS_ID,
            203,
            TEKKEN_ARGS_ID,
            305,
            TEKKEN_BEGIN_TOOL_RESULTS_ID,
            306,
            TEKKEN_END_TOOL_RESULTS_ID,
        ];
        // Exact 64-token distance (`idx - tc_idx == 64`): valid (`Some`).
        stream.push(TEKKEN_TOOL_CALLS_ID);
        stream.extend(std::iter::repeat_n(400u32, 63));
        stream.push(TEKKEN_ARGS_ID);
        stream.push(401);
        stream.push(TEKKEN_EOS_ID);
        // 65-token distance (`idx - tc_idx == 65`): invalid (`None`).
        stream.push(TEKKEN_TOOL_CALLS_ID);
        stream.extend(std::iter::repeat_n(402u32, 64));
        stream.push(TEKKEN_ARGS_ID);
        stream.push(403);

        let mut tracker = ToolArgsTracker::default();
        for end in 0..=stream.len() {
            let prefix = &stream[..end];
            let expected = find_open_tool_args_start(
                prefix,
                TEKKEN_TOOL_CALLS_ID,
                TEKKEN_ARGS_ID,
                TEKKEN_EOS_ID,
            );
            let actual =
                tracker.update(prefix, TEKKEN_TOOL_CALLS_ID, TEKKEN_ARGS_ID, TEKKEN_EOS_ID);
            assert_eq!(actual, expected, "mismatch at prefix len {end}");
        }

        // Truncation resets and matches full scan cleanly.
        let truncated = &stream[..12];
        assert_eq!(
            tracker.update(
                truncated,
                TEKKEN_TOOL_CALLS_ID,
                TEKKEN_ARGS_ID,
                TEKKEN_EOS_ID,
            ),
            find_open_tool_args_start(
                truncated,
                TEKKEN_TOOL_CALLS_ID,
                TEKKEN_ARGS_ID,
                TEKKEN_EOS_ID,
            )
        );
    }

    #[test]
    fn incremental_sam_sync_appends_across_mtp3_fallback_and_rebuilds_on_divergence() {
        let mut idx = LookupIndex::new();
        let mut synced_len = 0usize;

        // Cold init uses full sync_history.
        let mut hist: Vec<u32> = (1000..1128).collect();
        assert!(sync_lookup_index_incremental(
            &mut idx,
            &mut synced_len,
            &hist
        ));
        assert_eq!(synced_len, hist.len());
        assert_eq!(idx.total_len(), hist.len());

        // Same-length steady state takes O(1) fast path (no full sync).
        assert!(!sync_lookup_index_incremental(
            &mut idx,
            &mut synced_len,
            &hist
        ));

        // MTP-3 fallback commits 3 tokens per cycle -> O(1) incremental append.
        hist.extend_from_slice(&[1000, 1001, 1002]);
        assert!(!sync_lookup_index_incremental(
            &mut idx,
            &mut synced_len,
            &hist
        ));
        assert_eq!(synced_len, hist.len());
        assert_eq!(idx.total_len(), hist.len());

        hist.extend_from_slice(&[1003, 1004, 1005]);
        assert!(!sync_lookup_index_incremental(
            &mut idx,
            &mut synced_len,
            &hist
        ));
        let (ml, props) = idx.propose_chain(16);
        assert_eq!(ml, 6);
        assert_eq!(&props[..4], &[1006, 1007, 1008, 1009]);

        // Divergence at front/middle/tail triggers full sync_history rebuild.
        let mut diverged_front = hist.clone();
        diverged_front[0] = 9999;
        assert!(sync_lookup_index_incremental(
            &mut idx,
            &mut synced_len,
            &diverged_front
        ));
        assert_eq!(synced_len, diverged_front.len());
        assert_eq!(idx.tokens()[0], 9999);

        // Truncation triggers full sync_history rebuild.
        let truncated = &diverged_front[..40];
        assert!(sync_lookup_index_incremental(
            &mut idx,
            &mut synced_len,
            truncated
        ));
        assert_eq!(synced_len, 40);
        assert_eq!(idx.total_len(), 40);
    }
}
