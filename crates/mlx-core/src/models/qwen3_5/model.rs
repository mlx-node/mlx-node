use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use napi::bindgen_prelude::*;
use napi::threadsafe_function::ThreadsafeFunctionCallMode;
use napi_derive::napi;
use tracing::{debug, info, warn};

use crate::array::MxArray;
use crate::engine::backend::{
    ChatBackend, ChunkSink, DecodeStep, MtpBackend, MtpStepper, MtpTurnSetup, PagedBackend,
    PagedPrefix, ResetScope, SaveStateArgs, SpecFrontier, ThinkingSetup, TrainBackend, TurnOutput,
    TurnSetup, WholeTurnArgs,
};
use crate::engine::cmd::{ChatCmd, FromTrainCmd, TrainCmd, handle_train_cmd};
use crate::engine::hybrid_scheduler::HybridSchedulerBackend;
use crate::engine::plan::{
    DecoderPlan, ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan, SpeculativeKind,
    SpeculativePlan,
};
use crate::engine::recurrent_state::{HYBRID_LIVE_STATE_UNITS, RecurrentStateTable};
use crate::engine::spec_owner::SpecOwner;
use crate::inference_trace::{
    elapsed_ms, enabled as inference_trace_enabled, write as write_inference_trace,
};
use crate::model_thread::ResponseTx;
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Embedding, Linear, RMSNorm};
use crate::sampling::{SamplingConfig, sample};
use crate::stream::{Stream, StreamContext};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
use crate::transformer::paged_policy::record_decode_wave;

use crate::engine;
use crate::engine::mtp_decode;
use crate::engine::{
    apply_all_penalties_with_prompt_len, compute_performance_metrics, finalize_chat_result,
    save_cache_state_direct, verify_cache_prefix_direct,
};
use crate::models::qwen3_5::config::Qwen3_5Config;
use crate::models::qwen3_5::decoder_layer::DecoderLayer;
use crate::models::qwen3_5::dflash2_state::trace::{DropKind, PrefixTracker, reset_drop_site};
use crate::models::qwen3_5::gdn_checkpoint_store::{
    GdnCheckpointLineage, compute_paged_prefix_block_hashes,
    find_longest_valid_gdn_checkpoint_index, gdn_retention_caps, prune_gdn_checkpoints,
    replay_gdn_cache_and_commit,
};
use crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
use crate::models::qwen3_5::mtp::Qwen3_5MTPModule;
use crate::models::qwen3_5::persistence;
use crate::vision::qwen::encoder::QwenVisionEncoder;
use crate::vision::qwen::processing::QwenImageProcessor;
use crate::vision::qwen::prompt::{
    IMAGE_TOKEN_ID, expanded_prompt_token_count, inject_image_placeholders,
};

// This stays a FILE, not `model/mod.rs`: promoting it re-roots every
// `#[path]`-declared child in the family. The seams live in `model/`.
#[cfg(not(feature = "test-hooks"))]
mod chat_backend;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod chat_backend;
#[cfg(not(feature = "test-hooks"))]
mod commands;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod commands;
#[cfg(not(feature = "test-hooks"))]
mod flat_dflash2;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod flat_dflash2;
#[cfg(not(feature = "test-hooks"))]
mod forward;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod forward;
#[cfg(not(feature = "test-hooks"))]
mod gdn_prefix;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod gdn_prefix;
#[cfg(not(feature = "test-hooks"))]
mod lifecycle;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod lifecycle;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use lifecycle::LentRecurrent;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use lifecycle::{LentRecurrent, cold_tier_config_json};
#[cfg(not(feature = "test-hooks"))]
mod mtp;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod mtp;
#[cfg(not(feature = "test-hooks"))]
mod paged_backend;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged_backend;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use paged_backend::PAGED_STEPS;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod restore;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod restore;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use restore::{AWAIT_READERS, COLD_LANDINGS, REFUSED_LANDINGS, RETRIES};
#[cfg(not(feature = "test-hooks"))]
mod paged_turn;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod paged_turn;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod scheduled_mtp;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod scheduled_mtp;
#[cfg(not(feature = "test-hooks"))]
mod state;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod state;
#[cfg(not(feature = "test-hooks"))]
mod training;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod training;

// Facade: the names the seams publish back into this hub.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use self::chat_backend::resolve_qwen35_chat_params;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use self::commands::{Qwen35Cmd, Qwen35FamilyCommand};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use self::commands::{Qwen35Cmd, Qwen35FamilyCommand};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use self::forward::{
    DFlash2LogitsSpan, PREFILL_STEP_SIZE, async_eval_layer_caches, chunked_prefill,
    chunked_prefill_with_size, eval_layer_caches, forward_dflash2_eager_with_taps,
    forward_dflash2_eager_with_taps_deferred, forward_dflash2_eager_with_taps_deferred_tree,
    forward_inner, forward_pre_norm_inner, partition_prefill_chunks, project_logits_from_hidden,
};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use self::forward::{
    DFlash2LogitsSpan, PREFILL_STEP_SIZE, async_eval_layer_caches, eval_layer_caches,
    forward_dflash2_eager_with_taps, forward_dflash2_eager_with_taps_deferred,
    forward_dflash2_eager_with_taps_deferred_tree, partition_prefill_chunks,
};
#[cfg(not(feature = "test-hooks"))]
use self::forward::{
    chunked_prefill, forward_inner, forward_pre_norm_inner, project_logits_from_hidden,
};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use self::mtp::Qwen35Decode;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use self::mtp::{DenseMtpStepper, Qwen35Decode};
#[cfg(not(feature = "test-hooks"))]
use self::paged_backend::{Qwen35PrefixState, StreamSender};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use self::paged_backend::{Qwen35PrefixState, StreamSender};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use self::state::{
    DenseGdnCheckpointStoreTrace, DenseGdnHistoryCheckpoint, DenseGdnPrefixCheckpoint,
    DenseGdnPrefixPreparation, ParkedBarrierSession, TokenPrefixMismatchTrace,
    apply_qwen35_dense_planned_decoder, arrays_bits_equal_for_test,
    clone_dense_linear_layer_caches, constrain_paged_context_params, dense_paged_frontier_skew,
    dense_paged_linear_caches_ready, fresh_dense_layer_caches, qwen35_dense_media_plan,
    qwen35_dense_session_media, qwen35_dense_session_media_matches_payloads,
    qwen35_dense_vision_active, token_prefix_mismatch_trace,
};
#[cfg(not(feature = "test-hooks"))]
use self::state::{
    DenseGdnCheckpointStoreTrace, DenseGdnHistoryCheckpoint, DenseGdnPrefixCheckpoint,
    DenseGdnPrefixPreparation, ParkedBarrierSession, apply_qwen35_dense_planned_decoder,
    clone_dense_linear_layer_caches, dense_paged_frontier_skew, dense_paged_linear_caches_ready,
    fresh_dense_layer_caches, qwen35_dense_media_plan, qwen35_dense_session_media,
    qwen35_dense_session_media_matches_payloads,
};
#[cfg(not(feature = "test-hooks"))]
pub(crate) use self::state::{
    TokenPrefixMismatchTrace, arrays_bits_equal_for_test, constrain_paged_context_params,
    qwen35_dense_vision_active, token_prefix_mismatch_trace,
};
use crate::engine::scheduler::context_output_budget;
use crate::vision::qwen::cache::{VisionCache, VisionCacheInner};

#[cfg(not(feature = "test-hooks"))]
pub(crate) type Qwen35SchedulerState =
    crate::engine::hybrid_scheduler::HybridSchedulerState<Qwen35Inner>;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub type Qwen35SchedulerState = crate::engine::hybrid_scheduler::HybridSchedulerState<Qwen35Inner>;

/// The text admission width a dense or MoE load reports to the server:
/// the decode lanes its plan granted (`lanes`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn qwen35_max_concurrent_sequences(paged_active: bool, lanes: u32) -> u32 {
    qwen35_max_concurrent_sequences_impl(paged_active, lanes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn qwen35_max_concurrent_sequences(paged_active: bool, lanes: u32) -> u32 {
    qwen35_max_concurrent_sequences_impl(paged_active, lanes)
}

fn qwen35_max_concurrent_sequences_impl(paged_active: bool, lanes: u32) -> u32 {
    if paged_active && !Qwen35SchedulerState::force_serial() {
        crate::engine::hybrid_scheduler::scheduler_max_num_seqs_for(lanes as usize) as u32
    } else {
        1
    }
}

// The shared model-id counter lives in `crate::engine::compiled_lock` so the
// dense + MoE families draw from one id space (per-instance ids never
// overlap). Re-exported here for unqualified use by this module's
// `Qwen35Inner::new`; MoE imports it from `crate::engine::compiled_lock`
// directly.
pub(crate) use crate::engine::compiled_lock::QWEN35_MODEL_ID_COUNTER;

/// Internal model state owned exclusively by the dedicated model thread.
///
/// No `Arc<RwLock<>>` — the model thread has sole ownership of all inference
/// and training state. Training commands are routed via `TrainingDispatch`.
mod inner_vis {
    use super::*;
    pub struct Qwen35Inner {
        pub config: Qwen3_5Config,
        /// MoE-specific parameters when this instance backs a `Qwen3_5MoeModel`;
        /// `None` for dense Qwen3.5 / Qwen3.8 models.
        pub moe_config: Option<super::super::config::Qwen35MoeParams>,
        /// Preserves row-exact quantized matmul semantics in batched MoE decode
        /// waves when quantized weights are sensitive to 1-ULP router input deltas.
        pub row_exact_decode_projections: bool,
        /// Adaptive GPU verify-row budget tracker used by MoE DFlash2 decode.
        pub dflash2_verify_budget: super::super::verify_budget::VerifyBudget,
        /// The in-flight turn's cooperative-cancel flag, installed by the
        /// sync and streaming session wrappers via
        /// [`ChatBackend::set_turn_cancel_flag`] and cleared (`None`) in their
        /// turn epilogue on every exit path.
        /// Threaded into the engine AR prefill chunk loops (flat
        /// `chunked_prefill` from `ChatBackend::prefill`, paged
        /// `run_paged_prefill_chunk_with_size` from
        /// `PagedBackend::paged_prefill`); a set flag aborts at the next
        /// chunk boundary with the distinguished `"prefill cancelled"` error,
        /// riding the engine's fail-closed prefill-`Err` arms. The family's MTP,
        /// vision, hidden-state replay, and GDN replay cores thread the same flag;
        /// single-shot prefills remain the documented residual window.
        pub turn_cancel: Option<Arc<AtomicBool>>,
        /// Turn-constant layer classification (`Linear` vs `FullAttentionPaged`),
        /// computed once in [`Self::new`] instead of re-derived on every paged
        /// decode step. Pure function of the immutable `config`. Mirrors the
        /// `Gemma4Inner::layer_kinds` caching pattern.
        pub layer_kinds: Vec<crate::models::qwen3_5::decoder_layer::Qwen3_5LayerKind>,
        pub embedding: Embedding,
        pub layers: Vec<DecoderLayer>,
        pub final_norm: RMSNorm,
        pub lm_head: Option<LinearProj>,
        pub clef_head: Option<crate::models::clef::head::JointHead>,
        pub clairic_head: Option<crate::models::clairic::head::ClairicHead>,
        pub clairic_grammar: Option<Arc<mlx_clairic::grammar::GrammarEngine>>,
        pub clairic_multimodal: crate::models::qwen3_5::config::Qwen3_5MultimodalTokens,
        pub clairic_profile: Option<mlx_clairic::profile::ClairicProfile>,
        pub(crate) clairic_cache: crate::models::clairic::persistent_cache::ClairicPersistentCache,
        pub prism_hadamard: Option<crate::quant::prism_hadamard::PrismHadamardRuntime>,
        /// Optional external DFlash2 companion. When installed it takes
        /// precedence over the target checkpoint's inline one-layer MTP head.
        pub dflash2: Option<crate::models::qwen3_5::dflash2::DFlash2Model>,
        pub dflash2_context: Option<crate::models::qwen3_5::dflash2::DFlash2ContextCache>,
        pub dflash2_turn_state: Option<crate::models::qwen3_5::dflash2_turn::DFlash2TurnState>,
        /// The DFlash2 stepper's lane while its verify's claim may suspend it.
        pub dflash2_lane: Option<crate::models::qwen3_5::dflash2_decode::DFlash2Lane>,
        /// The serial text decode running, which a host refusal suspends.
        pub serial_decode: Option<crate::models::qwen3_5::dflash2_turn::SerialDecode>,
        pub dflash2_prefix: PrefixTracker,
        pub dflash2_states: crate::models::qwen3_5::dflash2_state::paged::DFlash2States,
        /// Scheduled DFlash2 lanes that reach verify in one step run one verify
        /// wave (`scheduled_dflash2::run_wave`); decided at the draft's load.
        pub dflash2_wave_ready: bool,
        /// Scheduled prefill units between their passes, by sequence.
        pub prefill_runs:
            std::collections::HashMap<u32, crate::models::qwen3_5::dflash2_turn::ScheduledDraftRun>,
        /// The last launch's measured layer times.
        pub prefill_pass_rates: crate::models::qwen3_5::paged_forward::PassRates,
        /// The one clock the allocator, the DFlash2 store, the GDN ladder and
        /// history entries and the scheduler's idle owners stamp with.
        pub cache_recency: Arc<mlx_paged_attn::CacheRecency>,
        /// The load's memory plan; `None` when the working set is unreadable
        /// or the load serves no planned lane.
        pub memory_plan: Option<crate::engine::memory_plan::MemoryPlan>,
        /// This model's registration with the memory governor, from its paged
        /// pool's load to its drop.
        pub memory_registration: Option<crate::engine::governor::governor::ModelGuard<'static>>,
        /// `--max-memory`: it only lowers the automatic hard budget.
        pub max_memory_bytes: Option<u64>,
        /// The load's SSD tier options; a model built without a load keeps none.
        pub disk_options: crate::disk_tier::DiskTierOptions,
        /// `--max-context`: the context every turn may hold, at most the plan's.
        pub max_context: Option<u32>,
        /// `--decode-share` (Splash `EngineConfig::decodeShare`).
        pub decode_share: f64,
        /// `--activations` (Splash `Int8Activations`): the paged pool's
        /// attention scores INT8 queries where that is faster.
        pub activations: crate::transformer::Activations,
        /// The GGUF planes attached to this load's projections: the attached
        /// plan, on the product walk.
        pub planes: Option<crate::utils::gguf_planes::PlanesPlan>,
        /// Same latch for the compiled CLEF decide backbone. Per-model state
        /// (not thread-local) so it sticks regardless of which thread runs
        /// `decide_clef`.
        pub clef_compiled_decide_disabled: bool,
        /// Prompt lengths already given a compiled decide tape. `shapeless =
        /// false` keys the C++ compile cache per T with no eviction; the set
        /// caps the number of distinct tapes a model accumulates — further
        /// lengths take the eager backbone.
        pub clef_compiled_decide_shapes: std::collections::HashSet<i64>,
        /// Cached detached `(conv_dtype, conv_zero, state_zero)` pair reused across
        /// stateless `decide_clef` CUDA calls so linear layers avoid reallocating
        /// and sync-evaluating fresh zero states on every request. Safe to share
        /// because `decide_clef` passes clones in fresh 2-slot `ArraysCache::new(2)`
        /// (no slot-2 `state_dst`) and retaining a reference here prevents donation.
        pub clef_cuda_gdn_zeros: Option<(crate::array::DType, MxArray, MxArray)>,
        pub caches: Option<Vec<Qwen3_5LayerCache>>,
        pub tokenizer: Option<Arc<Qwen3Tokenizer>>,
        pub vision_encoder: Option<Arc<QwenVisionEncoder>>,
        pub image_processor: Option<Arc<QwenImageProcessor>>,
        pub spatial_merge_size: Option<i32>,
        pub vision_cache: VisionCache,
        pub cached_token_history: Vec<u32>,
        pub cached_image_key: Option<u64>,
        /// Absolute expanded-token positions paired with all four per-image digest
        /// words for the live paged request. These keys must remain attached to
        /// the image-conditioned prefix when a later text turn extends it and
        /// re-finalizes the request in the shared prefix cache.
        pub cached_paged_image_token_positions: Vec<(u32, u64)>,
        pub cached_rope_deltas: Option<i32>,
        /// Optional block-boundary tracker installed by `vision_paged_turn_core`
        /// during DFlash2 decode so turn-end `Ordinary` image-keyed states cover
        /// all full blocks of `prompt + reply`.
        pub dflash2_decode_boundary_tracker:
            Option<crate::models::qwen3_5::dflash2_decode::DecodeBoundaryTracker>,
        /// Latest full-block snapshot (`linear` + `DraftContextWindow`) produced
        /// by `dflash2_decode_boundary_tracker` when DFlash2 decode finishes.
        pub dflash2_turn_end_snapshot:
            Option<crate::models::qwen3_5::dflash2_decode::TurnEndBoundarySnapshot>,
        pub model_id: u64,
        pub active_cache_owner_id: String,
        pub gdn_root_cache_owner_id: Option<String>,
        pub gdn_root_cache_owner_is_explicit: bool,
        pub gdn_prefix_checkpoints: VecDeque<DenseGdnPrefixCheckpoint>,
        pub gdn_last_history_checkpoint: Option<DenseGdnHistoryCheckpoint>,
        /// The replay point each running turn restored from (Splash
        /// `StateCache::useState`): no reclaim unit until its use ends.
        pub gdn_in_use: HashMap<SeqId, crate::engine::governor::ledger::UnitKey>,
        /// Set by the GDN lookups on a hit; the prepare moves it into
        /// `gdn_in_use`.
        pub gdn_restored_from: Option<crate::engine::governor::ledger::UnitKey>,
        /// The finishing paged turn's sequence, read before its request is
        /// released: the history save ends its replay-point use on every
        /// terminal path (Splash `Engine::release`).
        pub paged_turn_seq: Option<SeqId>,
        /// Set when the infallible [`PagedBackend::finalize_paged_turn`] hook could
        /// not register or release the adapter request. The engine calls
        /// `save_paged_history` immediately afterwards, so that save must consume
        /// this latch and refuse to republish placeholder-token history as a live
        /// image-derived session.
        pub paged_finalize_failed: bool,
        /// Block-paged KV adapter (vLLM-style refcounted prefix cache) for
        /// full-attention layers.
        ///
        /// Built at load on Metal; `None` off Metal. When
        /// `Some(...)`, full-attention layers route through this adapter
        /// while linear-attention (GDN) layers stay on
        /// `Qwen3_5LayerCache::Linear` with no cross-request prefix reuse.
        /// Paged turns run the pure-Rust eager paged forward
        /// (`paged_forward::run_paged_prefill_chunk` / `run_paged_decode_step`).
        pub paged_adapter: Option<PagedKVCacheAdapter>,
        /// Request-keyed GDN state for the hybrid scheduler lane. Full-attention
        /// K/V remains in `paged_adapter`; each table value contains only the
        /// corresponding request's two GDN arrays at every linear layer.
        ///
        /// The table caps live units at the plan's decode lanes (at most
        /// eight). One state may be temporarily
        /// activated in `caches` for serial prefill/finalization, so activation
        /// first parks the previous owner and then removes the next owner from the
        /// table. Batched decode parks the active owner and stacks table rows.
        pub scheduled_recurrent: RecurrentStateTable<Vec<Qwen3_5LayerCache>>,
        pub scheduled_mtp: crate::models::qwen3_5::scheduled_mtp::ScheduledMtpState,
        pub active_scheduled_seq: Option<SeqId>,
        /// Stashed barrier seq 0 live session state while scheduled text sequences
        /// (`seq_id != 0`) borrow `caches`, `cached_token_history`, and history
        /// checkpoints. Restored before barrier admission so scheduled turns never
        /// clobber or clear barrier seq 0's live session.
        pub parked_barrier_session: Option<ParkedBarrierSession>,
        /// One-shot staged DFlash2 restore verified and claimed BEFORE releasing
        /// live image seq 0, consumed immediately by `prime_dspark_prefix_state`.
        pub pending_image_dflash2_restore:
            Option<crate::models::qwen3_5::dflash2_turn::StagedParkedRestore>,
        /// True while a live image-derived text continuation runs on the live AR
        /// fallback lane of a DFlash2-loaded model so `PagedBackend` keeps seq 0
        /// live instead of bouncing back into `prime_dspark_prefix_state`.
        pub live_image_ar_turn: bool,
        /// The engine-computed
        /// accepted-but-unemitted tail of the most recent PAGED MTP turn. The
        /// paged epilogues record it (instead of discarding the turn outcome) so
        /// tests can verify the mid-cycle GDN rewind actually had a tail to act on.
        pub paged_mtp_last_rollback_unemitted: usize,
        /// Count of paged MTP mid-cycle stops whose GDN recurrent state was
        /// tape-replayed back to the drop-last-of-emitted frontier
        /// (`DenseMtpStepper::rollback_unemitted`, Paged arm). A rewind path that
        /// silently goes dead shows up as this staying flat while
        /// `paged_mtp_gdn_invalidations` climbs.
        pub paged_mtp_gdn_rewinds: u64,
        /// Count of paged GDN invalidations: a failed mid-cycle GDN rewind, or an
        /// epilogue frontier disagreement that armed `paged_gdn_state_dirty`.
        pub paged_mtp_gdn_invalidations: u64,
        /// Refuse-to-persist latch for the paged dense GDN state. Armed when a
        /// paged epilogue's frontier check finds the adapter's recorded token
        /// count disagreeing with the drop-last history it is about to persist.
        /// While armed: `remember_dense_gdn_history_checkpoint` refuses to store
        /// (and drops the stale checkpoint), and `prepare_dense_gdn_prefix_state`
        /// skips every live/history reuse arm, falling to a recompute source
        /// (checkpoint-ladder replay, cold sidecar, or full GDN re-prefill).
        /// Cleared after a recompute arm runs and on release/reset. The heal is
        /// GDN-only — the adapter's content-addressed K/V stays live/registered.
        pub paged_gdn_state_dirty: bool,
        /// Test-only one-shot: force the next epilogue frontier check to report a
        /// mismatch so the `paged_gdn_state_dirty` refuse-and-heal path can be
        /// exercised deterministically.
        pub paged_gdn_force_mismatch_for_test: bool,
        /// The arm the most recent `prepare_dense_gdn_prefix_state` resolved to
        /// (`"live"`, `"last_history"`, …). Test observability only — the trace
        /// line carrying the same value needs a tracing subscriber to see.
        pub last_gdn_prefix_prepare_state: &'static str,
        /// Training state owned by the model thread.
        /// Created when `InitTraining` command is received, destroyed when training ends.
        pub training_state: Option<crate::training_state::ModelThreadTrainingState>,
        /// The model's wired residency; `None` for test inners, CLEF and once
        /// training starts.
        pub wired: Option<Arc<crate::stream::WiredResidency>>,
        /// Optional Multi-Token Prediction head.
        ///
        /// Constructed when `config.n_mtp_layers > 0`. The speculative decode loop
        /// is the only intended caller; the single-token decode path ignores this
        /// field. Weight loading is performed by `persistence::apply_weights_inner`
        /// after the main per-layer weights are loaded.
        pub mtp: Option<Qwen3_5MTPModule>,
        /// True only after persistence has seen a complete MTP tensor set and
        /// applied it to `mtp`. The module may exist from config alone; this
        /// flag prevents random-init MTP modules from advertising capability.
        pub mtp_weights_loaded: bool,
        /// Aggregated first-draft acceptance counts (accepted / attempted at
        /// draft slot 0) across completed depth-1 MTP turns, recorded by the
        /// engine's `run_mtp_turn` end-of-turn hook. The MTP acceptance gate
        /// ([`Self::mtp_gate_allows`]) disables speculation for the NEXT
        /// depth-1 turn only when a 95% confidence bound on the aggregate
        /// rate is below the break-even — so a single undersampled turn or a
        /// short bad streak from a healthy head cannot wrongly gate. `None`-
        /// equivalent (attempted == 0) = no history yet (the first turn
        /// probes), the gate re-probed after
        /// [`mtp_decode::MTP_ACCEPT_GATE_REPROBE_TURNS`] gated turns, or a
        /// full session reset cleared it.
        pub mtp_draft_accepted: u64,
        pub mtp_draft_attempted: u64,
        /// Consecutive turns the MTP acceptance gate has blocked; after
        /// [`mtp_decode::MTP_ACCEPT_GATE_REPROBE_TURNS`] gated turns the gate
        /// re-probes (the aggregate resets to zero) so a later easier turn
        /// can re-enable speculation.
        pub mtp_gated_turns: u32,
        /// One-shot hint set before `engine::paged_turn::run_paged_turn` when the
        /// turn plans native paged MTP. Consumed by `PagedBackend::paged_prefill`
        /// so a cold prefill (`effective_cached_prefix_len == 0`) retains the
        /// post-`final_norm` prompt hidden states for `begin_mtp_decode`'s
        /// committed-history prompt seed.
        pub want_paged_mtp_prompt_hidden: bool,
        /// Stashed `(prompt_hidden, prompt_hidden_ids)` captured during
        /// `PagedBackend::paged_prefill` for `run_paged_speculative_decode`.
        /// Cleared on speculative admission refusal, turn finalization, abort, and
        /// cache reset so stale hidden tensors never outlive one turn.
        pub pending_prompt_hidden: Option<(MxArray, Vec<u32>)>,
        /// Whether the CURRENT generic-flow turn is streaming. Set by the
        /// [`ChatBackend::profiler_label`] hook (the session core calls it
        /// exactly once per generic-flow turn, before `begin_decode`);
        /// consumed by [`ChatBackend::begin_decode`]'s
        /// profiler relabel, which must pick the `chat_*` vs `chat_stream_*`
        /// label family (`TurnSetup` does not carry streaming-ness).
        /// Whole-turn override paths (vision/paged/MTP) never consult it.
        pub turn_is_streaming: Cell<bool>,
        /// Sampling + stop-token defaults parsed from the checkpoint's
        /// `generation_config.json` at load time. Empty for checkpoints that
        /// ship no such file. Consumed by the [`ChatBackend`] sampling/EOS
        /// hooks and the raw `generate` loop.
        pub gen_defaults: crate::engine::ModelGenerationDefaults,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use inner_vis::Qwen35Inner;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use inner_vis::Qwen35Inner;

/// Test-only between-turn snapshot of the paged-MTP GDN bookkeeping, read via
/// [`Qwen35FamilyCommand::MtpPagedGdnStateForTest`]. Serialized behind the model thread,
/// so it observes the fully-finalized preceding turn.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct MtpPagedGdnStateForTest {
    /// Whether the block-paged adapter is installed (the paged MTP lane).
    pub paged_active: bool,
    /// `cached_token_history.len()` — the committed drop-last history.
    pub history_len: usize,
    /// Engine-computed accepted-but-unemitted tail of the most recent paged
    /// MTP turn (`paged_mtp_last_rollback_unemitted`).
    pub last_rollback_unemitted: usize,
    /// Mid-cycle GDN rewinds performed (`paged_mtp_gdn_rewinds`).
    pub gdn_rewinds: u64,
    /// GDN invalidations: failed rewinds + epilogue frontier disagreements.
    pub gdn_invalidations: u64,
    /// Whether the refuse-to-persist latch is currently armed.
    pub state_dirty: bool,
    /// Whether a GDN history checkpoint is currently stored.
    pub has_history_checkpoint: bool,
    /// The arm the most recent `prepare_dense_gdn_prefix_state` resolved to.
    pub last_prefix_prepare_state: &'static str,
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct Qwen35LoadOptions {
    /// External DFlash2 checkpoint directory compatible with the target model.
    pub draft_model_path: Option<String>,
    /// Element format of the full-attention K/V, the block-paged pool's and
    /// the flat cache's: `'int8'` (per-token symmetric int8 rows with one
    /// fp32 scale each — half the K/V memory and read bandwidth) or
    /// `'bf16'`. When neither this option nor checkpoint config specifies a
    /// format, dense and MoE Qwen default to int8 on Metal with 256-wide
    /// heads, BF16 compute and a 16- or 32-token paged block,
    /// BF16 elsewhere (an f16 checkpoint keeps BF16 K/V). An int8 pool needs
    /// head 128 or 256, a 16- or 32-token block and BF16 compute, else the
    /// load fails.
    #[napi(ts_type = "'int8' | 'bf16' | undefined")]
    pub kv_format: Option<String>,
    /// Int8 activations (`--activations`, Splash's): `'auto'` lets the
    /// paged attention over an int8 pool, on Apple10 GPUs (M5) and later,
    /// score int8 query codes for every query row at KV position 7,168 or
    /// later, in prefill, verify and decode alike; `'bf16'` keeps every
    /// query bf16. Unset: `'auto'` for a qwen3_5 load with a DFlash2 draft,
    /// `'bf16'` for a qwen3_5 load with none and for qwen3_5_moe.
    /// Both modes read and write one persistent state cache.
    #[napi(ts_type = "'auto' | 'bf16' | undefined")]
    pub activations: Option<String>,
    /// Metal memory budget in bytes (`--max-memory`): it can only lower the
    /// automatic budget the load's memory plan derives from the working set.
    #[napi(ts_type = "number | undefined")]
    pub max_memory_bytes: Option<i64>,
    /// Context token limit (`--max-context`), 1 to 1,010,000: every turn
    /// holds at most this many tokens, and the load fails when its memory
    /// plan holds fewer. Past the native window the target's RoPE takes
    /// YaRN, which is static and changes answers at every length.
    #[napi(ts_type = "number | undefined")]
    pub max_context_tokens: Option<i64>,
    /// Decode time owed per unit of prefill time while other requests
    /// generate (`--decode-share`, Splash's): nonnegative and finite,
    /// default 0.5; 0 alternates one prefill unit with one decode step.
    pub decode_share: Option<f64>,
    /// SSD cache for a DFlash2 load's states (`--max-cache-disk`): `'auto'`
    /// (the default: up to 32 GiB, a quarter of the volume's room), a byte
    /// count, or `'0'` (off).
    pub cache_disk: Option<String>,
    /// The paged KV disk cache switch every family shares (`--no-persist-cache`):
    /// keep the SSD cache across restarts in a directory of the model's own
    /// under `cacheDir`; off, the cache is temporary and goes at close.
    /// Unset ⇒ `MLX_PERSIST_PAGED_CACHE`, else off.
    pub persist_paged_cache: Option<bool>,
    /// The persistent cache's root (`--cache-dir`), default
    /// `~/.cache/mlx-node/prefix-cache`; needs `persistPagedCache`.
    pub cache_dir: Option<String>,
    /// Explicit vision projector GGUF path (`mmproj-*.gguf` or `*.mmproj-*.gguf`)
    /// for a native Qwen3.5 GGUF load. When set, validates and loads this exact
    /// projector instead of auto-discovering siblings in the model directory.
    #[napi(ts_type = "string | undefined")]
    pub mmproj_path: Option<String>,
    /// Skip loading vision weights (both GGUF `mmproj` sibling discovery and
    /// safetensors vision encoder weights), forcing a text-only load.
    /// Rejects a conflicting `mmprojPath` when set to `true`.
    #[napi(ts_type = "boolean | undefined")]
    pub disable_vision: Option<bool>,
}

impl Qwen35LoadOptions {
    /// Whether vision loading is explicitly disabled; rejects conflicting
    /// `disableVision: true` + `mmprojPath`.
    pub(crate) fn vision_disabled(&self, label: &str) -> Result<bool> {
        let disable_vision = self.disable_vision.unwrap_or(false);
        if disable_vision && self.mmproj_path.is_some() {
            return Err(Error::from_reason(format!(
                "{label} load: cannot set both disableVision=true and mmprojPath"
            )));
        }
        Ok(disable_vision)
    }
    /// The SSD tier these options ask for.
    pub(crate) fn disk_tier(&self, label: &str) -> Result<crate::disk_tier::DiskTierOptions> {
        let env = std::env::var(crate::cold_tier::PERSIST_PAGED_CACHE_ENV).ok();
        self.disk_tier_with_env(label, env.as_deref())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn disk_tier_with_env(
        &self,
        label: &str,
        env_value: Option<&str>,
    ) -> Result<crate::disk_tier::DiskTierOptions> {
        self.disk_tier_with_env_inner(label, env_value)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disk_tier_with_env(
        &self,
        label: &str,
        env_value: Option<&str>,
    ) -> Result<crate::disk_tier::DiskTierOptions> {
        self.disk_tier_with_env_inner(label, env_value)
    }

    fn disk_tier_with_env_inner(
        &self,
        label: &str,
        env_value: Option<&str>,
    ) -> Result<crate::disk_tier::DiskTierOptions> {
        crate::disk_tier::DiskTierOptions::from_load(
            self.cache_disk.as_deref(),
            crate::disk_tier::resolve_persist(self.persist_paged_cache, env_value),
            self.cache_dir.clone(),
        )
        .map_err(|message| Error::from_reason(format!("{label} load: {message}")))
    }
}

/// Trained and physically available active-context limits for one loaded
/// Qwen3.5 model. Values are snapshots taken at load: `effective_window`
/// derives from the pool's MAX capacity (grow-on-demand pools are preflighted
/// against the ceiling they grow toward), while `paged_block_capacity` is the
/// physical pool size actually allocated at load and may lag after a grow.
/// `effective_window_tokens` bounds every turn, a DFlash2 one included.
#[napi(object)]
#[derive(Debug, Clone)]
pub struct Qwen3_5ContextLimits {
    pub trained_window_tokens: u32,
    pub effective_window_tokens: u32,
    pub paged_block_capacity: u32,
    pub paged_block_size: u32,
    /// The output budget fills the window: a prompt leaves room for one new
    /// token and the budget is clamped to `window - prompt`.
    pub rest_of_window_output_budget: bool,
    /// An omitted budget on `effective_window_tokens` is the rest of that
    /// window. Set when the plan prices that window: the paged pool.
    pub omitted_budget_is_rest_of_window: bool,
    /// Format of the K/V a turn on `effective_window_tokens` writes.
    #[napi(ts_type = "'int8' | 'bf16'")]
    pub kv_format: String,
    /// Queries of the paged attention over the pool: `'int8'` when rows from
    /// KV position 7,168 on score int8 query codes (the load's activations
    /// `'auto'` over an int8 pool on a GPU that scores int8 queries), else
    /// `'bf16'`.
    #[napi(ts_type = "'int8' | 'bf16'")]
    pub attention_queries: String,
    /// The model's `modelId` in `memoryGovernorStatus().scheduler`; unset
    /// when the load registered no pool with the memory governor.
    pub governor_model_id: Option<f64>,
}

impl Qwen3_5ContextLimits {
    /// `memory_window` is whether the plan sizes the effective window;
    /// `kv_format` the effective lane's.
    pub(crate) fn from_parts(
        value: (u32, u32, u32, u32),
        memory_window: bool,
        kv_format: crate::transformer::KvFormat,
        int8_queries: bool,
    ) -> Self {
        Self {
            trained_window_tokens: value.0,
            effective_window_tokens: value.1,
            paged_block_capacity: value.2,
            paged_block_size: value.3,
            rest_of_window_output_budget: true,
            omitted_budget_is_rest_of_window: memory_window,
            kv_format: kv_format.as_str().to_string(),
            attention_queries: if int8_queries { "int8" } else { "bf16" }.to_string(),
            governor_model_id: None,
        }
    }
}

// Shared chat types live in the model-neutral engine module; import them for
// internal use (no re-export — consumers import from `crate::engine::types`).
use crate::engine::types::{ChatConfig, ChatStreamChunk, ChatStreamHandle};

/// Qwen3.5 Model -- hybrid linear/full attention with optional MoE.
///
/// All inference and training state lives on a dedicated OS thread. NAPI methods
/// dispatch commands via channels and await responses. Training commands are
/// routed through `TrainingDispatch` to the model thread.
#[napi]
pub struct Qwen3_5Model {
    /// Dedicated model thread for inference and training.
    pub(crate) thread: crate::model_thread::ModelThread<Qwen35Cmd>,
    /// What the load's warm-up did; `None` for a load with no paged pool.
    pub(crate) warmup: Option<crate::engine::warmup::WarmupReport>,
    /// Cloned from inner for pure-getter NAPI methods (no command dispatch needed).
    pub(crate) config: Qwen3_5Config,
    /// Snapshot of `Qwen35Inner::paged_adapter.is_some()` captured at
    /// construction time. Qwen3.5 checkpoints default the adapter ON; an
    /// explicit false or a structurally unsupported sym8 checkpoint keeps the
    /// flat path. Dense image turns only run on the paged-vision core. Surfaced
    /// through the `hasBlockPagedCache()` NAPI method.
    pub(crate) paged_active: bool,
    /// The decode lanes the load's memory plan granted.
    pub(crate) scheduled_lanes: u32,
    /// Snapshot of `Qwen35Inner::has_speculative_weights()` captured
    /// at construction time, mirroring `paged_active`. Surfaced through
    /// the `hasMtpWeights()` NAPI method so the TS ChatSession can
    /// auto-default `enableMtp = true` for inline MTP or an attached DFlash2
    /// companion without round-tripping through the model thread.
    pub(crate) mtp_active: bool,
    /// Snapshot of the fully loaded image execution stack. `true` only when
    /// the vision encoder and image processor were both installed and the
    /// block-paged adapter required by the Qwen3.5 vision core is active.
    /// Config metadata alone is insufficient: sym8 checkpoints can retain a
    /// `vision_config` while deliberately dropping the incompatible vision
    /// weights at load time.
    pub(crate) vision_active: bool,
    /// Loaded image processor retained by the public wrapper for CPU-only
    /// expanded-token planning before a streaming response commits headers.
    /// This is the same `Arc` used by the model thread's real vision prefill.
    pub(crate) image_processor: Option<Arc<QwenImageProcessor>>,
    /// Actual merge size installed on the loaded inner model, paired with
    /// `image_processor` for exact preflight geometry.
    pub(crate) spatial_merge_size: i32,
    pub(crate) clairic_profile: Option<mlx_clairic::profile::ClairicProfile>,
    pub(crate) context_limits: Qwen3_5ContextLimits,
    /// Directory containing tokenizer/config assets for this loaded model.
    /// For direct GGUF loads this is the lossless native-packed cache rather
    /// than the source file path.
    pub(crate) model_assets_path: String,
    /// The model thread's state tier, never held open from here.
    pub(crate) state_tier: crate::disk_tier::TierHandle,
    /// RAII: this model's baseline and its paged pool's debit with the
    /// cache-limit coordinator, released by `dispose` or on drop. The pool's
    /// entry must outlive every grow the adapter makes.
    pub(crate) cache_limit_guards: std::sync::Mutex<
        Option<(
            crate::cache_limit::CacheLimitGuard,
            Option<crate::cache_limit::PoolCacheLimitGuard>,
        )>,
    >,
}

#[napi]
impl Qwen3_5Model {
    /// Resolved directory containing this model's tokenizer/config assets.
    /// Streaming wrappers use it after a direct GGUF load so chat templating
    /// reads the reconstructed sidecars from the native-packed cache.
    #[napi]
    pub fn model_assets_path(&self) -> String {
        self.model_assets_path.clone()
    }
    /// The directory name of the model's open persistent SSD cache under
    /// its cache root, read from the cache itself; null without one, for a
    /// temporary cache, and after `closeCache` or `dispose`.
    #[napi]
    pub fn state_tier_namespace(&self) -> Option<String> {
        self.state_tier.namespace()
    }

    /// What the load's warm-up did; `null` for a load with no paged pool,
    /// which runs none.
    #[napi(getter)]
    pub fn warmup(&self) -> Option<crate::engine::warmup::WarmupReport> {
        self.warmup.clone()
    }

    /// Whether the block-paged KV cache adapter is active on this model
    /// instance.
    ///
    /// `true` iff `Qwen35Inner::paged_adapter` was successfully
    /// constructed at load time (every load on Metal). On
    /// VLM checkpoints dense image turns ONLY run on the paged-vision core; a
    /// load with no adapter admits no image turn. Surfaced through this NAPI
    /// method so server endpoints can branch on it without round-tripping
    /// through the model thread.
    #[napi]
    pub fn has_block_paged_cache(&self) -> bool {
        self.paged_active
    }

    /// Native admission width for text turns. Installed vision, MTP and
    /// DFlash2 modules do not disable text batching: requests that carry
    /// media, or set `enable_mtp=true` where the scheduler cannot draft, are
    /// routed through the ordered exclusive lane by the scheduler.
    #[napi]
    pub fn max_concurrent_sequences(&self) -> u32 {
        qwen35_max_concurrent_sequences(self.paged_active, self.scheduled_lanes)
    }

    /// Whether this instance has an inline MTP head or external DFlash2
    /// companion. Snapshotted at load time so `ChatSession` can auto-default
    /// `enableMtp = true` without dispatching into the model thread.
    ///
    /// Note: this only reports weight availability. Whether the
    /// speculative-decode path actually runs on a given call also requires the
    /// per-request `enableMtp` flag.
    #[napi]
    pub fn has_mtp_weights(&self) -> bool {
        self.mtp_active
    }

    /// Whether this loaded model instance can execute image-bearing turns.
    ///
    /// This is an authoritative load-time snapshot, not a `config.json`
    /// family guess: it requires a loaded vision encoder, image processor,
    /// and the block-paged KV adapter used by the dense vision path.
    #[napi]
    pub fn supports_images(&self) -> bool {
        self.vision_active
    }

    /// Synchronous snapshot used by higher layers to preflight rendered
    /// prompts and clamp output before native cache allocation.
    #[napi]
    pub fn context_limits(&self) -> Qwen3_5ContextLimits {
        self.context_limits.clone()
    }

    /// Compute the exact prompt length after Qwen image-placeholder expansion
    /// without running the vision encoder or touching inference caches.
    ///
    /// `prompt_tokens` is the already-rendered chat-template output. `messages`
    /// supplies the complete image history so both fresh and leased-session
    /// preflights account for every image in template order.
    #[napi]
    pub async fn expanded_prompt_token_count(
        &self,
        prompt_tokens: Uint32Array,
        messages: Vec<ChatMessage>,
        image_max_pixels: Option<u32>,
    ) -> Result<u32> {
        let image_processor = match (self.image_processor.as_ref(), image_max_pixels) {
            (Some(proc), Some(cap)) if cap > 0 => Some(Arc::new(proc.with_max_pixels(Some(cap)))),
            (proc, _) => proc.cloned(),
        };
        expanded_prompt_token_count(
            image_processor,
            self.spatial_merge_size,
            prompt_tokens,
            messages,
            None,
        )
        .await
    }

    /// Load a pretrained model from a directory.
    ///
    /// Expects the directory to contain:
    /// - config.json
    /// - model.safetensors (or model-*.safetensors)
    /// - tokenizer.json + tokenizer_config.json
    #[napi]
    pub async fn load(path: String, options: Option<Qwen35LoadOptions>) -> Result<Qwen3_5Model> {
        let progress = crate::engine::load_progress::begin(&path);
        let options = options.unwrap_or_default();
        let disk = options.disk_tier("Qwen3.5")?;
        let disable_vision = options.vision_disabled("Qwen3.5")?;
        let draft_model_path = options.draft_model_path;
        // Rejected here, before any weight is touched.
        let kv_format = options
            .kv_format
            .as_deref()
            .map(|value| crate::transformer::KvFormat::parse(Some(value)))
            .transpose()
            .map_err(|message| Error::from_reason(format!("Qwen3.5 load: {message}")))?;
        let activations = crate::transformer::Activations::parse(
            options.activations.as_deref(),
            crate::models::qwen3_5::load_plan::default_activations(
                false,
                draft_model_path.is_some(),
            ),
        )
        .map_err(|message| Error::from_reason(format!("Qwen3.5 load: {message}")))?;
        let max_memory_bytes = crate::models::qwen3_5::load_plan::max_memory_option(
            "Qwen3.5",
            options.max_memory_bytes,
        )?;
        let max_context =
            crate::nn::rope_scaling::max_context_option("Qwen3.5", options.max_context_tokens)?;
        let decode_share = crate::models::qwen3_5::load_plan::decode_share_option(
            "Qwen3.5",
            options.decode_share,
        )?;
        let source =
            crate::engine::checkpoint_source::CheckpointSource::resolve_with_vision_options(
                std::path::Path::new(&path),
                crate::utils::gguf::NativeGgufFamily::Qwen35,
                options.mmproj_path.as_deref().map(std::path::Path::new),
                disable_vision,
            )
            .await?;
        let loaded = persistence::load_with_source_options(
            &source,
            draft_model_path,
            kv_format,
            activations,
            max_memory_bytes,
            max_context,
            decode_share,
            disk,
            progress.cell(),
            disable_vision,
        )
        .await;
        if loaded.is_err() {
            source.release_lease();
        }
        loaded
    }

    // Test-only streaming entry points that bypass ThreadsafeFunction and hand
    // back the mpsc receiver, for `crates/mlx-core/tests/qwen3_5_delta_chat.rs`.

    /// Test-only entry point that dispatches `ChatStreamSessionStart`
    /// and returns the raw mpsc receiver the model thread writes into.
    /// Callers can iterate the receiver directly rather than going
    /// through a NAPI callback.
    #[doc(hidden)]
    pub fn chat_stream_session_start_for_test(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<ChatConfig>,
    ) -> Result<(
        ChatStreamHandle,
        crate::model_thread::StreamRx<ChatStreamChunk>,
    )> {
        let config = config.unwrap_or_default();
        let (plumbing, stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let crate::engine::napi_glue::ChatStreamPlumbing {
            cancelled: cancelled_inner,
            stream_tx,
            handle,
        } = plumbing;
        self.thread
            .send(Qwen35Cmd::from_chat(ChatCmd::StreamSessionStart {
                messages,
                config,
                stream_tx,
                cancelled: cancelled_inner,
            }))?;
        Ok((handle, stream_rx))
    }

    /// Test-only entry point that dispatches `ChatStreamSessionContinue`
    /// and returns the raw mpsc receiver the model thread writes into.
    #[doc(hidden)]
    pub fn chat_stream_session_continue_for_test(
        &self,
        messages: Vec<ChatMessage>,
        config: Option<ChatConfig>,
    ) -> Result<(
        ChatStreamHandle,
        crate::model_thread::StreamRx<ChatStreamChunk>,
    )> {
        let config = config.unwrap_or_default();
        let (plumbing, stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        let crate::engine::napi_glue::ChatStreamPlumbing {
            cancelled: cancelled_inner,
            stream_tx,
            handle,
        } = plumbing;
        self.thread
            .send(Qwen35Cmd::from_chat(ChatCmd::StreamSessionContinue {
                messages,
                config,
                stream_tx,
                cancelled: cancelled_inner,
            }))?;
        Ok((handle, stream_rx))
    }

    /// Test-only between-turn snapshot of the paged-MTP GDN bookkeeping. See
    /// [`MtpPagedGdnStateForTest`].
    #[doc(hidden)]
    pub async fn mtp_paged_gdn_state_for_test(&self) -> Result<MtpPagedGdnStateForTest> {
        crate::model_thread::send_and_await(&self.thread, |reply| {
            Qwen35FamilyCommand::MtpPagedGdnStateForTest { reply }
        })
        .await
    }

    /// Test-only: force the NEXT paged epilogue's frontier check to report a
    /// mismatch, arming the GDN refuse-to-persist latch deterministically.
    #[doc(hidden)]
    pub async fn force_paged_gdn_mismatch_for_test(&self) -> Result<()> {
        crate::model_thread::send_and_await(&self.thread, |reply| {
            Qwen35FamilyCommand::ForcePagedGdnMismatchForTest { reply }
        })
        .await
    }

    /// Test-only state oracle: recompute GDN over the persisted history
    /// checkpoint's own token key from fresh caches and bit-compare against
    /// the checkpoint arrays. `Ok(true)` iff every linear layer matches.
    #[doc(hidden)]
    pub async fn gdn_history_checkpoint_oracle_for_test(&self) -> Result<bool> {
        crate::model_thread::send_and_await(&self.thread, |reply| {
            Qwen35FamilyCommand::GdnHistoryCheckpointOracleForTest { reply }
        })
        .await
    }

    /// Get the number of parameters in the model.
    ///
    /// Pure config computation — no model-thread dispatch needed.
    #[napi]
    pub fn num_parameters(&self) -> i64 {
        let h = self.config.hidden_size as i64;
        let v = self.config.vocab_size as i64;
        let n = self.config.num_layers as usize;
        let dense_i = self.config.intermediate_size as i64;

        let mut total = v * h;
        if !self.config.tie_word_embeddings {
            total += v * h;
        }

        let kd = self.config.linear_key_dim() as i64;
        let vd = self.config.linear_value_dim() as i64;

        for layer_idx in 0..n {
            let is_linear = self.config.is_linear_layer(layer_idx);
            if is_linear {
                let num_vh = self.config.linear_num_value_heads as i64;
                let vhd = self.config.linear_value_head_dim as i64;
                total += h * (kd * 2 + vd * 2)
                    + h * (num_vh * 2)
                    + (kd * 2 + vd) * self.config.linear_conv_kernel_dim as i64
                    + vd * h
                    + num_vh
                    + num_vh
                    + vhd;
            } else {
                let d = self.config.head_dim as i64;
                total += h * h * 2 + h * (self.config.num_kv_heads as i64 * d) * 2 + h * h + d * 2;
            }
            total += 3 * h * dense_i;
            total += h * 2;
        }
        total += h;
        total
    }

    /// Save the model weights and configuration to a directory.
    ///
    /// Dispatches to model thread.
    #[napi]
    pub fn save_model<'env>(
        &self,
        env: &'env Env,
        save_path: String,
    ) -> Result<PromiseRaw<'env, ()>> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.thread.send(Qwen35FamilyCommand::SaveModel {
            save_path,
            reply: tx,
        })?;
        let promise = env.spawn_future(async move {
            rx.await
                .map_err(|_| napi::Error::from_reason("Model thread exited unexpectedly"))?
        })?;
        Ok(promise)
    }

    /// Closes the model's SSD cache at a clean stop (Splash
    /// `closePersistentCache`): a persistent cache first writes every
    /// restore point still waiting, newest first, until `deadlineMs`
    /// (milliseconds on `Date.now()`'s clock, so models closed in turn
    /// share one deadline); a temporary cache is removed. The cache takes no
    /// write afterwards. Resolves false when something missed the deadline.
    ///
    /// Dispatches to model thread.
    #[napi]
    pub async fn close_cache(&self, deadline_ms: f64) -> Result<bool> {
        crate::model_thread::send_and_await(&self.thread, |reply| Qwen35FamilyCommand::CloseCache {
            deadline_ms,
            reply,
        })
        .await
    }
}

impl Qwen3_5Model {
    /// Cached Clairic profile selected from `clair_head_config.json` at load time.
    /// Returns `None` for standard chat and CLEF loads.
    pub(crate) fn clairic_profile(&self) -> Option<mlx_clairic::profile::ClairicProfile> {
        self.clairic_profile
    }

    /// Execute a Clairic task directly on `&mut Qwen35Inner` inside the dedicated
    /// model thread and await its serialized result.
    pub(crate) async fn run_clairic<F>(&self, task: F) -> Result<String>
    where
        F: FnOnce(&mut Qwen35Inner) -> Result<String> + Send + 'static,
    {
        crate::model_thread::send_and_await(&self.thread, move |reply| {
            Qwen35FamilyCommand::RunClairic {
                task: Box::new(task),
                reply,
            }
        })
        .await
    }

    /// Joins the model thread once it has dropped the model's state, then
    /// releases the cache-limit debits. Requires exclusive command-sender
    /// ownership.
    pub fn shutdown(&self) -> std::result::Result<(), String> {
        self.thread.shutdown_and_join()?;
        self.cache_limit_guards
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        Ok(())
    }
}

#[napi]
impl Qwen3_5Model {
    /// Frees the weights, caches and state now: the model thread drops them
    /// and exits; every later call fails.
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
    class: Qwen3_5Model,
    thread_cmd: Qwen35Cmd,
    thread: direct,
    image_guard: none,
    ts_stream_start: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue_tool: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
}

/// Non-test helpers retained for remaining in-crate `engine/` tests and shared
/// with `mlx-core-tests` under `test-hooks`.
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(not(test), allow(dead_code, clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod dflash2_park_tests {
    use super::*;

    pub type Probe = Arc<dyn Fn(u32) -> std::result::Result<u32, String> + Send + Sync>;

    /// Swaps the model's pool for one of `initial` blocks that grows to `max`,
    /// its allocator on the model's clock, with `probe` as the grow probe.
    pub fn install_pool(
        inner: &mut Qwen35Inner,
        initial: u32,
        max: u32,
        probe: Probe,
    ) -> Result<()> {
        inner.paged_adapter = None;
        inner.initialize_paged_adapter()?;
        let adapter = inner.paged_adapter.take().expect("paged adapter");
        let block_size = adapter.block_size();
        let pool = adapter.layer_kv_pool();
        let (config, dtype) = (pool.config().clone(), pool.cache_dtype());
        drop(adapter);
        let pool = mlx_paged_attn::LayerKVPool::new(config, initial, max, dtype)
            .map_err(Error::from_reason)?;
        let allocator = Arc::new(std::sync::Mutex::new(
            mlx_paged_attn::BlockAllocator::with_recency(
                initial,
                max,
                block_size,
                Arc::clone(&inner.cache_recency),
            ),
        ));
        let mut adapter = PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size)
            .map_err(Error::from_reason)?;
        adapter.set_grow_headroom_probe_override(Some(probe));
        inner.paged_adapter = Some(adapter);
        inner.sync_gdn_state_marks();
        Ok(())
    }

    pub fn passing_probe() -> Probe {
        Arc::new(Ok)
    }
}
