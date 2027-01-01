//! Model-neutral step scheduler for continuous batching.
//!
//! The scheduler owns request progress and ordering only. Model execution is
//! behind [`StepExecutor`], so scheduling tests do not load MLX or a model.
//! Prefill versus decode is derived on every plan from token progress; there
//! is deliberately no phase queue.
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use crate::engine::governor::allocate::Denial;
use crate::engine::governor::ledger::ClaimRank;
use crate::engine::governor::wait::{ResourceWait, retry_ready};
use crate::engine::latency::{FineLatencyHistogram, LatencyStats};
use crate::transformer::paged_kv_cache_adapter::{BlockRefusal, SeqId};
use napi_derive::napi;

/// Largest output budget a `prompt_tokens` prompt leaves in a `capacity`
/// window, or the `context_length_exceeded` rejection when it leaves none.
/// Splash's budget (frontend.py:1212-1222): a prompt must leave room for one
/// new token, and `prompt + max_new` never passes the window.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn context_output_budget(prompt_tokens: usize, capacity: u32) -> napi::Result<u32> {
    context_output_budget_inner(prompt_tokens, capacity)
}

/// Largest output budget a `prompt_tokens` prompt leaves in a `capacity`
/// window, or the `context_length_exceeded` rejection when it leaves none.
/// Splash's budget (frontend.py:1212-1222): a prompt must leave room for one
/// new token, and `prompt + max_new` never passes the window.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn context_output_budget(prompt_tokens: usize, capacity: u32) -> napi::Result<u32> {
    context_output_budget_inner(prompt_tokens, capacity)
}

fn context_output_budget_inner(prompt_tokens: usize, capacity: u32) -> napi::Result<u32> {
    let prompt = u32::try_from(prompt_tokens).unwrap_or(u32::MAX);
    if prompt >= capacity {
        return Err(napi::Error::from_reason(format!(
            "context_length_exceeded: rendered prompt has {prompt} tokens, effective active \
             context is {capacity} tokens (at most {} prompt tokens)",
            capacity.saturating_sub(1)
        )));
    }
    Ok(capacity - prompt)
}

/// Clamp a scheduled turn's requested output to the fixed per-sequence
/// context window. With `rest_of_window` the budget is
/// [`context_output_budget`]. Otherwise the final sampled token is returned
/// without another model forward, so `N` outputs consume only `N - 1`
/// additional cache positions and the budget is `window - prompt + 1`.
pub fn clamp_scheduled_output_tokens(
    prompt_tokens: u32,
    requested_max_new_tokens: u32,
    per_seq_context: u32,
    rest_of_window: bool,
) -> Result<u32, String> {
    if rest_of_window {
        return context_output_budget(prompt_tokens as usize, per_seq_context)
            .map(|max_output| requested_max_new_tokens.min(max_output))
            .map_err(|error| error.reason);
    }
    if prompt_tokens > per_seq_context {
        return Err(format!(
            "context_length_exceeded: prompt ({prompt_tokens}) exceeds scheduler per-sequence context {per_seq_context}"
        ));
    }
    let max_output = per_seq_context
        .saturating_sub(prompt_tokens)
        .saturating_add(1);
    Ok(requested_max_new_tokens.min(max_output))
}

/// Physical cache positions consumed by a scheduled turn at its output cap.
pub fn scheduled_materialized_tokens(prompt_tokens: u32, max_new_tokens: u32) -> u32 {
    prompt_tokens.saturating_add(max_new_tokens.saturating_sub(1))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TurnStatus {
    Waiting,
    Running,
    Preempted,
    WaitingForSsd,
    Draining,
}

/// Request-owned state that survives across model steps.
pub struct TurnState<P> {
    pub seq_id: SeqId,
    pub num_computed_tokens: u32,
    pub num_tokens: u32,
    pub prompt_tokens: u32,
    /// Original prompt length when the turn was created; never mutated by
    /// preemption replay so post-preemption penalties keep treating earlier
    /// generated tokens as generated rather than prompt tokens.
    pub initial_prompt_tokens: usize,
    /// Maximum additional hypothetical query rows; never part of token_history.
    pub decode_draft_allowance: u32,
    pub pinned_prefill_breaks: Vec<u32>,
    /// The family fixed this turn's prefill slice ends via
    /// `HybridSchedulerBackend::scheduler_prefill_ends`; `build_plan` must
    /// never shave a slice below its next boundary to fit remaining step
    /// budget, and instead defers the row to the next step (or runs the full
    /// slice if no prefill row has been planned in this step yet).
    pub exact_prefill_breaks: bool,
    /// The family prefills this prompt in groups of windows, each pinned
    /// slice one step outside the budget
    /// (`HybridSchedulerBackend::scheduler_whole_prompt_prefill`); re-pinned
    /// with the breaks on every restore and replay, and when another turn is
    /// admitted.
    pub whole_prompt_prefill: bool,
    pub token_history: Vec<u32>,
    pub status: TurnStatus,
    pub cancelled: Option<Arc<AtomicBool>>,
    pub cancel_snapshot: bool,
    /// True while this turn's per-lane streaming mailbox is above its soft
    /// backpressure watermark. The scheduler skips paused lanes so sibling
    /// lanes continue decoding and prefilling at full speed.
    pub stream_paused: bool,
    /// Full-ISL KV reservation for this request. Zero means the model does
    /// not participate in block-watermark admission.
    pub block_reservation_total: u32,
    pub block_materialized_blocks: u32,
    pub block_size: u32,
    /// Whether this row's future-growth reservation is currently charged.
    /// Preemption releases the charge together with the live block table; it
    /// is restored only after the model-specific resume preparation succeeds.
    pub block_reservation_active: bool,
    /// Constant-size recurrent/sliding state charged in the same byte budget
    /// as future paged-block growth. Zero means this row has no hybrid state.
    pub recurrent_state_bytes: u64,
    /// Preemption drops both state charges (`recurrent_state_bytes` and
    /// `scheduled_state_bytes`) until resume preparation succeeds.
    pub recurrent_state_reservation_active: bool,
    /// Off-pool state (recurrent row, draft snapshots and K/V) this turn's
    /// sequence holds once fully materialized. Admission charges the part the
    /// family does not hold yet, so a queued MTP turn keeps its draft
    /// reservation until its owner exists.
    pub scheduled_state_bytes: u64,
    pub preemptions: u32,
    /// Parked for an SSD restore: it holds the restore's blocks and runs once
    /// they land, so it is another lane to a blocked turn. A victim holds none.
    pub ssd_lane: bool,
    /// The KV a yielded lane resumes to at once (Splash
    /// `resumeKvTargetTokens`); 0 when none.
    pub resume_target: u32,
    /// Splash `Request::resourceWait`.
    pub resource_wait: ResourceWait,
    /// The engine's admission count when this turn was admitted (Splash
    /// `Request::admission`).
    pub admission: u64,
    /// Splash `Request::overtaken`: prefill units in a row that served
    /// later arrivals and not it, up to [`MAX_OVERTAKES`].
    pub overtaken: u32,
    /// Cumulative overtakes across chunks of the current prompt prefill, up to
    /// [`MAX_TOTAL_OVERTAKES`]. Unlike `overtaken`, this persists across
    /// intermediate chunks, spends [`OVERDUE_SERVE_CREDIT`] whenever a
    /// lifetime-overdue prompt receives an intermediate chunk (preventing both
    /// `N_chunks * MAX_OVERTAKES` starvation and whole-prompt monopoly), and
    /// resets to 0 once the prompt finishes prefill.
    pub total_overtakes: u32,
    /// Its contended prefill units run in passes of a few layers.
    pub prefill_passes: bool,
    /// The unit a pass started, `(start, rows)`, until its last pass.
    pub prefill_unit: Option<(u32, u32)>,
    /// The submission order a start the scheduler held before admission
    /// keeps (Splash `Request::order`).
    pub submitted_order: Option<u64>,
    /// Whether this running turn may be preempted and replayed from scratch
    /// under memory pressure. Cached-media turns that lack raw image payloads
    /// set this to `false` so victim selection skips them.
    pub preemptible: bool,
    pub payload: P,
    arrival_order: u64,
}

/// Model-owned replay description installed after a victim releases its live
/// cache. Decode preemption rebuilds only the already-computed history and then
/// returns to the pending token; prefill preemption rebuilds the original
/// prompt and still samples its first output token.
pub struct PreemptionReplay {
    pub tokens: Vec<u32>,
    pub cached_prefix: u32,
    pub suppress_sample: bool,
}

/// Rewind scheduler-visible progress after a victim releases its live cache.
/// Once any output token has been generated (`turn.num_tokens > original_prompt.len()`),
/// the final known decode token remains pending in `token_history` and replay
/// always rebuilds `turn.num_tokens - 1` tokens with `suppress_sample = true`
/// (even if the turn is preempted again mid-replay while `num_computed_tokens`
/// is below `original_prompt.len()` or `turn.num_tokens - 1`). Before any token
/// has been sampled, replay rebuilds `original_prompt` and still samples its
/// first output token.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn install_preemption_replay<P>(
    turn: &mut TurnState<P>,
    original_prompt: &[u32],
    long_prefill_tokens: u32,
) -> Result<PreemptionReplay, String> {
    install_preemption_replay_impl(turn, original_prompt, long_prefill_tokens)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn install_preemption_replay<P>(
    turn: &mut TurnState<P>,
    original_prompt: &[u32],
    long_prefill_tokens: u32,
) -> Result<PreemptionReplay, String> {
    install_preemption_replay_impl(turn, original_prompt, long_prefill_tokens)
}

fn install_preemption_replay_impl<P>(
    turn: &mut TurnState<P>,
    original_prompt: &[u32],
    long_prefill_tokens: u32,
) -> Result<PreemptionReplay, String> {
    if long_prefill_tokens == 0 {
        return Err("preemption replay chunk size must be positive".to_string());
    }
    let original_prompt_len = u32::try_from(original_prompt.len())
        .map_err(|_| "preemption prompt length exceeds u32::MAX".to_string())?;
    let (tokens, target, suppress_sample) = if turn.num_tokens <= original_prompt_len {
        (original_prompt.to_vec(), original_prompt_len, false)
    } else {
        let target = turn.num_tokens - 1;
        let target_usize = usize::try_from(target)
            .map_err(|_| "preemption replay target exceeds usize::MAX".to_string())?;
        if target_usize > turn.token_history.len() {
            return Err(format!(
                "request {}: preemption replay target {target} exceeds token history {}",
                turn.seq_id,
                turn.token_history.len()
            ));
        }
        (turn.token_history[..target_usize].to_vec(), target, true)
    };
    if target == 0 {
        return Err(format!(
            "request {}: preemption replay cannot target an empty prefix",
            turn.seq_id
        ));
    }

    turn.num_computed_tokens = 0;
    turn.prefill_unit = None;
    turn.prompt_tokens = target;
    // Replay prefills from scratch: the family's plain slice grid, no
    // cached-prefix start and no extra breaks (those re-pin on restore).
    turn.pinned_prefill_breaks =
        super::hybrid_scheduler::prefill_slice_ends(0, target, long_prefill_tokens, []);
    turn.exact_prefill_breaks = false;
    turn.block_materialized_blocks = 0;
    turn.block_reservation_active = false;
    turn.recurrent_state_reservation_active = false;
    Ok(PreemptionReplay {
        tokens,
        cached_prefix: 0,
        suppress_sample,
    })
}

impl<P> TurnState<P> {
    pub fn try_new_recover_payload(
        seq_id: SeqId,
        token_history: Vec<u32>,
        num_computed_tokens: u32,
        pinned_prefill_breaks: Vec<u32>,
        cancelled: Option<Arc<AtomicBool>>,
        payload: P,
    ) -> Result<Self, (String, P)> {
        let prompt_tokens = match u32::try_from(token_history.len()) {
            Ok(prompt_tokens) => prompt_tokens,
            Err(_) => {
                return Err(("token history length exceeds u32::MAX".to_string(), payload));
            }
        };
        if num_computed_tokens > prompt_tokens {
            return Err((
                format!(
                    "request {seq_id}: computed tokens {num_computed_tokens} exceed prompt tokens {prompt_tokens}"
                ),
                payload,
            ));
        }
        let mut prior = 0;
        for &boundary in &pinned_prefill_breaks {
            if boundary <= prior || boundary > prompt_tokens {
                return Err((
                    format!(
                        "request {seq_id}: invalid pinned prefill boundary {boundary} after {prior} for prompt length {prompt_tokens}"
                    ),
                    payload,
                ));
            }
            prior = boundary;
        }
        Ok(Self {
            seq_id,
            num_computed_tokens,
            num_tokens: prompt_tokens,
            prompt_tokens,
            initial_prompt_tokens: prompt_tokens as usize,
            decode_draft_allowance: 0,
            pinned_prefill_breaks,
            exact_prefill_breaks: false,
            whole_prompt_prefill: false,
            token_history,
            status: TurnStatus::Waiting,
            cancelled,
            cancel_snapshot: false,
            stream_paused: false,
            block_reservation_total: 0,
            block_materialized_blocks: 0,
            block_size: 0,
            block_reservation_active: true,
            recurrent_state_bytes: 0,
            recurrent_state_reservation_active: true,
            scheduled_state_bytes: 0,
            preemptions: 0,
            ssd_lane: false,
            resume_target: 0,
            resource_wait: ResourceWait::default(),
            admission: 0,
            overtaken: 0,
            total_overtakes: 0,
            prefill_passes: false,
            prefill_unit: None,
            submitted_order: None,
            preemptible: true,
            payload,
            arrival_order: 0,
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn new(
        seq_id: SeqId,
        token_history: Vec<u32>,
        num_computed_tokens: u32,
        pinned_prefill_breaks: Vec<u32>,
        cancelled: Option<Arc<AtomicBool>>,
        payload: P,
    ) -> Result<Self, String> {
        Self::try_new_recover_payload(
            seq_id,
            token_history,
            num_computed_tokens,
            pinned_prefill_breaks,
            cancelled,
            payload,
        )
        .map_err(|(error, _)| error)
    }

    /// Splash `Engine::rankOf`: no request priority; a decoding lane
    /// ranks above a prefilling one, then by the tokens it completed, then
    /// by arrival.
    pub fn claim_rank(&self) -> ClaimRank {
        ClaimRank {
            priority: 1,
            decoding: self.num_computed_tokens >= self.prompt_tokens,
            completed_tokens: u64::from(self.num_computed_tokens),
            earliness: u64::MAX - self.arrival_order,
        }
    }

    /// Its submission order (Splash `Engine::submissionOrder`).
    pub fn arrival_order(&self) -> u64 {
        self.arrival_order
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_arrival_order_for_test(&mut self, order: u64) {
        self.arrival_order = order;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn unallocated_reserved_blocks_for_test(&self) -> u32 {
        self.unallocated_reserved_blocks()
    }

    /// Splash `Engine::yieldsBefore`: compared without earliness.
    pub fn yields_before(&self, other: &Self) -> bool {
        let (left, right) = (self.claim_rank(), other.claim_rank());
        (left.priority, left.decoding, left.completed_tokens)
            < (right.priority, right.decoding, right.completed_tokens)
    }

    fn snapshot_cancel(&mut self) {
        self.cancel_snapshot = self
            .cancelled
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed));
    }

    fn next_prefill_boundary(&self) -> u32 {
        self.pinned_prefill_breaks
            .iter()
            .copied()
            .find(|&boundary| boundary > self.num_computed_tokens)
            .unwrap_or(self.prompt_tokens)
    }

    pub fn with_block_reservation(
        mut self,
        total_blocks: u32,
        materialized_blocks: u32,
        block_size: u32,
    ) -> Self {
        self.block_reservation_total = total_blocks;
        self.block_materialized_blocks = materialized_blocks.min(total_blocks);
        self.block_size = block_size;
        self
    }

    pub fn with_recurrent_state_reservation(mut self, bytes: u64) -> Self {
        self.recurrent_state_bytes = bytes;
        self.recurrent_state_reservation_active = true;
        self
    }

    pub fn with_scheduled_state_reservation(mut self, bytes: u64) -> Self {
        self.scheduled_state_bytes = bytes;
        self
    }

    fn unallocated_reserved_blocks(&self) -> u32 {
        if !self.block_reservation_active
            || self.block_reservation_total == 0
            || self.block_size == 0
        {
            return 0;
        }
        self.block_reservation_total
            .saturating_sub(self.block_materialized_blocks)
    }

    fn reserved_recurrent_state_bytes(&self) -> u64 {
        if self.recurrent_state_reservation_active {
            self.recurrent_state_bytes
        } else {
            0
        }
    }

    fn outstanding_scheduled_state_bytes(&self, held: u64) -> u64 {
        if self.recurrent_state_reservation_active {
            self.scheduled_state_bytes.saturating_sub(held)
        } else {
            0
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BlockTelemetry {
    pub total_blocks: u32,
    pub free_blocks: u32,
    /// Cache-only blocks `allocate` may take; marked chains out.
    pub reclaimable_blocks: u32,
    pub allocated_blocks: u32,
}

/// Unified-memory view used by hybrid admission. Paged blocks and recurrent
/// state are deliberately expressed in bytes so one cannot be admitted by a
/// budget that ignores the other.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MemoryTelemetry {
    pub capacity_bytes: u64,
    pub free_bytes: u64,
    pub reclaimable_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryAdmission {
    pub admitted: bool,
    pub watermark_bytes: u64,
    pub reserved_block_bytes: u64,
    pub reserved_state_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn memory_admission_decision(
    telemetry: MemoryTelemetry,
    existing_unallocated_blocks: u32,
    candidate_blocks: u32,
    bytes_per_block: u64,
    existing_state_bytes: u64,
    candidate_state_bytes: u64,
    has_live_rows: bool,
    watermark_fraction: f64,
) -> MemoryAdmission {
    memory_admission_decision_impl(
        telemetry,
        existing_unallocated_blocks,
        candidate_blocks,
        bytes_per_block,
        existing_state_bytes,
        candidate_state_bytes,
        has_live_rows,
        watermark_fraction,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn memory_admission_decision(
    telemetry: MemoryTelemetry,
    existing_unallocated_blocks: u32,
    candidate_blocks: u32,
    bytes_per_block: u64,
    existing_state_bytes: u64,
    candidate_state_bytes: u64,
    has_live_rows: bool,
    watermark_fraction: f64,
) -> MemoryAdmission {
    memory_admission_decision_impl(
        telemetry,
        existing_unallocated_blocks,
        candidate_blocks,
        bytes_per_block,
        existing_state_bytes,
        candidate_state_bytes,
        has_live_rows,
        watermark_fraction,
    )
}

#[allow(clippy::too_many_arguments)]
fn memory_admission_decision_impl(
    telemetry: MemoryTelemetry,
    existing_unallocated_blocks: u32,
    candidate_blocks: u32,
    bytes_per_block: u64,
    existing_state_bytes: u64,
    candidate_state_bytes: u64,
    has_live_rows: bool,
    watermark_fraction: f64,
) -> MemoryAdmission {
    let fraction = if watermark_fraction.is_finite() {
        watermark_fraction.clamp(0.0, 1.0)
    } else {
        0.05
    };
    let watermark_bytes = if has_live_rows {
        ((telemetry.capacity_bytes as f64) * fraction).ceil() as u64
    } else {
        0
    };
    let reserved_block_bytes =
        u64::from(existing_unallocated_blocks.saturating_add(candidate_blocks))
            .saturating_mul(bytes_per_block);
    let reserved_state_bytes = existing_state_bytes.saturating_add(candidate_state_bytes);
    let available = telemetry
        .free_bytes
        .saturating_add(telemetry.reclaimable_bytes);
    MemoryAdmission {
        admitted: reserved_block_bytes
            .saturating_add(reserved_state_bytes)
            .saturating_add(watermark_bytes)
            <= available,
        watermark_bytes,
        reserved_block_bytes,
        reserved_state_bytes,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepKind {
    Prefill,
    Decode,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepRow {
    pub seq_id: SeqId,
    pub kind: StepKind,
    pub token_start: u32,
    pub num_tokens: u32,
    pub cancel_snapshot: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepPlan {
    pub global_step: u64,
    pub rows: Vec<StepRow>,
    /// A lane decodes beside the step's prefill rows, planned or not
    /// (Splash `Scheduler::contended`).
    pub contended: bool,
    /// The leader the measured cut gave fewer rows (Splash
    /// `Planned::boundCuts`).
    pub leader_cut: Option<SeqId>,
    /// The step's prefill row runs one pass of at most this wall (Splash
    /// `PassCommand`), decode rows having run first.
    pub prefill_pass_ms: Option<u32>,
}

/// Splash `ExecutionLimits::prefillTokenBudget`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const PREFILL_CHUNK_ROWS: u32 = 2048;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const PREFILL_CHUNK_ROWS: u32 = 2048;
/// Splash `kFloorRows`: smaller contended cuts lose prefill throughput.
pub(crate) const PREFILL_FLOOR_ROWS: u32 = 512;
/// Splash `kMinimumPrefillRows`: the pair bound halves a leader no lower.
pub(crate) const PREFILL_MIN_ROWS: u32 = 64;
/// Splash `ExecutionLimits::maximumBatchWidth`: lanes in one prefill unit.
pub(crate) const PREFILL_MAX_LANES: usize = 4;
/// Splash `kMaximumOvertakes`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const MAX_OVERTAKES: u32 = PREFILL_MAX_LANES as u32 - 1;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MAX_OVERTAKES: u32 = PREFILL_MAX_LANES as u32 - 1;
/// Lifetime overtake threshold across prefill chunks of a single prompt.
/// Once a multi-chunk prompt reaches this many total overtakes, it becomes
/// overdue for its next chunk and then spends [`OVERDUE_SERVE_CREDIT`] from
/// `total_overtakes` when served an intermediate chunk, guaranteeing steady
/// progress without monopolizing all remaining chunks against fresh short
/// prompts under decode contention.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const MAX_TOTAL_OVERTAKES: u32 = MAX_OVERTAKES + 1;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MAX_TOTAL_OVERTAKES: u32 = MAX_OVERTAKES + 1;
/// Credit subtracted from `total_overtakes` when a lifetime-overdue prompt
/// receives an intermediate prefill chunk, allowing at most this many short
/// newcomers to jump ahead before the long prompt regains overdue priority.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const OVERDUE_SERVE_CREDIT: u32 = 2;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const OVERDUE_SERVE_CREDIT: u32 = 2;
/// Splash `SchedulerConfig::decodeGapMilliseconds` (G); also the decode-gap
/// classifier's threshold (Splash `Engine::decodeGap`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) const DECODE_GAP_MS: f64 = 500.0;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DECODE_GAP_MS: f64 = 500.0;
/// Splash `EngineConfig::decodeShare`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const DEFAULT_DECODE_SHARE: f64 = 0.5;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DEFAULT_DECODE_SHARE: f64 = 0.5;
/// Cap on effective decode share when scaled by active decoding lane count.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const MAX_SCALED_DECODE_SHARE: f64 = 1.25;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MAX_SCALED_DECODE_SHARE: f64 = 1.25;
/// The wall a contended prefill pass aims at: about one decode step, so a
/// stream's gap is at most a decode step and a pass.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const PREFILL_PASS_MS: u32 = 100;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const PREFILL_PASS_MS: u32 = 100;

/// Splash `model::denseAttentionPairs`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn dense_attention_pairs(position: u64, rows: u64) -> u64 {
    rows * position + rows * (rows + 1) / 2
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn dense_attention_pairs(position: u64, rows: u64) -> u64 {
    rows * position + rows * (rows + 1) / 2
}

/// A family whose prefill rows are cut beside a decoding lane.
#[derive(Clone, Copy, Debug)]
pub struct MeasuredConfig {
    /// The native context window the attention-pair bound is sized from
    /// (Splash `commandLimits`).
    pub native_window: u32,
    /// Splash `SchedulerConfig::decodeShare`: the part of a prefill unit's
    /// wall it owes the decoding lanes.
    pub decode_share: f64,
}

/// How a step's prefill rows are sized.
enum PrefillUnit {
    /// One token budget shared by the decode rows, their draft rows and the
    /// prefill rows, each prefill row also ending at its pinned break.
    Fixed { budget: u32 },
    /// Splash `Scheduler::planPrefill`: one unit of up to
    /// [`PREFILL_MAX_LANES`] prefill lanes, cut to the rows the last timed
    /// unit ran in G while a lane decodes (`cutRows`).
    Measured {
        native_window: u32,
        chunk_rows: u32,
        pair_bound: u64,
        measured: Option<MeasuredUnit>,
        decode_share: f64,
        /// Additional decode share accrued per extra active decoding lane
        /// beyond the first (default `0.0`: flat `decode_share`).
        decode_share_per_extra_lane: f64,
        /// Target wall (ms) for each contended prefill pass (`StepPlan::prefill_pass_ms`).
        prefill_pass_ms: u32,
        /// Maximum number of prefill lanes packed into one measured unit
        /// (defaults to [`PREFILL_MAX_LANES`]; set to `1` for serial prefill
        /// executors that run each lane in a separate forward pass).
        max_prefill_lanes: usize,
        /// Splash `decodeDebtMilliseconds_`.
        decode_debt_ms: f64,
        /// The wall of the last step's decode rows.
        last_decode_ms: f64,
    },
}

/// Splash `SchedulerSnapshot`'s counters and `contendedPrefill_`, shared
/// with the status reader and read live.
pub struct SchedulerCounters {
    pub prefill_batches: AtomicU64,
    pub prefill_rows: AtomicU64,
    pub prefill_units: AtomicU64,
    /// Contended prefill passes run (Splash `PassCommand`s).
    pub prefill_passes: AtomicU64,
    pub bound_cuts: AtomicU64,
    pub decode_batches: AtomicU64,
    /// Decode batches of width `index + 1`.
    pub decode_batches_by_width: Box<[AtomicU64]>,
    pub queued: AtomicU64,
    pub waiting_resources: AtomicU64,
    pub waiting_prefix: AtomicU64,
    pub prefilling: AtomicU64,
    pub decoding: AtomicU64,
    /// The walls of the prefill units a lane decoded beside.
    pub contended_prefill: FineLatencyHistogram,
}

mod counter_snapshot_vis {
    use super::*;

    /// A copy of [`SchedulerCounters`].
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct SchedulerCounterSnapshot {
        pub prefill_batches: u64,
        pub prefill_rows: u64,
        pub prefill_units: u64,
        pub prefill_passes: u64,
        pub bound_cuts: u64,
        pub decode_batches: u64,
        pub decode_batches_by_width: Vec<u64>,
        pub queued: u64,
        pub waiting_resources: u64,
        pub waiting_prefix: u64,
        pub prefilling: u64,
        pub decoding: u64,
        pub contended_prefill: LatencyStats,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use counter_snapshot_vis::SchedulerCounterSnapshot;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use counter_snapshot_vis::SchedulerCounterSnapshot;

impl SchedulerCounters {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new(max_num_seqs: usize) -> Self {
        Self::new_inner(max_num_seqs)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(max_num_seqs: usize) -> Self {
        Self::new_inner(max_num_seqs)
    }

    fn new_inner(max_num_seqs: usize) -> Self {
        Self {
            prefill_batches: AtomicU64::new(0),
            prefill_rows: AtomicU64::new(0),
            prefill_units: AtomicU64::new(0),
            prefill_passes: AtomicU64::new(0),
            bound_cuts: AtomicU64::new(0),
            decode_batches: AtomicU64::new(0),
            decode_batches_by_width: (0..max_num_seqs.max(1))
                .map(|_| AtomicU64::new(0))
                .collect(),
            queued: AtomicU64::new(0),
            waiting_resources: AtomicU64::new(0),
            waiting_prefix: AtomicU64::new(0),
            prefilling: AtomicU64::new(0),
            decoding: AtomicU64::new(0),
            contended_prefill: FineLatencyHistogram::new(),
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn snapshot(&self) -> SchedulerCounterSnapshot {
        self.snapshot_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn snapshot(&self) -> SchedulerCounterSnapshot {
        self.snapshot_inner()
    }

    fn snapshot_inner(&self) -> SchedulerCounterSnapshot {
        let load = |value: &AtomicU64| value.load(Ordering::Relaxed);
        SchedulerCounterSnapshot {
            prefill_batches: load(&self.prefill_batches),
            prefill_rows: load(&self.prefill_rows),
            prefill_units: load(&self.prefill_units),
            prefill_passes: load(&self.prefill_passes),
            bound_cuts: load(&self.bound_cuts),
            decode_batches: load(&self.decode_batches),
            decode_batches_by_width: self.decode_batches_by_width.iter().map(load).collect(),
            queued: load(&self.queued),
            waiting_resources: load(&self.waiting_resources),
            waiting_prefix: load(&self.waiting_prefix),
            prefilling: load(&self.prefilling),
            decoding: load(&self.decoding),
            contended_prefill: self.contended_prefill.snapshot(),
        }
    }
}

mod measured_unit_vis {
    /// Splash `Scheduler::Measured`: the last timed unit.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct MeasuredUnit {
        pub rows: u32,
        pub pairs: u64,
        pub millis: f64,
    }
}

#[cfg(not(feature = "test-hooks"))]
use measured_unit_vis::MeasuredUnit;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use measured_unit_vis::MeasuredUnit;

/// A prefill lane as planning weighs it (Splash `Scheduler::Lane`).
#[derive(Clone, Copy, Debug)]
struct PrefillLane {
    seq_id: SeqId,
    arrival_order: u64,
    processed: u32,
    remaining: u32,
    overdue: bool,
    passes: bool,
    /// The rows of the unit a pass started here.
    started_rows: Option<u32>,
    /// Canonical slice width pinned by `TurnState::exact_prefill_breaks` or
    /// `TurnState::whole_prompt_prefill`: `plan_unit` must keep this exact
    /// width rather than shaving off-grid under `pair_bound` or `cut_rows`.
    exact_slice_rows: Option<u32>,
    /// Whole-prompt/group prefill (`TurnState::whole_prompt_prefill`): runs
    /// its slice alone as the step's only prefill row, without joiners or
    /// pass-budget slicing.
    whole: bool,
}

#[inline]
fn total_overtakes_after_serve(total_overtakes: u32, overtaken: u32) -> u32 {
    let prior = total_overtakes.max(overtaken).min(MAX_TOTAL_OVERTAKES);
    if prior >= MAX_TOTAL_OVERTAKES {
        prior.saturating_sub(OVERDUE_SERVE_CREDIT)
    } else {
        prior
    }
}

fn prefill_lane<P>(turn: &TurnState<P>) -> PrefillLane {
    let exact_slice_rows = (turn.exact_prefill_breaks || turn.whole_prompt_prefill).then(|| {
        turn.next_prefill_boundary()
            .saturating_sub(turn.num_computed_tokens)
            .max(1)
    });
    PrefillLane {
        seq_id: turn.seq_id,
        arrival_order: turn.arrival_order,
        processed: turn.num_computed_tokens,
        remaining: turn.prompt_tokens - turn.num_computed_tokens,
        overdue: turn.overtaken >= MAX_OVERTAKES || turn.total_overtakes >= MAX_TOTAL_OVERTAKES,
        passes: turn.prefill_passes,
        started_rows: turn
            .prefill_unit
            .filter(|&(start, _)| start == turn.num_computed_tokens)
            .map(|(_, rows)| rows),
        exact_slice_rows,
        whole: turn.whole_prompt_prefill,
    }
}

/// Splash `Scheduler::leadsBefore` without priority: overdue lanes first,
/// oldest first; then an already-started pass unit (`started_rows.is_some()`),
/// so a paused `ResumablePrefill` holding GPU tensors finishes its unit before
/// unstarted newcomers can overtake it; then the fewest remaining rows, then
/// submission order.
fn leads_before(a: &PrefillLane, b: &PrefillLane) -> bool {
    if a.overdue != b.overdue {
        return a.overdue;
    }
    if a.started_rows.is_some() != b.started_rows.is_some() {
        return a.started_rows.is_some();
    }
    if !a.overdue && a.remaining != b.remaining {
        return a.remaining < b.remaining;
    }
    a.arrival_order < b.arrival_order
}

/// Splash `Scheduler::cutRows`: the rows the last timed unit ran in G at
/// its time a row, fewer where this lane reaches more pairs; a rest below
/// the floor runs with the unit, up to a chunk.
fn cut_rows(leader: &PrefillLane, measured: Option<MeasuredUnit>) -> u32 {
    let floor = PREFILL_FLOOR_ROWS;
    let mut rows = floor;
    if let Some(m) = measured {
        let pairs = dense_attention_pairs(u64::from(leader.processed), u64::from(m.rows)) as f64;
        let deeper = if m.pairs != 0 && pairs > m.pairs as f64 {
            m.pairs as f64 / pairs
        } else {
            1.0
        };
        rows = (f64::from(m.rows) * DECODE_GAP_MS / m.millis * deeper)
            .clamp(f64::from(floor), f64::from(floor.max(PREFILL_CHUNK_ROWS)))
            as u32;
    }
    let remaining = leader.remaining;
    if remaining > rows && remaining - rows < floor {
        rows.max(remaining.min(PREFILL_CHUNK_ROWS))
    } else {
        rows
    }
}

/// The prefill unit of a step: each lane's start and rows, the leader
/// first.
struct PlannedUnit {
    lanes: Vec<(PrefillLane, u32)>,
    leader_cut: bool,
    /// The leader runs in passes beside a decoding lane.
    passes: bool,
}

/// The clock a waiter's retry is judged by (Splash
/// `Engine::resourceRetryReady`): a lane whose retry is not due is planned
/// without (`PlanInputs::excluded`).
#[derive(Clone, Copy, Debug)]
pub struct RetryClock {
    pub now: f64,
    pub epoch: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpeculativeRowResult {
    pub verified_tokens: u32,
    pub generated_tokens: Vec<u32>,
    /// True when this decode step ran a single-row verify tree (up to
    /// `MAX_TREE_NODES = 16` nodes) or solo Chain-32 verify (up to `32` rows)
    /// rather than the planned 1D chain.
    pub tree_verified: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowStepResult {
    pub seq_id: SeqId,
    pub num_computed_tokens: u32,
    pub generated_token: Option<u32>,
    pub speculative: Option<SpeculativeRowResult>,
    pub finished: bool,
    /// The row made no progress because its lazy block growth could not be
    /// satisfied. This is scheduler policy, not a terminal model error.
    pub allocation_blocked: bool,
    /// Wall time attributable to a successful prefill/recompute slice.
    pub prefill_micros: u64,
    /// A pass of the row's unit ran and the unit goes on in a later step:
    /// no token of it is computed yet.
    pub prefill_in_flight: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StepResult {
    pub rows: Vec<RowStepResult>,
    /// Largest decode forward the executor actually fused in this step.
    /// This is executor-reported rather than inferred from the plan so a
    /// silent N-times-scalar fallback cannot fake occupancy telemetry.
    pub executed_decode_batch: usize,
    /// Rows whose next tokens were selected by one successful batched greedy
    /// argmax. Zero means the executor used scalar sampling or the optional
    /// epilogue fell back.
    pub executed_greedy_epilogue_batch: usize,
    pub rows_alloc_evicted: u32,
    /// Wall of the step's prefill rows, from before the first to after the
    /// last; 0 without one.
    pub prefill_wall_micros: u64,
    /// Host I/O wait inside the step's prefill phase (e.g. offloaded PLE
    /// `pread`/decode, in µs), excluded from `decode_debt_ms` while keeping
    /// `prefill_wall_micros` as true wall time for histograms/metrics.
    pub prefill_io_wait_micros: u64,
    /// Wall of the step's decode rows; 0 without one.
    pub decode_wall_micros: u64,
}

pub trait StepExecutor<P> {
    type Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<P>],
    ) -> Result<StepResult, Self::Error>;
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SchedulerStats {
    pub global_steps: u64,
    pub max_batch_occupancy: usize,
    pub decode_batch_occupancy_hist: BTreeMap<usize, u64>,
    pub fused_greedy_epilogue_steps: u64,
    pub admitted: u64,
    pub completed: u64,
    pub admission_deferred_blocks: u64,
    pub rows_alloc_evicted: u64,
    pub block_capacity: u32,
    pub free_blocks: u32,
    pub reclaimable_blocks: u32,
    pub allocated_blocks: u32,
    pub watermark_blocks: u32,
    pub reserved_blocks: u32,
    pub memory_capacity_bytes: u64,
    pub memory_watermark_bytes: u64,
    pub reserved_block_bytes: u64,
    pub reserved_state_bytes: u64,
    pub admission_deferred_state: u64,
    pub ssd_restore_waiting: u32,
    pub ssd_restore_bytes: u64,
    pub ssd_restore_wait_micros: u64,
    pub preemptions: u64,
    pub preemptions_recompute: u64,
    pub preemptions_ssd: u64,
    pub prefill_tokens: u64,
    pub prefill_micros: u64,
    /// Splash `replans`: steps that ran some rows and refused others.
    pub replans: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreemptionMode {
    Recompute,
    Ssd,
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn is_paged_allocation_blocked(reason: &str) -> bool {
    is_paged_allocation_blocked_impl(reason)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn is_paged_allocation_blocked(reason: &str) -> bool {
    is_paged_allocation_blocked_impl(reason)
}

fn is_paged_allocation_blocked_impl(reason: &str) -> bool {
    reason.contains("paged decode could not reserve")
        || reason.contains("paged cache could not reserve")
        || reason.contains("could allocate only")
        || reason.contains("are free or reclaimable")
        || reason.contains("virtual slab pool exhausted")
        || reason.contains("active sequence count reached cap")
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    pub fn is_paged_allocation_blocked(reason: &str) -> bool {
        super::is_paged_allocation_blocked(reason)
    }
}

const SSD_PREEMPT_MIN_BLOCKS: u64 = 64;
const SSD_PREEMPT_FIXED_MICROS: u128 = 2_000;
const SSD_PREEMPT_MARGIN_NUMERATOR: u128 = 5;
const SSD_PREEMPT_MARGIN_DENOMINATOR: u128 = 4;

/// Select SSD escalation only for a long prefix and only when live measurements
/// predict a clear win over recomputation. Missing measurements fail closed to
/// vLLM-v1-style recompute preemption.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn select_preemption_mode(
    prefix_tokens: u32,
    block_size: u32,
    bytes_per_block: u64,
    prefill_tokens: u64,
    prefill_micros: u64,
    restore_bytes: u64,
    restore_micros: u64,
) -> PreemptionMode {
    select_preemption_mode_impl(
        prefix_tokens,
        block_size,
        bytes_per_block,
        prefill_tokens,
        prefill_micros,
        restore_bytes,
        restore_micros,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn select_preemption_mode(
    prefix_tokens: u32,
    block_size: u32,
    bytes_per_block: u64,
    prefill_tokens: u64,
    prefill_micros: u64,
    restore_bytes: u64,
    restore_micros: u64,
) -> PreemptionMode {
    select_preemption_mode_impl(
        prefix_tokens,
        block_size,
        bytes_per_block,
        prefill_tokens,
        prefill_micros,
        restore_bytes,
        restore_micros,
    )
}

fn select_preemption_mode_impl(
    prefix_tokens: u32,
    block_size: u32,
    bytes_per_block: u64,
    prefill_tokens: u64,
    prefill_micros: u64,
    restore_bytes: u64,
    restore_micros: u64,
) -> PreemptionMode {
    if block_size == 0
        || bytes_per_block == 0
        || prefill_tokens == 0
        || prefill_micros == 0
        || restore_bytes == 0
        || restore_micros == 0
    {
        return PreemptionMode::Recompute;
    }
    let full_blocks = u64::from(prefix_tokens / block_size);
    if full_blocks < SSD_PREEMPT_MIN_BLOCKS {
        return PreemptionMode::Recompute;
    }
    let restore_payload = u128::from(full_blocks).saturating_mul(u128::from(bytes_per_block));
    let predicted_restore = restore_payload
        .saturating_mul(u128::from(restore_micros))
        .div_ceil(u128::from(restore_bytes))
        .saturating_add(SSD_PREEMPT_FIXED_MICROS);
    let predicted_recompute = u128::from(prefix_tokens)
        .saturating_mul(u128::from(prefill_micros))
        .div_ceil(u128::from(prefill_tokens));
    if predicted_restore.saturating_mul(SSD_PREEMPT_MARGIN_NUMERATOR)
        < predicted_recompute.saturating_mul(SSD_PREEMPT_MARGIN_DENOMINATOR)
    {
        PreemptionMode::Ssd
    } else {
        PreemptionMode::Recompute
    }
}

#[napi(object, js_name = "DecodeBatchOccupancyBucket")]
pub struct DecodeBatchOccupancyBucketJs {
    pub occupancy: u32,
    pub steps: f64,
}

/// Read-only NAPI/dashboard mirror. Counters use `f64`, matching the other
/// native metrics snapshots and avoiding BigInt round-trips in JavaScript.
#[napi(object, js_name = "SchedulerStats")]
pub struct SchedulerStatsJs {
    pub global_steps: f64,
    pub max_batch_occupancy: u32,
    pub decode_batch_occupancy_hist: Vec<DecodeBatchOccupancyBucketJs>,
    pub fused_greedy_epilogue_steps: f64,
    pub admitted: f64,
    pub completed: f64,
    pub admission_deferred_blocks: f64,
    pub rows_alloc_evicted: f64,
    pub block_capacity: u32,
    pub free_blocks: u32,
    pub reclaimable_blocks: u32,
    pub allocated_blocks: u32,
    pub watermark_blocks: u32,
    pub reserved_blocks: u32,
    pub memory_capacity_bytes: f64,
    pub memory_watermark_bytes: f64,
    pub reserved_block_bytes: f64,
    pub reserved_state_bytes: f64,
    pub admission_deferred_state: f64,
    pub ssd_restore_waiting: u32,
    pub ssd_restore_bytes: f64,
    pub ssd_restore_wait_ms: f64,
    pub preemptions: f64,
    pub preemptions_recompute: f64,
    pub preemptions_ssd: f64,
    pub prefill_tokens: f64,
    pub prefill_micros: f64,
    pub replans: f64,
}

impl SchedulerStats {
    pub fn to_js(&self) -> SchedulerStatsJs {
        SchedulerStatsJs {
            global_steps: self.global_steps as f64,
            max_batch_occupancy: self.max_batch_occupancy as u32,
            decode_batch_occupancy_hist: self
                .decode_batch_occupancy_hist
                .iter()
                .map(|(&occupancy, &steps)| DecodeBatchOccupancyBucketJs {
                    occupancy: occupancy as u32,
                    steps: steps as f64,
                })
                .collect(),
            fused_greedy_epilogue_steps: self.fused_greedy_epilogue_steps as f64,
            admitted: self.admitted as f64,
            completed: self.completed as f64,
            admission_deferred_blocks: self.admission_deferred_blocks as f64,
            rows_alloc_evicted: self.rows_alloc_evicted as f64,
            block_capacity: self.block_capacity,
            free_blocks: self.free_blocks,
            reclaimable_blocks: self.reclaimable_blocks,
            allocated_blocks: self.allocated_blocks,
            watermark_blocks: self.watermark_blocks,
            reserved_blocks: self.reserved_blocks,
            memory_capacity_bytes: self.memory_capacity_bytes as f64,
            memory_watermark_bytes: self.memory_watermark_bytes as f64,
            reserved_block_bytes: self.reserved_block_bytes as f64,
            reserved_state_bytes: self.reserved_state_bytes as f64,
            admission_deferred_state: self.admission_deferred_state as f64,
            ssd_restore_waiting: self.ssd_restore_waiting,
            ssd_restore_bytes: self.ssd_restore_bytes as f64,
            ssd_restore_wait_ms: self.ssd_restore_wait_micros as f64 / 1_000.0,
            preemptions: self.preemptions as f64,
            preemptions_recompute: self.preemptions_recompute as f64,
            preemptions_ssd: self.preemptions_ssd as f64,
            prefill_tokens: self.prefill_tokens as f64,
            prefill_micros: self.prefill_micros as f64,
            replans: self.replans as f64,
        }
    }
}

#[derive(Debug)]
pub enum SchedulerError<E> {
    Executor(E),
    InvalidResult(String),
}

/// How a step's blocked rows are settled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JudgePolicy {
    /// The newest running turn is preempted; a lone blocked turn is
    /// reported in `blocked_alone`.
    Legacy,
    /// Rows claimed their memory before the step (Splash
    /// `Engine::prepare`): blocked rows and their denials are reported and
    /// no turn moves; the caller judges them.
    Ledger,
}

/// A step's claims per plan row: `None` granted, else the row's denial.
pub(crate) type RowGrant = Option<Denial>;

/// What [`Scheduler::prepare_step`] found to do.
pub enum Prepared<P, Exclusive, Barrier> {
    Action(SchedulerAction<P, Exclusive, Barrier>),
    Plan(StepPlan),
}

pub enum SchedulerAction<P, Exclusive, Barrier> {
    Idle,
    Exclusive(Exclusive),
    Barrier(Barrier),
    Stepped {
        #[cfg(any(test, feature = "test-hooks"))]
        plan: StepPlan,
        completed: Vec<TurnState<P>>,
        preempted: Option<Box<PreemptedTurn<P>>>,
        /// The step's only turn blocked: no other turn holds memory that
        /// could come back, so it stays running, unpreempted, for the model
        /// to reclaim for or fail (Splash `Engine::judge`).
        blocked_alone: Option<SeqId>,
        /// [`JudgePolicy::Ledger`]: each blocked row and its denial.
        blocked: Vec<(SeqId, Denial)>,
        /// Some row of the step ran.
        progressed: bool,
        planned: Vec<SeqId>,
        /// The step's prefill-phase wall (`StepResult`).
        prefill_wall_micros: u64,
        /// Per-lane prefill durations (`RowStepResult::prefill_micros`) for
        /// non-blocked, non-cancelled prefill rows that ran in this step.
        prefill_lane_micros: Vec<(SeqId, u64)>,
        /// The step's decode-phase wall (`StepResult`).
        decode_wall_micros: u64,
    },
}

/// A step's preemption victim, and whether its own row was the one that
/// blocked. A victim that did not block resumes to the KV it held, not to
/// the blocked row's step (Splash `Engine.cpp` resume target).
pub struct PreemptedTurn<P> {
    pub turn: TurnState<P>,
    pub blocked: bool,
}

struct Ordered<T> {
    order: u64,
    value: T,
}

/// FCFS scheduler with a single token budget shared by prefix-hit prefills,
/// cold prefills, and decode rows, or with a measured prefill unit beside
/// the decode rows (Splash `Scheduler::planPrefill`).
pub struct Scheduler<P, Exclusive, Barrier> {
    waiting: VecDeque<TurnState<P>>,
    exclusive_lane: VecDeque<Ordered<Exclusive>>,
    barriers: VecDeque<Ordered<Barrier>>,
    running: Vec<TurnState<P>>,
    max_num_seqs: usize,
    prefill: PrefillUnit,
    /// The lanes the last plan was made without (Splash `excluded_`).
    plan_excluded: Vec<SeqId>,
    counters: Arc<SchedulerCounters>,
    next_order: u64,
    /// Splash `Scheduler::complete`'s `youngestServed` of the last prefill
    /// unit, for the starts held outside the scheduler.
    youngest_served: Option<u64>,
    /// The pass before the next plan spent its prefix budget beside a
    /// running lane: that plan owes its decode rows the step.
    prefix_work_owed: bool,
    /// Round-robin cursor for fixed-budget `exact_prefill_breaks` turns:
    /// holds the `SeqId` of the first budget-deferred exact-pinned prefill
    /// turn from the previous step so the next step starts scanning at it
    /// instead of starving it behind earlier or narrower prefill turns.
    next_exact_prefill_seq: Option<SeqId>,
    global_step: u64,
    stats: SchedulerStats,
}

impl<P, Exclusive, Barrier> Scheduler<P, Exclusive, Barrier> {
    pub fn new(max_num_seqs: usize, budget: u32) -> Result<Self, String> {
        if max_num_seqs == 0 {
            return Err("max_num_seqs must be positive".to_string());
        }
        if budget == 0 {
            return Err("the step token budget must be positive".to_string());
        }
        Ok(Self {
            waiting: VecDeque::new(),
            exclusive_lane: VecDeque::new(),
            barriers: VecDeque::new(),
            running: Vec::new(),
            max_num_seqs,
            prefill: PrefillUnit::Fixed { budget },
            plan_excluded: Vec::new(),
            counters: Arc::new(SchedulerCounters::new(max_num_seqs)),
            next_order: 0,
            youngest_served: None,
            prefix_work_owed: false,
            next_exact_prefill_seq: None,
            global_step: 0,
            stats: SchedulerStats::default(),
        })
    }

    /// Plans prefill as Splash `Scheduler::planPrefill`; the attention-pair
    /// bound is Splash `commandLimits`' `attentionPairs`.
    pub fn with_measured_prefill_cut(mut self, config: MeasuredConfig) -> Self {
        let chunk_rows = PREFILL_CHUNK_ROWS;
        self.prefill = PrefillUnit::Measured {
            native_window: config.native_window,
            chunk_rows,
            pair_bound: dense_attention_pairs(
                u64::from(config.native_window.saturating_sub(chunk_rows)),
                u64::from(chunk_rows),
            ),
            measured: None,
            decode_share: config.decode_share,
            decode_share_per_extra_lane: 0.0,
            prefill_pass_ms: PREFILL_PASS_MS,
            max_prefill_lanes: PREFILL_MAX_LANES,
            decode_debt_ms: 0.0,
            last_decode_ms: 0.0,
        };
        self
    }

    /// Limits how many prefill lanes [`Self::plan_unit`] packs into one
    /// measured unit (clamped to `1..=PREFILL_MAX_LANES`; defaults to
    /// [`PREFILL_MAX_LANES`]).
    ///
    /// Executors that run prefill rows serially (one full forward pass per
    /// lane) should pass `1`: packing joiners into one step yields zero GPU
    /// batching while stalling the leader's first-token decode behind every
    /// joiner's serial forward pass.
    pub fn with_measured_max_prefill_lanes(mut self, max_lanes: usize) -> Self {
        if let PrefillUnit::Measured {
            max_prefill_lanes, ..
        } = &mut self.prefill
        {
            *max_prefill_lanes = max_lanes.clamp(1, PREFILL_MAX_LANES);
        }
        self
    }

    /// Scales effective `decode_share` by `per_extra_lane` for each additional
    /// active decoding lane beyond the first, capped at
    /// [`MAX_SCALED_DECODE_SHARE`] (or `decode_share` if already higher).
    /// Non-finite or non-positive values clamp to `0.0` (flat `decode_share`).
    pub fn with_decode_share_per_extra_lane(mut self, per_extra_lane: f64) -> Self {
        if let PrefillUnit::Measured {
            decode_share_per_extra_lane,
            ..
        } = &mut self.prefill
        {
            *decode_share_per_extra_lane = if per_extra_lane.is_finite() && per_extra_lane > 0.0 {
                per_extra_lane
            } else {
                0.0
            };
        }
        self
    }

    /// Sets the target wall (in milliseconds) for contended prefill passes
    /// (at least 1 ms; defaults to [`PREFILL_PASS_MS`]).
    pub fn with_prefill_pass_ms(mut self, pass_ms: u32) -> Self {
        if let PrefillUnit::Measured {
            prefill_pass_ms, ..
        } = &mut self.prefill
        {
            *prefill_pass_ms = pass_ms.max(1);
        }
        self
    }

    /// Sets the uncontended prefill unit size (at least [`PREFILL_CHUNK_ROWS`])
    /// and updates the attention-pair bound for the configured native window.
    pub fn with_measured_chunk_rows(mut self, chunk_rows: u32) -> Self {
        if let PrefillUnit::Measured {
            native_window,
            chunk_rows: stored_chunk_rows,
            pair_bound,
            ..
        } = &mut self.prefill
        {
            let clamped = chunk_rows.max(PREFILL_CHUNK_ROWS);
            *stored_chunk_rows = clamped;
            *pair_bound = dense_attention_pairs(
                u64::from(native_window.saturating_sub(clamped)),
                u64::from(clamped),
            );
        }
        self
    }

    /// The counters the status reads live.
    pub fn counters(&self) -> Arc<SchedulerCounters> {
        Arc::clone(&self.counters)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    #[doc(hidden)]
    pub fn measures_prefill_cut(&self) -> bool {
        matches!(self.prefill, PrefillUnit::Measured { .. })
    }

    /// The rows of the last timed unit.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    #[doc(hidden)]
    pub fn measured_rows(&self) -> Option<u32> {
        match self.prefill {
            PrefillUnit::Measured { measured, .. } => measured.map(|unit| unit.rows),
            PrefillUnit::Fixed { .. } => None,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn running_vec_mut_for_test(&mut self) -> &mut Vec<TurnState<P>> {
        &mut self.running
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn waiting_vec_mut_for_test(&mut self) -> &mut VecDeque<TurnState<P>> {
        &mut self.waiting
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn take_order_for_test(&mut self) -> u64 {
        self.take_order()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn build_plan_for_test(&mut self, clock: Option<RetryClock>) -> StepPlan {
        self.build_plan(clock)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn admit_waiting_for_test(&mut self) -> Result<(), String> {
        self.admit_waiting()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn contended_for_test(&self) -> bool {
        self.contended()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn apply_result_for_test(
        &mut self,
        plan: &StepPlan,
        result: StepResult,
    ) -> Result<(), String> {
        self.apply_result(plan, result)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn measured_unit_for_test(&self) -> Option<MeasuredUnit> {
        match self.prefill {
            PrefillUnit::Measured { measured, .. } => measured,
            PrefillUnit::Fixed { .. } => None,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn decode_debt_ms_for_test(&self) -> f64 {
        match self.prefill {
            PrefillUnit::Measured { decode_debt_ms, .. } => decode_debt_ms,
            PrefillUnit::Fixed { .. } => 0.0,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_decode_share_for_test(&mut self, decode_share: f64) {
        if let PrefillUnit::Measured {
            decode_share: share,
            decode_debt_ms,
            ..
        } = &mut self.prefill
        {
            *share = decode_share;
            if decode_share == 0.0 {
                *decode_debt_ms = 0.0;
            }
        }
    }

    fn take_order(&mut self) -> u64 {
        let order = self.next_order;
        self.next_order = self.next_order.saturating_add(1);
        order
    }

    /// The submission order of a start held before it has a turn.
    pub fn reserve_order(&mut self) -> u64 {
        self.take_order()
    }

    /// The youngest lane the last measured prefill unit served, once.
    pub fn take_youngest_served(&mut self) -> Option<u64> {
        self.youngest_served.take()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn enqueue_turn(&mut self, turn: TurnState<P>) -> Result<(), String> {
        self.try_enqueue_turn(turn)
            .map_err(|error_and_turn| error_and_turn.0)
    }

    pub fn try_enqueue_turn(
        &mut self,
        mut turn: TurnState<P>,
    ) -> Result<(), Box<(String, TurnState<P>)>> {
        if self
            .waiting
            .iter()
            .chain(self.running.iter())
            .any(|existing| existing.seq_id == turn.seq_id)
        {
            return Err(Box::new((
                format!("duplicate scheduler sequence {}", turn.seq_id),
                turn,
            )));
        }
        turn.status = TurnStatus::Waiting;
        turn.arrival_order = match turn.submitted_order.take() {
            Some(order) => order,
            None => self.take_order(),
        };
        self.waiting.push_back(turn);
        Ok(())
    }

    pub fn enqueue_exclusive(&mut self, value: Exclusive) {
        let order = self.take_order();
        self.exclusive_lane.push_back(Ordered { order, value });
    }

    pub fn enqueue_barrier(&mut self, value: Barrier) {
        let order = self.take_order();
        self.barriers.push_back(Ordered { order, value });
    }

    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty()
            || !self.running.is_empty()
            || !self.exclusive_lane.is_empty()
            || !self.barriers.is_empty()
    }

    /// Whether an ordered control command is waiting for the rows ahead of it
    /// to drain. Model drivers must not perform admission side effects while
    /// this is true: a barrier may invalidate every cache object an admission
    /// would otherwise attach to.
    pub fn has_pending_control(&self) -> bool {
        !self.exclusive_lane.is_empty() || !self.barriers.is_empty()
    }

    pub fn pending_exclusives(&self) -> impl Iterator<Item = &Exclusive> {
        self.exclusive_lane.iter().map(|item| &item.value)
    }

    pub fn pending_barriers(&self) -> impl Iterator<Item = &Barrier> {
        self.barriers.iter().map(|item| &item.value)
    }

    /// Drain all queued exclusive and barrier control commands so fatal
    /// scheduler shutdown can fail every waiting caller cleanly.
    pub fn drain_controls(&mut self) -> (Vec<Exclusive>, Vec<Barrier>) {
        let exclusives = self
            .exclusive_lane
            .drain(..)
            .map(|item| item.value)
            .collect();
        let barriers = self.barriers.drain(..).map(|item| item.value).collect();
        (exclusives, barriers)
    }

    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    pub fn max_num_seqs(&self) -> usize {
        self.max_num_seqs
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    #[doc(hidden)]
    pub fn set_max_num_seqs(&mut self, max_num_seqs: usize) {
        self.max_num_seqs = max_num_seqs.max(1);
    }

    /// One shared token budget per step, each prefill row also ending at its
    /// pinned break, in place of the measured unit.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    #[doc(hidden)]
    pub fn set_fixed_prefill_budget(&mut self, budget: u32) {
        self.prefill = PrefillUnit::Fixed { budget };
    }

    pub fn contains_seq(&self, seq_id: SeqId) -> bool {
        self.waiting
            .iter()
            .chain(self.running.iter())
            .any(|turn| turn.seq_id == seq_id)
    }

    pub(crate) fn live_seq_ids(&self) -> Vec<SeqId> {
        self.waiting
            .iter()
            .chain(self.running.iter())
            .map(|turn| turn.seq_id)
            .collect()
    }

    pub fn has_live_turns(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    /// Whether any waiting or running turn is non-preemptible (e.g. a
    /// scheduled cached-media lane whose raw image payloads were dropped).
    pub fn has_non_preemptible_live_turn(&self) -> bool {
        self.turns().any(|turn| !turn.preemptible)
    }

    /// Whether the next plan owes its decode rows the step: the pass before
    /// it spent its prefix budget, so it plans no prefill unit.
    pub fn set_prefix_work_owed(&mut self, owed: bool) {
        self.prefix_work_owed = owed;
    }

    /// Splash `Engine::lanes_` is not empty: a running turn, or a restore
    /// a turn waits for.
    pub fn has_resident(&self) -> bool {
        !self.running.is_empty() || self.waiting.iter().any(|turn| turn.ssd_lane)
    }

    pub fn has_preempted(&self) -> bool {
        self.waiting
            .iter()
            .any(|turn| turn.status == TurnStatus::Preempted)
    }

    /// Whether a resuming victim may wait for memory: a running row, or a
    /// waiter that arrived before it and so may run ahead of it, can still
    /// free memory. Later waiters and other victims cannot run first, so
    /// waiting on them never ends.
    pub fn resume_may_wait(&self, resuming: &TurnState<P>) -> bool {
        !self.running.is_empty()
            || self.waiting.iter().any(|turn| {
                turn.status != TurnStatus::Preempted
                    && (turn.ssd_lane || turn.arrival_order < resuming.arrival_order)
            })
    }

    fn unallocated_reserved_blocks(&self) -> u32 {
        self.waiting
            .iter()
            .chain(self.running.iter())
            .fold(0u32, |sum, turn| {
                sum.saturating_add(turn.unallocated_reserved_blocks())
            })
    }

    fn reserved_recurrent_state_bytes(&self) -> u64 {
        self.waiting
            .iter()
            .chain(self.running.iter())
            .fold(0u64, |sum, turn| {
                sum.saturating_add(turn.reserved_recurrent_state_bytes())
            })
    }

    /// Off-pool state the waiting and running turns reserved beyond what
    /// their sequences hold now (`held`).
    pub fn outstanding_scheduled_state_bytes(&self, held: impl Fn(SeqId) -> u64) -> u64 {
        self.waiting
            .iter()
            .chain(self.running.iter())
            .fold(0u64, |sum, turn| {
                sum.saturating_add(turn.outstanding_scheduled_state_bytes(held(turn.seq_id)))
            })
    }

    /// Pure read-only unified-memory admission probe that does not mutate
    /// scheduler telemetry or deferral counters.
    pub fn check_reserve_memory(
        &self,
        telemetry: MemoryTelemetry,
        candidate_blocks: u32,
        bytes_per_block: u64,
        resident_state_bytes: u64,
        candidate_state_bytes: u64,
        watermark_fraction: f64,
    ) -> MemoryAdmission {
        memory_admission_decision(
            telemetry,
            self.unallocated_reserved_blocks(),
            candidate_blocks,
            bytes_per_block,
            self.reserved_recurrent_state_bytes()
                .max(resident_state_bytes),
            candidate_state_bytes,
            self.has_live_turns(),
            watermark_fraction,
        )
    }

    pub fn record_memory_telemetry(
        &mut self,
        telemetry: MemoryTelemetry,
        bytes_per_block: u64,
        decision: MemoryAdmission,
    ) {
        self.stats.memory_capacity_bytes = telemetry.capacity_bytes;
        self.stats.memory_watermark_bytes = decision.watermark_bytes;
        self.stats.reserved_block_bytes = decision.reserved_block_bytes;
        self.stats.reserved_state_bytes = decision.reserved_state_bytes;
        if bytes_per_block > 0 {
            let blocks =
                |bytes: u64| bytes.div_euclid(bytes_per_block).min(u64::from(u32::MAX)) as u32;
            self.stats.block_capacity = blocks(telemetry.capacity_bytes);
            self.stats.free_blocks = blocks(telemetry.free_bytes);
            self.stats.reclaimable_blocks = blocks(telemetry.reclaimable_bytes);
            self.stats.allocated_blocks = self
                .stats
                .block_capacity
                .saturating_sub(self.stats.free_blocks);
            self.stats.watermark_blocks = decision
                .watermark_bytes
                .div_ceil(bytes_per_block)
                .min(u64::from(u32::MAX)) as u32;
            self.stats.reserved_blocks = blocks(decision.reserved_block_bytes);
        }
    }

    pub fn record_admission_deferred_state(&mut self) {
        self.stats.admission_deferred_state = self.stats.admission_deferred_state.saturating_add(1);
    }

    pub fn record_admission_deferred_blocks(&mut self) {
        self.stats.admission_deferred_blocks =
            self.stats.admission_deferred_blocks.saturating_add(1);
    }

    pub fn try_reserve_memory(
        &mut self,
        telemetry: MemoryTelemetry,
        candidate_blocks: u32,
        bytes_per_block: u64,
        resident_state_bytes: u64,
        candidate_state_bytes: u64,
        watermark_fraction: f64,
    ) -> MemoryAdmission {
        let decision = self.check_reserve_memory(
            telemetry,
            candidate_blocks,
            bytes_per_block,
            resident_state_bytes,
            candidate_state_bytes,
            watermark_fraction,
        );
        self.record_memory_telemetry(telemetry, bytes_per_block, decision);
        if !decision.admitted {
            let available = telemetry
                .free_bytes
                .saturating_add(telemetry.reclaimable_bytes);
            if decision
                .reserved_block_bytes
                .saturating_add(decision.watermark_bytes)
                > available
            {
                self.record_admission_deferred_blocks();
            } else {
                self.record_admission_deferred_state();
            }
        }
        decision
    }

    pub fn observe_hybrid_memory(
        &mut self,
        blocks: BlockTelemetry,
        bytes_per_block: u64,
        resident_state_bytes: u64,
        watermark_fraction: f64,
    ) -> MemoryAdmission {
        let telemetry = MemoryTelemetry {
            capacity_bytes: u64::from(blocks.total_blocks).saturating_mul(bytes_per_block),
            free_bytes: u64::from(blocks.free_blocks).saturating_mul(bytes_per_block),
            reclaimable_bytes: u64::from(blocks.reclaimable_blocks).saturating_mul(bytes_per_block),
        };
        let decision = memory_admission_decision(
            telemetry,
            self.unallocated_reserved_blocks(),
            0,
            bytes_per_block,
            self.reserved_recurrent_state_bytes()
                .max(resident_state_bytes),
            0,
            self.has_live_turns(),
            watermark_fraction,
        );
        self.stats.block_capacity = blocks.total_blocks;
        self.stats.free_blocks = blocks.free_blocks;
        self.stats.reclaimable_blocks = blocks.reclaimable_blocks;
        self.stats.allocated_blocks = blocks.allocated_blocks;
        self.stats.watermark_blocks = if bytes_per_block == 0 {
            0
        } else {
            decision
                .watermark_bytes
                .div_ceil(bytes_per_block)
                .min(u64::from(u32::MAX)) as u32
        };
        self.stats.reserved_blocks = self.unallocated_reserved_blocks();
        self.stats.memory_capacity_bytes = telemetry.capacity_bytes;
        self.stats.memory_watermark_bytes = decision.watermark_bytes;
        self.stats.reserved_block_bytes = decision.reserved_block_bytes;
        self.stats.reserved_state_bytes = decision.reserved_state_bytes;
        decision
    }

    pub fn park_waiting_for_ssd(&mut self, seq_id: SeqId) -> Result<(), String> {
        let turn = self
            .waiting
            .iter_mut()
            .find(|turn| turn.seq_id == seq_id)
            .ok_or_else(|| format!("cannot park unknown waiting sequence {seq_id}"))?;
        if turn.status != TurnStatus::Waiting {
            return Err(format!("sequence {seq_id} is not admission-waiting"));
        }
        turn.status = TurnStatus::WaitingForSsd;
        turn.ssd_lane = true;
        self.stats.ssd_restore_waiting = self.stats.ssd_restore_waiting.saturating_add(1);
        Ok(())
    }

    pub fn wake_from_ssd(
        &mut self,
        seq_id: SeqId,
        bytes_restored: u64,
        wait: Duration,
    ) -> Result<(), String> {
        let turn = self
            .waiting
            .iter_mut()
            .find(|turn| turn.seq_id == seq_id)
            .ok_or_else(|| format!("cannot wake unknown waiting sequence {seq_id}"))?;
        if turn.status != TurnStatus::WaitingForSsd {
            return Err(format!("sequence {seq_id} is not waiting for SSD"));
        }
        turn.status = TurnStatus::Waiting;
        self.stats.ssd_restore_waiting = self.stats.ssd_restore_waiting.saturating_sub(1);
        self.stats.ssd_restore_bytes = self.stats.ssd_restore_bytes.saturating_add(bytes_restored);
        self.stats.ssd_restore_wait_micros = self
            .stats
            .ssd_restore_wait_micros
            .saturating_add(wait.as_micros().try_into().unwrap_or(u64::MAX));
        Ok(())
    }

    pub fn waiting_turn_mut(&mut self, seq_id: SeqId) -> Option<&mut TurnState<P>> {
        self.waiting.iter_mut().find(|turn| turn.seq_id == seq_id)
    }

    /// Remove every cancelled admission waiter before planning. This avoids
    /// spending a prefill slice on a dead ordinary waiter, and lets a model
    /// drop an SSD waiter's restore ticket immediately instead of waiting for
    /// storage I/O to finish before observing the same flag.
    pub fn take_cancelled_waiters(&mut self) -> Vec<TurnState<P>> {
        let mut cancelled = Vec::new();
        let mut retained = VecDeque::with_capacity(self.waiting.len());
        while let Some(turn) = self.waiting.pop_front() {
            let is_cancelled_waiter =
                matches!(turn.status, TurnStatus::Waiting | TurnStatus::WaitingForSsd)
                    && turn
                        .cancelled
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed));
            if is_cancelled_waiter {
                if turn.status == TurnStatus::WaitingForSsd {
                    self.stats.ssd_restore_waiting =
                        self.stats.ssd_restore_waiting.saturating_sub(1);
                }
                cancelled.push(turn);
            } else {
                retained.push_back(turn);
            }
        }
        self.waiting = retained;
        cancelled
    }

    fn preempt_running_at(&mut self, index: usize) -> TurnState<P> {
        let mut victim = self.running.remove(index);
        victim.status = TurnStatus::Preempted;
        victim.ssd_lane = false;
        victim.block_reservation_active = false;
        victim.recurrent_state_reservation_active = false;
        victim.preemptions = victim.preemptions.saturating_add(1);
        self.stats.preemptions = self.stats.preemptions.saturating_add(1);
        self.drop_stale_decode_debt();
        victim
    }

    /// Undo [`Self::preempt_running_at`] for a victim whose cache was never
    /// released: memory was found without preempting it.
    pub fn reinstate_running(&mut self, mut turn: TurnState<P>) {
        turn.status = TurnStatus::Running;
        turn.block_reservation_active = true;
        turn.recurrent_state_reservation_active = true;
        turn.preemptions = turn.preemptions.saturating_sub(1);
        self.stats.preemptions = self.stats.preemptions.saturating_sub(1);
        self.running.push(turn);
    }

    pub fn preempt_running(&mut self, seq_id: SeqId) -> Option<TurnState<P>> {
        let index = self.running.iter().position(|turn| turn.seq_id == seq_id)?;
        Some(self.preempt_running_at(index))
    }

    /// Every turn the scheduler holds, waiting and running.
    pub fn turns_mut(&mut self) -> impl Iterator<Item = &mut TurnState<P>> {
        self.waiting.iter_mut().chain(self.running.iter_mut())
    }

    /// Every turn the scheduler holds, waiting and running.
    pub fn turns(&self) -> impl Iterator<Item = &TurnState<P>> {
        self.waiting.iter().chain(self.running.iter())
    }

    /// The suspended turn admission tries next (Splash `admitQueued`
    /// resumes one per pass).
    pub fn first_preempted(&self) -> Option<SeqId> {
        self.waiting
            .iter()
            .find(|turn| turn.status == TurnStatus::Preempted)
            .map(|turn| turn.seq_id)
    }

    pub fn running_turn_mut(&mut self, seq_id: SeqId) -> Option<&mut TurnState<P>> {
        self.running.iter_mut().find(|turn| turn.seq_id == seq_id)
    }

    /// Splash `Engine::anotherResident`: a lane other than `seq_id`'s holds
    /// memory that comes back when it ends, a running turn's or a restore's
    /// it waits for.
    pub fn another_resident(&self, seq_id: SeqId) -> bool {
        self.running.iter().any(|turn| turn.seq_id != seq_id)
            || self.waiting.iter().any(|turn| turn.ssd_lane)
    }

    /// Remove a running turn that ends without completing.
    pub fn take_running(&mut self, seq_id: SeqId) -> Option<TurnState<P>> {
        let index = self.running.iter().position(|turn| turn.seq_id == seq_id)?;
        let turn = self.running.remove(index);
        self.drop_stale_decode_debt();
        Some(turn)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn turn_mut(&mut self, seq_id: SeqId) -> Option<&mut TurnState<P>> {
        self.waiting
            .iter_mut()
            .chain(self.running.iter_mut())
            .find(|turn| turn.seq_id == seq_id)
    }

    /// Remove the oldest preempted row for model-specific cache re-preparation.
    /// Preempted rows are deliberately invisible to `admit_waiting`; the model
    /// must first establish a fresh adapter request (or an SSD restore ticket).
    pub fn take_preempted(&mut self) -> Option<TurnState<P>> {
        let index = self
            .waiting
            .iter()
            .position(|turn| turn.status == TurnStatus::Preempted)?;
        self.waiting.remove(index)
    }

    /// Put a victim at the head of the FCFS queue without assigning a new
    /// arrival order. It cannot be admitted until `ready_preempted` succeeds.
    pub fn prepend_preempted(&mut self, mut turn: TurnState<P>) {
        turn.status = TurnStatus::Preempted;
        turn.ssd_lane = false;
        turn.block_reservation_active = false;
        turn.recurrent_state_reservation_active = false;
        self.waiting.push_front(turn);
    }

    /// Publish successful model-specific resume preparation.
    pub fn ready_preempted(&mut self, mut turn: TurnState<P>, waiting_for_ssd: bool) {
        turn.block_reservation_active = true;
        turn.recurrent_state_reservation_active = true;
        turn.ssd_lane = waiting_for_ssd;
        if waiting_for_ssd {
            turn.status = TurnStatus::WaitingForSsd;
            self.stats.ssd_restore_waiting = self.stats.ssd_restore_waiting.saturating_add(1);
        } else {
            turn.status = TurnStatus::Waiting;
        }
        self.waiting.push_front(turn);
    }

    pub fn preemption_mode(
        &self,
        prefix_tokens: u32,
        block_size: u32,
        bytes_per_block: u64,
    ) -> PreemptionMode {
        select_preemption_mode(
            prefix_tokens,
            block_size,
            bytes_per_block,
            self.stats.prefill_tokens,
            self.stats.prefill_micros,
            self.stats.ssd_restore_bytes,
            self.stats.ssd_restore_wait_micros,
        )
    }

    pub fn record_preemption_mode(&mut self, mode: PreemptionMode) {
        match mode {
            PreemptionMode::Recompute => {
                self.stats.preemptions_recompute =
                    self.stats.preemptions_recompute.saturating_add(1);
            }
            PreemptionMode::Ssd => {
                self.stats.preemptions_ssd = self.stats.preemptions_ssd.saturating_add(1);
            }
        }
    }

    pub fn take_waiting(&mut self, seq_id: SeqId) -> Option<TurnState<P>> {
        let index = self.waiting.iter().position(|turn| turn.seq_id == seq_id)?;
        let turn = self.waiting.remove(index)?;
        if turn.status == TurnStatus::WaitingForSsd {
            self.stats.ssd_restore_waiting = self.stats.ssd_restore_waiting.saturating_sub(1);
        }
        Some(turn)
    }

    pub fn running(&self) -> &[TurnState<P>] {
        &self.running
    }

    pub fn stats(&self) -> &SchedulerStats {
        &self.stats
    }

    fn earliest_control_order(&self) -> Option<u64> {
        self.exclusive_lane
            .front()
            .map(|item| item.order)
            .into_iter()
            .chain(self.barriers.front().map(|item| item.order))
            .min()
    }

    fn pop_control_if_due(&mut self) -> Option<SchedulerAction<P, Exclusive, Barrier>> {
        if !self.running.is_empty() {
            return None;
        }
        let waiting_order = self.waiting.iter().map(|turn| turn.arrival_order).min();
        let exclusive_order = self.exclusive_lane.front().map(|item| item.order);
        let barrier_order = self.barriers.front().map(|item| item.order);
        let control_order = exclusive_order.into_iter().chain(barrier_order).min()?;
        if waiting_order.is_some_and(|order| order < control_order) {
            return None;
        }
        if exclusive_order == Some(control_order) {
            return self
                .exclusive_lane
                .pop_front()
                .map(|item| SchedulerAction::Exclusive(item.value));
        }
        debug_assert!(
            self.running.is_empty(),
            "barriers require an empty running set"
        );
        self.barriers
            .pop_front()
            .map(|item| SchedulerAction::Barrier(item.value))
    }

    fn admit_waiting(&mut self) -> Result<(), String> {
        let control_order = self.earliest_control_order();
        // A preempted row keeps its original FCFS position while the model
        // rebuilds or restores its cache. Later arrivals may not leapfrog it:
        // doing so can keep the victim permanently unable to reacquire its
        // reservation and, transitively, hold an ordered barrier forever.
        let preempted_order = self
            .waiting
            .iter()
            .filter(|turn| turn.status == TurnStatus::Preempted)
            .map(|turn| turn.arrival_order)
            .min();
        while self.running.len() < self.max_num_seqs {
            let candidate = self.waiting.iter().position(|turn| {
                turn.status == TurnStatus::Waiting
                    && (turn.ssd_lane
                        || !preempted_order.is_some_and(|order| turn.arrival_order > order))
                    && !control_order.is_some_and(|order| turn.arrival_order > order)
            });
            let Some(candidate) = candidate else {
                break;
            };
            let mut turn = self.waiting.remove(candidate).ok_or_else(|| {
                format!(
                    "scheduler admission selected missing waiting index {candidate} (len={})",
                    self.waiting.len()
                )
            })?;
            turn.status = TurnStatus::Running;
            self.running.push(turn);
            self.stats.admitted = self.stats.admitted.saturating_add(1);
        }
        Ok(())
    }

    fn build_plan(&mut self, clock: Option<RetryClock>) -> StepPlan {
        for turn in &mut self.running {
            turn.snapshot_cancel();
        }
        let prefix_owed = std::mem::take(&mut self.prefix_work_owed);
        let mut budget = match self.prefill {
            PrefillUnit::Fixed { budget } => budget,
            PrefillUnit::Measured { .. } => return self.build_measured_plan(clock, prefix_owed),
        };
        self.plan_excluded.clear();
        let mut rows: Vec<StepRow> = Vec::with_capacity(self.running.len());
        // Decode-first is a priority within ONE phase-free plan, not a decode
        // queue. Every row's kind is still derived from token progress. This
        // matches vLLM v1's running-first budget shape and prevents a long
        // newly admitted prefill from consuming the step budget ahead of an
        // already interactive decode row.
        for planned_kind in [StepKind::Decode, StepKind::Prefill] {
            if planned_kind == StepKind::Prefill {
                for row in &mut rows {
                    let Some(turn) = self.running.iter().find(|turn| turn.seq_id == row.seq_id)
                    else {
                        continue;
                    };
                    let extra = turn.decode_draft_allowance.min(budget);
                    row.num_tokens += extra;
                    budget -= extra;
                }
            }
            let start_idx = if planned_kind == StepKind::Prefill {
                self.next_exact_prefill_seq
                    .and_then(|seq_id| {
                        self.running.iter().position(|turn| {
                            turn.seq_id == seq_id
                                && turn.status == TurnStatus::Running
                                && turn.num_computed_tokens < turn.prompt_tokens
                                && turn.exact_prefill_breaks
                        })
                    })
                    .unwrap_or(0)
            } else {
                0
            };
            let mut first_deferred_exact: Option<SeqId> = None;
            let len = self.running.len();
            for offset in 0..len {
                let turn = &self.running[(start_idx + offset) % len];
                if turn.status != TurnStatus::Running {
                    continue;
                }
                if turn.stream_paused && !turn.cancel_snapshot {
                    continue;
                }
                let pending = turn.num_tokens.saturating_sub(turn.num_computed_tokens);
                if pending == 0 {
                    continue;
                }
                let kind = if turn.num_computed_tokens < turn.prompt_tokens {
                    StepKind::Prefill
                } else {
                    StepKind::Decode
                };
                if kind != planned_kind {
                    continue;
                }
                let row_limit = match kind {
                    StepKind::Prefill => turn
                        .next_prefill_boundary()
                        .saturating_sub(turn.num_computed_tokens),
                    StepKind::Decode => 1,
                };
                let target = pending.min(row_limit);
                if target == 0 {
                    continue;
                }
                let exact =
                    kind == StepKind::Prefill && turn.exact_prefill_breaks && !turn.cancel_snapshot;
                if budget == 0 {
                    if exact && rows.iter().any(|row| row.kind == StepKind::Prefill) {
                        first_deferred_exact.get_or_insert(turn.seq_id);
                    }
                    continue;
                }
                // A whole-prompt prefill row ignores the token budget and is
                // the step's only prefill row; it waits while another turn's
                // prefill row is planned ahead of it.
                let whole = kind == StepKind::Prefill && turn.whole_prompt_prefill;
                if whole && rows.iter().any(|row| row.kind == StepKind::Prefill) {
                    continue;
                }
                // A family-pinned slice (`scheduler_prefill_ends`) must land on
                // its exact boundary so prefix-state capture stays canonical:
                // never shave it off-grid to fit a smaller remaining budget.
                // Defer it when another prefill row is already planned in this
                // step, or run the full slice if it is the step's first prefill
                // row so it cannot starve behind decoding rows.
                let (num_tokens, consume_all) = if whole {
                    (target, true)
                } else if exact && budget < target {
                    if rows.iter().any(|row| row.kind == StepKind::Prefill) {
                        first_deferred_exact.get_or_insert(turn.seq_id);
                        continue;
                    }
                    (target, true)
                } else {
                    (target.min(budget), false)
                };
                if num_tokens == 0 {
                    continue;
                }
                rows.push(StepRow {
                    seq_id: turn.seq_id,
                    kind,
                    token_start: turn.num_computed_tokens,
                    num_tokens,
                    cancel_snapshot: turn.cancel_snapshot,
                });
                budget = if consume_all { 0 } else { budget - num_tokens };
            }
            if planned_kind == StepKind::Prefill
                && rows.iter().any(|row| row.kind == StepKind::Prefill)
            {
                self.next_exact_prefill_seq = first_deferred_exact;
            }
        }
        StepPlan {
            global_step: self.global_step,
            rows,
            contended: self.contended(),
            leader_cut: None,
            prefill_pass_ms: None,
        }
    }

    /// Splash `Scheduler::contended`: a lane decodes, planned or not. A
    /// cancelled or stream-paused lane is not actively decoding.
    fn contended(&self) -> bool {
        self.running.iter().any(|turn| {
            turn.status == TurnStatus::Running
                && turn.num_computed_tokens >= turn.prompt_tokens
                && !turn.cancel_snapshot
                && !turn.stream_paused
        })
    }

    /// Splash `Scheduler::next` + `planPrefill`: the decode rows, outside
    /// the unit; the prefill unit; then the cancelled prefill turns, one
    /// row each, which the executor fails.
    fn build_measured_plan(&mut self, clock: Option<RetryClock>, prefix_owed: bool) -> StepPlan {
        let excluded: Vec<SeqId> = match clock {
            Some(clock) => self
                .running
                .iter()
                .chain(self.waiting.iter())
                .filter(|turn| !retry_ready(&turn.resource_wait, clock.now, clock.epoch))
                .map(|turn| turn.seq_id)
                .collect(),
            _ => Vec::new(),
        };
        let mut rows: Vec<StepRow> = Vec::with_capacity(self.running.len());
        for turn in &self.running {
            if turn.status != TurnStatus::Running
                || turn.num_computed_tokens < turn.prompt_tokens
                || turn.num_tokens <= turn.num_computed_tokens
                || (!turn.cancel_snapshot
                    && (turn.stream_paused || excluded.contains(&turn.seq_id)))
            {
                continue;
            }
            rows.push(StepRow {
                seq_id: turn.seq_id,
                kind: StepKind::Decode,
                token_start: turn.num_computed_tokens,
                num_tokens: 1 + turn.decode_draft_allowance,
                cancel_snapshot: turn.cancel_snapshot,
            });
        }
        let contended = self.contended();
        let mut leader_cut = None;
        let mut prefill_pass_ms = None;
        let max_prefill_lanes = match self.prefill {
            PrefillUnit::Measured {
                max_prefill_lanes, ..
            } => max_prefill_lanes,
            PrefillUnit::Fixed { .. } => PREFILL_MAX_LANES,
        };
        let unit = self.plan_unit(self.ready_lanes(&excluded), contended, max_prefill_lanes);
        // Splash `Scheduler::next`: decode runs while prefill owes it time. A
        // pass runs after this step's decode rows, which pay up to their
        // last wall of the debt first.
        let paid = match (&unit, &self.prefill) {
            (Some(unit), PrefillUnit::Measured { last_decode_ms, .. }) if unit.passes => {
                *last_decode_ms
            }
            _ => 0.0,
        };
        let owed = (prefix_owed
            || matches!(self.prefill, PrefillUnit::Measured { decode_debt_ms, .. } if decode_debt_ms > paid))
            && rows.iter().any(|row| !row.cancel_snapshot);
        if !owed && let Some(unit) = unit {
            if unit.passes {
                let target_ms = match self.prefill {
                    PrefillUnit::Measured {
                        prefill_pass_ms, ..
                    } => prefill_pass_ms,
                    PrefillUnit::Fixed { .. } => PREFILL_PASS_MS,
                };
                prefill_pass_ms = Some(target_ms);
            }
            if unit.leader_cut {
                leader_cut = unit.lanes.first().map(|(lane, _)| lane.seq_id);
            }
            rows.extend(unit.lanes.iter().map(|&(lane, num_tokens)| StepRow {
                seq_id: lane.seq_id,
                kind: StepKind::Prefill,
                token_start: lane.processed,
                num_tokens,
                cancel_snapshot: false,
            }));
        }
        for turn in &self.running {
            if turn.status == TurnStatus::Running
                && turn.num_computed_tokens < turn.prompt_tokens
                && turn.cancel_snapshot
            {
                rows.push(StepRow {
                    seq_id: turn.seq_id,
                    kind: StepKind::Prefill,
                    token_start: turn.num_computed_tokens,
                    num_tokens: 1,
                    cancel_snapshot: true,
                });
            }
        }
        self.plan_excluded = excluded;
        StepPlan {
            global_step: self.global_step,
            rows,
            contended,
            leader_cut,
            prefill_pass_ms,
        }
    }

    /// Splash `Scheduler::readyLanes`: the running prefill lanes, neither
    /// cancelled, stream-paused, nor excluded.
    fn ready_lanes(&self, excluded: &[SeqId]) -> Vec<PrefillLane> {
        self.running
            .iter()
            .filter(|turn| {
                turn.status == TurnStatus::Running
                    && turn.num_computed_tokens < turn.prompt_tokens
                    && turn.num_tokens > turn.num_computed_tokens
                    && !turn.cancel_snapshot
                    && !turn.stream_paused
                    && !excluded.contains(&turn.seq_id)
            })
            .map(prefill_lane)
            .collect()
    }

    /// Whether any resident running or waiting prefill lane (excluding
    /// `candidate`) uses exact canonical prefill breaks.
    pub fn has_exact_prefill_lane(&self, candidate: SeqId) -> bool {
        self.running
            .iter()
            .filter(|turn| {
                turn.status == TurnStatus::Running
                    && turn.seq_id != candidate
                    && turn.num_computed_tokens < turn.prompt_tokens
                    && turn.num_tokens > turn.num_computed_tokens
                    && !turn.cancel_snapshot
                    && !turn.stream_paused
            })
            .chain(self.waiting.iter().filter(|turn| {
                turn.status == TurnStatus::Waiting
                    && turn.seq_id != candidate
                    && turn.num_computed_tokens < turn.prompt_tokens
                    && turn.num_tokens > turn.num_computed_tokens
                    && !turn.cancel_snapshot
            }))
            .any(|turn| turn.exact_prefill_breaks)
    }

    /// Splash `Scheduler::prefillAdmissionOrder`'s resident lanes: Splash
    /// `Scheduler::admit` makes a start a Prefill lane at once, so the
    /// admitted turns not yet promoted are lanes too.
    fn admission_lanes(&self, candidate: SeqId) -> Vec<PrefillLane> {
        let chunk_rows = match self.prefill {
            PrefillUnit::Measured { chunk_rows, .. } => chunk_rows,
            PrefillUnit::Fixed { budget } => budget,
        };
        let to_admission_lane = |turn: &TurnState<P>| {
            let mut lane = prefill_lane(turn);
            // Admitting a candidate triggers `repin_whole_prefills`, so a lone
            // whole-prompt/group turn gives up exclusivity and its whole-prompt
            // break once another turn joins. If the family pins exact slices,
            // keep the repinned first-slice width (`remaining.min(chunk_rows)`)
            // rather than falling back to a modulo tail.
            if lane.whole {
                lane.whole = false;
                lane.exact_slice_rows = if turn.exact_prefill_breaks {
                    Some(lane.remaining.min(chunk_rows))
                } else {
                    None
                };
            }
            lane
        };
        let mut lanes: Vec<PrefillLane> = self
            .running
            .iter()
            .filter(|turn| {
                turn.status == TurnStatus::Running
                    && turn.num_computed_tokens < turn.prompt_tokens
                    && turn.num_tokens > turn.num_computed_tokens
                    && !turn.cancel_snapshot
                    && !turn.stream_paused
            })
            .map(to_admission_lane)
            .collect();
        lanes.extend(
            self.waiting
                .iter()
                .filter(|turn| {
                    turn.status == TurnStatus::Waiting
                        && turn.seq_id != candidate
                        && turn.num_computed_tokens < turn.prompt_tokens
                        && turn.num_tokens > turn.num_computed_tokens
                        && !turn.cancel_snapshot
                })
                .map(to_admission_lane),
        );
        lanes
    }

    /// Splash `Scheduler::planPrefill`: the leader halves under the pair
    /// bound and takes the cut while a lane decodes; joiners take the rows
    /// that spare them one of their own units, when they fit (up to
    /// `max_lanes`).
    fn plan_unit(
        &self,
        mut ready: Vec<PrefillLane>,
        contended: bool,
        max_lanes: usize,
    ) -> Option<PlannedUnit> {
        let PrefillUnit::Measured {
            chunk_rows,
            pair_bound,
            measured,
            ..
        } = self.prefill
        else {
            return None;
        };
        ready.sort_by(|a, b| {
            if leads_before(a, b) {
                std::cmp::Ordering::Less
            } else if leads_before(b, a) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        let (&leader, joiners) = ready.split_first()?;
        let passes = leader.passes && contended && !leader.whole;
        // A unit a pass started keeps its rows to its last pass.
        if let Some(rows) = leader.started_rows {
            return Some(PlannedUnit {
                lanes: vec![(leader, rows)],
                leader_cut: false,
                passes,
            });
        }
        let pairs =
            |position: u32, rows: u32| dense_attention_pairs(u64::from(position), u64::from(rows));
        let unit = if contended && !passes {
            cut_rows(&leader, measured)
        } else {
            chunk_rows
        };
        let (leader_rows, leader_cut) = if let Some(exact_rows) = leader.exact_slice_rows {
            // Never shave a family-pinned canonical slice under `pair_bound`
            // or `cut_rows`; when contended with `leader.passes`, layer-sliced
            // `PREFILL_PASS_MS` passes bound decode latency instead.
            (exact_rows, false)
        } else {
            let mut own = leader.remaining.min(chunk_rows);
            while own > PREFILL_MIN_ROWS && pairs(leader.processed, own) > pair_bound {
                own /= 2;
            }
            (own.min(unit), unit < own)
        };
        let mut lanes = vec![(leader, leader_rows)];
        let mut unit_rows = leader_rows;
        let mut unit_pairs = pairs(leader.processed, leader_rows);
        for &lane in joiners {
            if lanes.len() == max_lanes || passes || leader.whole {
                break;
            }
            if lane.started_rows.is_some() || lane.whole || (contended && lane.passes) {
                continue;
            }
            let rows = lane
                .exact_slice_rows
                .unwrap_or_else(|| (lane.remaining - 1) % chunk_rows + 1);
            let with = unit_pairs + pairs(lane.processed, rows);
            if unit_rows + rows > unit || with > pair_bound {
                continue;
            }
            lanes.push((lane, rows));
            unit_rows += rows;
            unit_pairs = with;
        }
        Some(PlannedUnit {
            lanes,
            leader_cut,
            passes,
        })
    }

    /// Splash `Scheduler::prefillAdmissionOrder` for one candidate of
    /// `prompt_tokens`, `cached` of them reused: whether the first unit it
    /// would join serves it, i.e. holds it and either ends its prompt or
    /// leaves it waiting for no other lane's prompt. A start holds its memory from its
    /// first unit to its last, so one that would join and then wait out
    /// another's prompt stays queued until it leads.
    /// A held start ranks by its `submitted` order and `overtaken` count.
    pub fn serves_candidate(
        &self,
        seq_id: SeqId,
        cached: u32,
        prompt_tokens: u32,
        submitted: Option<u64>,
        overtaken: u32,
        passes: bool,
    ) -> bool {
        self.serves_candidate_with_first_slice(
            seq_id,
            cached,
            prompt_tokens,
            submitted,
            overtaken,
            passes,
            None,
        )
    }

    /// Like [`Self::serves_candidate`], but pins the candidate's first slice
    /// to `first_slice_rows` when the family uses exact canonical prefill
    /// breaks (`exact_prefill_breaks == true`), so the admission probe checks
    /// the candidate's actual leading slice instead of a Splash modulo tail.
    #[allow(clippy::too_many_arguments)]
    pub fn serves_candidate_with_first_slice(
        &self,
        seq_id: SeqId,
        cached: u32,
        prompt_tokens: u32,
        submitted: Option<u64>,
        overtaken: u32,
        passes: bool,
        first_slice_rows: Option<u32>,
    ) -> bool {
        self.serves_candidate_impl(
            seq_id,
            cached,
            prompt_tokens,
            submitted,
            overtaken,
            passes,
            first_slice_rows,
            false,
        )
    }

    /// Like [`Self::serves_candidate_with_first_slice`], but evaluates whether
    /// the candidate will be served once any currently mid-pass peer units
    /// (`started_rows.is_some()`) finish their active pass unit.
    ///
    /// Used only for cold-tier restore candidates so background SSD reads can
    /// start and overlap with a peer's held pass unit without letting the
    /// newcomer overtake that peer during GPU execution (`leads_before` still
    /// pins `started_rows.is_some()` first in `plan_unit`).
    #[allow(clippy::too_many_arguments)]
    pub fn serves_candidate_after_started_passes(
        &self,
        seq_id: SeqId,
        cached: u32,
        prompt_tokens: u32,
        submitted: Option<u64>,
        overtaken: u32,
        passes: bool,
        first_slice_rows: Option<u32>,
    ) -> bool {
        self.serves_candidate_impl(
            seq_id,
            cached,
            prompt_tokens,
            submitted,
            overtaken,
            passes,
            first_slice_rows,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn serves_candidate_impl(
        &self,
        seq_id: SeqId,
        cached: u32,
        prompt_tokens: u32,
        submitted: Option<u64>,
        overtaken: u32,
        passes: bool,
        first_slice_rows: Option<u32>,
        ignore_started_rows: bool,
    ) -> bool {
        let processed = cached.min(prompt_tokens.saturating_sub(1));
        let PrefillUnit::Measured { chunk_rows, .. } = self.prefill else {
            return true;
        };
        if prompt_tokens == 0 {
            return true;
        }
        let remaining = prompt_tokens - processed;
        let mut ready = self.admission_lanes(seq_id);
        let mut contended = self.contended();
        if ignore_started_rows {
            // Only project across a single held pass unit; when two or more
            // units are simultaneously mid-pass (e.g. an overdue lane
            // preempting a non-overdue pass), defer conservatively instead of
            // guessing multi-unit completion order.
            let mut started_orders = ready
                .iter()
                .filter(|lane| lane.started_rows.is_some())
                .map(|lane| lane.arrival_order);
            let (Some(youngest_started), None) = (started_orders.next(), started_orders.next())
            else {
                return false;
            };
            let mut projected = Vec::with_capacity(ready.len());
            for mut lane in ready {
                if let Some(started) = lane.started_rows.take() {
                    let advanced = started.min(lane.remaining);
                    lane.processed = lane.processed.saturating_add(advanced);
                    lane.remaining = lane.remaining.saturating_sub(advanced);
                    // Mirrors `observe_prefill_unit`: `turn.overtaken` resets
                    // to 0 on the served lane once its pass unit finishes, and
                    // a lifetime-overdue lane spends `OVERDUE_SERVE_CREDIT`
                    // from `total_overtakes` so a shorter newcomer can jump
                    // ahead before the long prompt regains overdue priority.
                    lane.overdue = self
                        .running
                        .iter()
                        .chain(self.waiting.iter())
                        .find(|turn| turn.seq_id == lane.seq_id)
                        .is_some_and(|turn| {
                            total_overtakes_after_serve(turn.total_overtakes, turn.overtaken)
                                >= MAX_TOTAL_OVERTAKES
                        });
                    if lane.remaining == 0 {
                        // Peer completes its prompt at the end of its held pass
                        // unit and transitions to decode, so the next prefill
                        // unit runs contended.
                        contended = true;
                        continue;
                    }
                    if lane.exact_slice_rows.is_some() {
                        lane.exact_slice_rows = self
                            .running
                            .iter()
                            .chain(self.waiting.iter())
                            .find(|turn| turn.seq_id == lane.seq_id)
                            .map(|turn| {
                                if turn.whole_prompt_prefill {
                                    lane.remaining.min(chunk_rows).max(1)
                                } else {
                                    turn.pinned_prefill_breaks
                                        .iter()
                                        .copied()
                                        .find(|&boundary| boundary > lane.processed)
                                        .unwrap_or(turn.prompt_tokens)
                                        .saturating_sub(lane.processed)
                                        .max(1)
                                }
                            });
                    }
                } else if lane.arrival_order < youngest_started {
                    // Mirrors `Scheduler::complete`: an older unserved peer
                    // increments `overtaken` by 1 when a younger started unit
                    // finishes, which can promote it to overdue.
                    if let Some(turn) = self
                        .running
                        .iter()
                        .chain(self.waiting.iter())
                        .find(|turn| turn.seq_id == lane.seq_id)
                    {
                        let next_total = turn.total_overtakes.max(turn.overtaken).saturating_add(1);
                        lane.overdue = turn.overtaken.saturating_add(1) >= MAX_OVERTAKES
                            || next_total >= MAX_TOTAL_OVERTAKES;
                    }
                }
                projected.push(lane);
            }
            ready = projected;
        }
        let exact_slice_rows = first_slice_rows
            .map(|rows| rows.min(remaining).max(1))
            .or_else(|| {
                ready
                    .iter()
                    .any(|lane| lane.exact_slice_rows.is_some())
                    .then(|| remaining.min(chunk_rows))
            });
        let candidate = PrefillLane {
            seq_id,
            arrival_order: submitted.unwrap_or(self.next_order),
            processed,
            remaining,
            overdue: overtaken >= MAX_OVERTAKES,
            passes,
            started_rows: None,
            exact_slice_rows,
            whole: false,
        };
        ready.push(candidate);
        // Admission keeps Splash's `PREFILL_MAX_LANES` joiner check: a short
        // newcomer beside a leader that finishes its prompt in one slice is
        // admitted immediately onto a scheduled lane (filling concurrent lanes,
        // overlapping prefix prep/restore, and letting Auto multi-lane decode
        // engage), while `build_measured_plan` honors `max_prefill_lanes` so
        // serial executors never stall the leader's Token-0 decode behind a
        // joiner's serial prefill in the same `StepPlan`.
        let Some(unit) = self.plan_unit(ready.clone(), contended, PREFILL_MAX_LANES) else {
            return true;
        };
        let rows_of = |lane: &PrefillLane| {
            unit.lanes
                .iter()
                .find(|(planned, _)| planned.seq_id == lane.seq_id)
                .map(|&(_, rows)| rows)
        };
        let Some(rows) = rows_of(&candidate) else {
            return false;
        };
        rows == candidate.remaining
            || !ready.iter().any(|other| {
                other.seq_id != seq_id
                    && leads_before(other, &candidate)
                    && rows_of(other) != Some(other.remaining)
            })
    }

    /// Splash `Engine::prepare`'s first half: a control command that is
    /// due, or the admitted turns' plan. With `clock`, a measured plan is
    /// made without the waiters whose retry is not due.
    pub fn prepare_step(
        &mut self,
        clock: Option<RetryClock>,
    ) -> Result<Prepared<P, Exclusive, Barrier>, String> {
        if let Some(action) = self.pop_control_if_due() {
            return Ok(Prepared::Action(action));
        }
        self.admit_waiting()?;
        if self.running.is_empty() {
            return Ok(Prepared::Action(SchedulerAction::Idle));
        }
        let plan = self.build_plan(clock);
        if plan.rows.is_empty() {
            return Ok(Prepared::Action(SchedulerAction::Idle));
        }
        Ok(Prepared::Plan(plan))
    }

    /// [`Self::prepare_step`] and [`Self::finish_step`] with every row
    /// granted.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn drive_once<E>(
        &mut self,
        executor: &mut E,
    ) -> Result<SchedulerAction<P, Exclusive, Barrier>, SchedulerError<E::Error>>
    where
        E: StepExecutor<P>,
    {
        match self
            .prepare_step(None)
            .map_err(SchedulerError::InvalidResult)?
        {
            Prepared::Action(action) => Ok(action),
            Prepared::Plan(plan) => self.finish_step(plan, &[], executor, JudgePolicy::Legacy),
        }
    }

    /// Runs the granted rows of `plan` and applies the result; a denied
    /// row reports zero progress (Splash: a refused lane leaves the plan).
    pub fn finish_step<E>(
        &mut self,
        plan: StepPlan,
        grants: &[RowGrant],
        executor: &mut E,
        policy: JudgePolicy,
    ) -> Result<SchedulerAction<P, Exclusive, Barrier>, SchedulerError<E::Error>>
    where
        E: StepExecutor<P>,
    {
        let denied: HashMap<SeqId, Denial> = plan
            .rows
            .iter()
            .zip(grants)
            .filter_map(|(row, grant)| grant.map(|denial| (row.seq_id, denial)))
            .collect();
        let executed = StepPlan {
            global_step: plan.global_step,
            rows: plan
                .rows
                .iter()
                .filter(|row| !denied.contains_key(&row.seq_id))
                .cloned()
                .collect(),
            contended: plan.contended,
            leader_cut: plan.leader_cut,
            prefill_pass_ms: plan.prefill_pass_ms,
        };
        let result = if executed.rows.is_empty() {
            StepResult {
                rows: Vec::new(),
                executed_decode_batch: 0,
                executed_greedy_epilogue_batch: 0,
                rows_alloc_evicted: 0,
                prefill_wall_micros: 0,
                prefill_io_wait_micros: 0,
                decode_wall_micros: 0,
            }
        } else {
            executor
                .execute(&executed, &mut self.running)
                .map_err(SchedulerError::Executor)?
        };
        if result.rows.len() != executed.rows.len() {
            return Err(SchedulerError::InvalidResult(format!(
                "executor returned {} rows for a {}-row plan",
                result.rows.len(),
                executed.rows.len()
            )));
        }
        let executed_decode_batch = result.executed_decode_batch;
        let executed_greedy_epilogue_batch = result.executed_greedy_epilogue_batch;
        let rows_alloc_evicted = result.rows_alloc_evicted;
        let (prefill_wall_micros, prefill_io_wait_micros, decode_wall_micros) = (
            result.prefill_wall_micros,
            result.prefill_io_wait_micros,
            result.decode_wall_micros,
        );
        let mut ran = result.rows.into_iter();
        let rows: Vec<RowStepResult> = plan
            .rows
            .iter()
            .filter_map(|row| {
                if denied.contains_key(&row.seq_id) {
                    Some(RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: 0,
                        generated_token: None,
                        speculative: None,
                        finished: false,
                        allocation_blocked: true,
                        prefill_micros: 0,
                        prefill_in_flight: false,
                    })
                } else {
                    ran.next()
                }
            })
            .collect();
        let result = StepResult {
            rows,
            executed_decode_batch,
            executed_greedy_epilogue_batch,
            rows_alloc_evicted,
            prefill_wall_micros,
            prefill_io_wait_micros,
            decode_wall_micros,
        };
        let blocked_rows: HashSet<SeqId> = result
            .rows
            .iter()
            .filter(|row| row.allocation_blocked)
            .map(|row| row.seq_id)
            .collect();
        let progressed = result.rows.iter().any(|row| !row.allocation_blocked);
        let planned_decode_rows = executed
            .rows
            .iter()
            .filter(|row| row.kind == StepKind::Decode)
            .count();
        if executed_decode_batch > planned_decode_rows {
            return Err(SchedulerError::InvalidResult(format!(
                "executor reported decode occupancy {executed_decode_batch} for {planned_decode_rows} planned decode rows"
            )));
        }
        if executed_greedy_epilogue_batch > executed_decode_batch {
            return Err(SchedulerError::InvalidResult(format!(
                "executor reported greedy epilogue occupancy {executed_greedy_epilogue_batch} for {executed_decode_batch} executed decode rows"
            )));
        }
        let prefill_lane_micros: Vec<(SeqId, u64)> = plan
            .rows
            .iter()
            .zip(&result.rows)
            .filter(|(planned, output)| {
                planned.kind == StepKind::Prefill
                    && !planned.cancel_snapshot
                    && !output.allocation_blocked
                    && output.prefill_micros > 0
            })
            .map(|(planned, output)| (planned.seq_id, output.prefill_micros))
            .collect();
        self.apply_result(&plan, result)
            .map_err(SchedulerError::InvalidResult)?;
        self.global_step = self.global_step.saturating_add(1);
        self.stats.global_steps = self.global_step;
        self.stats.rows_alloc_evicted = self
            .stats
            .rows_alloc_evicted
            .saturating_add(u64::from(rows_alloc_evicted));
        let decode_occupancy = executed_decode_batch;
        if decode_occupancy != 0 {
            self.stats.max_batch_occupancy = self.stats.max_batch_occupancy.max(decode_occupancy);
            *self
                .stats
                .decode_batch_occupancy_hist
                .entry(decode_occupancy)
                .or_default() += 1;
        }
        if executed_greedy_epilogue_batch != 0 {
            self.stats.fused_greedy_epilogue_steps =
                self.stats.fused_greedy_epilogue_steps.saturating_add(1);
        }

        let mut preempted = None;
        let mut blocked_alone = None;
        let mut blocked = Vec::new();
        match policy {
            JudgePolicy::Ledger => {
                if !denied.is_empty() && progressed {
                    self.stats.replans = self.stats.replans.saturating_add(1);
                }
                // A row the executor blocked after its claim was granted
                // lacked KV blocks.
                let executor_kv = Denial {
                    blocks: Some(BlockRefusal::default()),
                    ..Denial::default()
                };
                blocked = plan
                    .rows
                    .iter()
                    .filter(|row| blocked_rows.contains(&row.seq_id))
                    .map(|row| {
                        (
                            row.seq_id,
                            denied.get(&row.seq_id).copied().unwrap_or(executor_kv),
                        )
                    })
                    .collect();
            }
            JudgePolicy::Legacy => {
                if !blocked_rows.is_empty() {
                    if let Some(index) = self
                        .running
                        .iter()
                        .rposition(|turn| turn.status == TurnStatus::Running && turn.preemptible)
                    {
                        let another_lane =
                            self.running.len() > 1 || self.waiting.iter().any(|turn| turn.ssd_lane);
                        if !another_lane {
                            blocked_alone = Some(self.running[index].seq_id);
                        } else {
                            let turn = self.preempt_running_at(index);
                            let blocked = blocked_rows.contains(&turn.seq_id);
                            preempted = Some(Box::new(PreemptedTurn { turn, blocked }));
                        }
                    } else if !progressed
                        && let Some(turn) = self
                            .running
                            .iter()
                            .rev()
                            .find(|turn| {
                                turn.status == TurnStatus::Running
                                    && blocked_rows.contains(&turn.seq_id)
                            })
                            .or_else(|| {
                                self.running
                                    .iter()
                                    .rev()
                                    .find(|turn| turn.status == TurnStatus::Running)
                            })
                    {
                        blocked_alone = Some(turn.seq_id);
                    }
                }
            }
        }

        let mut completed = Vec::new();
        let mut retained = Vec::with_capacity(self.running.len());
        for turn in self.running.drain(..) {
            if turn.status == TurnStatus::Draining {
                self.stats.completed = self.stats.completed.saturating_add(1);
                completed.push(turn);
            } else {
                retained.push(turn);
            }
        }
        self.running = retained;
        Ok(SchedulerAction::Stepped {
            planned: plan.rows.iter().map(|row| row.seq_id).collect(),
            prefill_wall_micros,
            prefill_lane_micros,
            decode_wall_micros,
            #[cfg(any(test, feature = "test-hooks"))]
            plan,
            completed,
            preempted,
            blocked_alone,
            blocked,
            progressed,
        })
    }

    /// Splash `Engine::laneToYield`: the preemptible running lane of the lowest rank.
    pub fn lane_to_yield(&self) -> Option<SeqId> {
        self.running
            .iter()
            .filter(|turn| turn.status == TurnStatus::Running && turn.preemptible)
            .min_by_key(|turn| turn.claim_rank())
            .map(|turn| turn.seq_id)
    }

    /// Splash `Scheduler::commit`'s overtakes and `complete`'s measure and
    /// counters over the unit's rows that ran: a blocked, denied or cancelled
    /// row is one the unit ran without, and a row that ran untimed sizes
    /// nothing. A lane refused its row is passed over as Splash's replan
    /// leaves it (`Engine::tick` commits with the excluded lanes less the
    /// refused). Returns `(prefill_ran, decode_ran)` so `settle_prefill_unit`
    /// can apply the step's net decode-debt update before clamping.
    fn observe_prefill_unit(&mut self, plan: &StepPlan, result: &StepResult) -> (bool, bool) {
        // A unit that earlier passes started ends here with only part of
        // its wall: it sizes nothing.
        let resumed = plan.rows.iter().any(|planned| {
            planned.kind == StepKind::Prefill
                && self.running.iter().any(|turn| {
                    turn.seq_id == planned.seq_id
                        && turn.prefill_unit == Some((planned.token_start, planned.num_tokens))
                })
        });
        let PrefillUnit::Measured {
            measured,
            last_decode_ms,
            ..
        } = &mut self.prefill
        else {
            return (false, false);
        };
        let mut served: Vec<SeqId> = Vec::new();
        let mut cancelled: Vec<SeqId> = Vec::new();
        let (mut rows, mut pairs, mut untimed) = (0u32, 0u64, false);
        let mut decoded = 0usize;
        // Splash `Scheduler::complete` for a pass: its wall is owed and
        // sampled; the unit counts, sizes and overtakes once, at its last.
        let mut passed = false;
        for (planned, output) in plan.rows.iter().zip(&result.rows) {
            if planned.kind != StepKind::Prefill {
                if !output.allocation_blocked && !planned.cancel_snapshot {
                    decoded += 1;
                }
                continue;
            }
            if planned.cancel_snapshot {
                cancelled.push(planned.seq_id);
            }
            if output.allocation_blocked || planned.cancel_snapshot {
                continue;
            }
            if output.prefill_micros == 0 {
                untimed = true;
                continue;
            }
            passed = true;
            if output.prefill_in_flight {
                continue;
            }
            served.push(planned.seq_id);
            rows += planned.num_tokens;
            pairs += dense_attention_pairs(
                u64::from(planned.token_start),
                u64::from(planned.num_tokens),
            );
        }
        let decode_ran = decoded > 0 && result.decode_wall_micros > 0;
        if decode_ran {
            *last_decode_ms = result.decode_wall_micros as f64 / 1000.0;
        }
        if rows > 0
            && !untimed
            && !resumed
            && result.prefill_wall_micros > 0
            && plan.prefill_pass_ms.is_none()
        {
            *measured = Some(MeasuredUnit {
                rows,
                pairs,
                millis: result.prefill_wall_micros as f64 / 1000.0,
            });
        }
        let counters = &self.counters;
        if decoded > 0 {
            counters.decode_batches.fetch_add(1, Ordering::Relaxed);
            let width = decoded.min(counters.decode_batches_by_width.len()) - 1;
            counters.decode_batches_by_width[width].fetch_add(1, Ordering::Relaxed);
        }
        if rows > 0 {
            counters.prefill_units.fetch_add(1, Ordering::Relaxed);
            counters.prefill_batches.fetch_add(1, Ordering::Relaxed);
            counters
                .prefill_rows
                .fetch_add(u64::from(rows), Ordering::Relaxed);
            if plan
                .leader_cut
                .is_some_and(|leader| served.contains(&leader))
            {
                counters.bound_cuts.fetch_add(1, Ordering::Relaxed);
            }
        }
        if passed && plan.contended && result.prefill_wall_micros > 0 {
            counters
                .contended_prefill
                .add(result.prefill_wall_micros.saturating_mul(1000));
        }
        if passed && plan.prefill_pass_ms.is_some() {
            counters.prefill_passes.fetch_add(1, Ordering::Relaxed);
        }
        let Some(youngest) = self
            .running
            .iter()
            .filter(|turn| served.contains(&turn.seq_id))
            .map(|turn| turn.arrival_order)
            .max()
        else {
            return (passed, decode_ran);
        };
        self.youngest_served = Some(youngest);
        let excluded = &self.plan_excluded;
        let waiting = self
            .waiting
            .iter_mut()
            .filter(|turn| matches!(turn.status, TurnStatus::Waiting | TurnStatus::WaitingForSsd));
        let prefilling = self.running.iter_mut().filter(|turn| {
            turn.status == TurnStatus::Running && turn.num_computed_tokens < turn.prompt_tokens
        });
        for turn in prefilling.chain(waiting) {
            if excluded.contains(&turn.seq_id) || cancelled.contains(&turn.seq_id) {
                continue;
            }
            if served.contains(&turn.seq_id) {
                turn.total_overtakes =
                    total_overtakes_after_serve(turn.total_overtakes, turn.overtaken);
                turn.overtaken = 0;
            } else if turn.arrival_order < youngest {
                turn.total_overtakes = turn
                    .total_overtakes
                    .max(turn.overtaken)
                    .saturating_add(1)
                    .min(MAX_TOTAL_OVERTAKES);
                if turn.overtaken < MAX_OVERTAKES {
                    turn.overtaken += 1;
                }
            }
        }
        (true, decode_ran)
    }

    /// Splash `Scheduler::complete` after progress: a prefill unit owes the
    /// lanes that decode beside it now (those it finished included, none it
    /// was planned without) its decode share of its wall, offset by any
    /// decode phase that ran in the same step before clamping to zero; then
    /// the stale debt drops.
    fn settle_prefill_unit(
        &mut self,
        prefill_ran: bool,
        prefill_wall_micros: u64,
        decode_wall_micros: u64,
    ) {
        let PrefillUnit::Measured {
            decode_share,
            decode_share_per_extra_lane,
            decode_debt_ms,
            ..
        } = &mut self.prefill
        else {
            return;
        };
        let excluded = &self.plan_excluded;
        let active_decoders = self
            .running
            .iter()
            .filter(|turn| {
                turn.status == TurnStatus::Running
                    && turn.num_computed_tokens >= turn.prompt_tokens
                    && !turn.cancel_snapshot
                    && !turn.stream_paused
                    && !excluded.contains(&turn.seq_id)
            })
            .count();
        let eff_share =
            if active_decoders > 1 && *decode_share > 0.0 && *decode_share_per_extra_lane > 0.0 {
                let cap = MAX_SCALED_DECODE_SHARE.max(*decode_share);
                (*decode_share + *decode_share_per_extra_lane * ((active_decoders - 1) as f64))
                    .min(cap)
            } else {
                *decode_share
            };
        let accrued_ms =
            if prefill_ran && prefill_wall_micros > 0 && active_decoders > 0 && eff_share > 0.0 {
                eff_share * prefill_wall_micros as f64 / 1000.0
            } else {
                0.0
            };
        let paid_ms = if decode_wall_micros > 0 {
            decode_wall_micros as f64 / 1000.0
        } else {
            0.0
        };
        if accrued_ms > 0.0 || paid_ms > 0.0 {
            *decode_debt_ms = (*decode_debt_ms + accrued_ms - paid_ms).max(0.0);
        }
        self.drop_stale_decode_debt();
    }

    /// Splash `Scheduler::snapshot`'s phase counts for the status: the
    /// turns here by phase (a resident lane waiting for its retry is still
    /// prefilling or decoding, as `noteRefusal` leaves its phase), plus the
    /// requests the caller holds before admission, `queued` waiting for
    /// scheduling and `waiting_resources` refused a lane or memory.
    pub fn publish_gauges(&self, mut queued: u64, mut waiting_resources: u64) {
        let mut waiting_prefix = 0u64;
        for turn in &self.waiting {
            match turn.status {
                TurnStatus::Waiting => queued += 1,
                TurnStatus::Preempted => waiting_resources += 1,
                TurnStatus::WaitingForSsd => waiting_prefix += 1,
                _ => {}
            }
        }
        let (mut prefilling, mut decoding) = (0u64, 0u64);
        for turn in &self.running {
            if turn.status != TurnStatus::Running {
                continue;
            }
            if turn.num_computed_tokens < turn.prompt_tokens {
                prefilling += 1;
            } else {
                decoding += 1;
            }
        }
        let counters = &self.counters;
        counters.queued.store(queued, Ordering::Relaxed);
        counters
            .waiting_resources
            .store(waiting_resources, Ordering::Relaxed);
        counters
            .waiting_prefix
            .store(waiting_prefix, Ordering::Relaxed);
        counters.prefilling.store(prefilling, Ordering::Relaxed);
        counters.decoding.store(decoding, Ordering::Relaxed);
    }

    /// Splash `Scheduler::dropStaleDecodeDebt`: no lane decodes, so none is
    /// owed.
    fn drop_stale_decode_debt(&mut self) {
        let PrefillUnit::Measured { decode_debt_ms, .. } = &mut self.prefill else {
            return;
        };
        let decoding = self.running.iter().any(|turn| {
            turn.status == TurnStatus::Running
                && turn.num_computed_tokens >= turn.prompt_tokens
                && !turn.cancel_snapshot
                && !turn.stream_paused
        });
        if !decoding {
            *decode_debt_ms = 0.0;
        }
    }

    fn apply_result(&mut self, plan: &StepPlan, result: StepResult) -> Result<(), String> {
        if result.rows.len() != plan.rows.len() {
            return Err(format!(
                "executor returned {} rows for a {}-row plan",
                result.rows.len(),
                plan.rows.len()
            ));
        }
        let mut seen = HashSet::with_capacity(result.rows.len());
        for (planned, output) in plan.rows.iter().zip(&result.rows) {
            if planned.seq_id != output.seq_id {
                return Err(format!(
                    "executor row order mismatch: planned {}, returned {}",
                    planned.seq_id, output.seq_id
                ));
            }
            if !seen.insert(output.seq_id) {
                return Err(format!("executor returned duplicate row {}", output.seq_id));
            }
            if output.allocation_blocked {
                if output.num_computed_tokens != 0
                    || output.generated_token.is_some()
                    || output.finished
                    || output.speculative.is_some()
                {
                    return Err(format!(
                        "blocked executor row {} must report zero progress and remain live",
                        output.seq_id
                    ));
                }
            } else if let Some(spec) = &output.speculative {
                let max_verified = if spec.tree_verified {
                    planned.num_tokens.max(32)
                } else {
                    planned.num_tokens
                };
                if planned.kind != StepKind::Decode
                    || spec.verified_tokens > max_verified
                    || output.num_computed_tokens > spec.verified_tokens
                    || output.generated_token.is_some()
                    || (!output.finished
                        && (spec.generated_tokens.len() != output.num_computed_tokens as usize
                            || output.num_computed_tokens == 0))
                {
                    return Err(format!(
                        "invalid speculative progress for request {}",
                        output.seq_id
                    ));
                }
            } else if output.prefill_in_flight {
                if planned.kind != StepKind::Prefill
                    || output.num_computed_tokens != 0
                    || output.generated_token.is_some()
                    || output.finished
                {
                    return Err(format!(
                        "a prefill pass of request {} must report no computed token",
                        output.seq_id
                    ));
                }
            } else if output.num_computed_tokens != planned.num_tokens {
                return Err(format!(
                    "executor row {} computed {} tokens for a {}-token slice",
                    output.seq_id, output.num_computed_tokens, planned.num_tokens
                ));
            }
            let turn = self
                .running
                .iter()
                .find(|turn| turn.seq_id == output.seq_id)
                .ok_or_else(|| format!("executor returned unknown row {}", output.seq_id))?;
            if output.speculative.is_some()
                && turn.num_tokens != turn.num_computed_tokens.saturating_add(1)
            {
                return Err(format!(
                    "speculative request {} must have exactly one pending anchor",
                    turn.seq_id
                ));
            }
            if output.generated_token.is_some()
                && turn
                    .num_computed_tokens
                    .checked_add(output.num_computed_tokens)
                    != Some(turn.num_tokens)
            {
                return Err(format!(
                    "request {} generated before all {} known tokens were computed",
                    turn.seq_id, turn.num_tokens
                ));
            }
        }
        let (prefill_ran, decode_ran) = self.observe_prefill_unit(plan, &result);
        let prefill_debt_micros = result
            .prefill_wall_micros
            .saturating_sub(result.prefill_io_wait_micros);
        let decode_wall_micros = if decode_ran {
            result.decode_wall_micros
        } else {
            0
        };
        for (planned, output) in plan.rows.iter().zip(result.rows) {
            let turn = self
                .running
                .iter_mut()
                .find(|turn| turn.seq_id == output.seq_id)
                .ok_or_else(|| format!("executor returned unknown row {}", output.seq_id))?;
            if planned.kind == StepKind::Prefill && !output.allocation_blocked {
                turn.prefill_unit = output
                    .prefill_in_flight
                    .then_some((planned.token_start, planned.num_tokens));
            }
            turn.num_computed_tokens = turn
                .num_computed_tokens
                .checked_add(output.num_computed_tokens)
                .ok_or_else(|| format!("request {} computed-token overflow", turn.seq_id))?;
            // Splash `Scheduler::promptCompleted`.
            if turn.num_computed_tokens >= turn.prompt_tokens {
                turn.overtaken = 0;
                turn.total_overtakes = 0;
            }
            if turn.block_size != 0 {
                turn.block_materialized_blocks = turn
                    .block_materialized_blocks
                    .max(turn.num_computed_tokens.div_ceil(turn.block_size));
            }
            if let Some(token) = output.generated_token {
                turn.token_history.push(token);
                turn.num_tokens = turn
                    .num_tokens
                    .checked_add(1)
                    .ok_or_else(|| format!("request {} token-count overflow", turn.seq_id))?;
            }
            if let Some(spec) = output.speculative {
                turn.num_tokens = turn
                    .num_tokens
                    .checked_add(
                        u32::try_from(spec.generated_tokens.len())
                            .map_err(|_| "speculative output length overflow")?,
                    )
                    .ok_or_else(|| format!("request {} token-count overflow", turn.seq_id))?;
                turn.token_history.extend(spec.generated_tokens);
            }
            if output.finished {
                turn.status = TurnStatus::Draining;
            }
            if output.prefill_micros != 0 {
                self.stats.prefill_tokens = self
                    .stats
                    .prefill_tokens
                    .saturating_add(u64::from(output.num_computed_tokens));
                self.stats.prefill_micros = self
                    .stats
                    .prefill_micros
                    .saturating_add(output.prefill_micros);
            }
        }
        self.settle_prefill_unit(prefill_ran, prefill_debt_micros, decode_wall_micros);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane(
        seq_id: SeqId,
        arrival_order: u64,
        remaining: u32,
        overdue: bool,
        started_rows: Option<u32>,
    ) -> PrefillLane {
        PrefillLane {
            seq_id,
            arrival_order,
            processed: 0,
            remaining,
            overdue,
            passes: true,
            started_rows,
            exact_slice_rows: None,
            whole: false,
        }
    }

    #[test]
    fn leads_before_pins_started_prefill_ahead_of_shorter_unstarted_newcomer() {
        let paused_long = lane(1, 1, 40_000, false, Some(2048));
        let short_newcomer = lane(2, 2, 300, false, None);
        assert!(leads_before(&paused_long, &short_newcomer));
        assert!(!leads_before(&short_newcomer, &paused_long));

        // Once the unit completes (`started_rows = None`), shortest remaining leads.
        let unstarted_long = lane(1, 1, 37_952, false, None);
        assert!(leads_before(&short_newcomer, &unstarted_long));
        assert!(!leads_before(&unstarted_long, &short_newcomer));

        // Overdue lanes still beat non-overdue started lanes (starvation safety).
        let overdue_unstarted = lane(3, 0, 50_000, true, None);
        assert!(leads_before(&overdue_unstarted, &paused_long));
        assert!(!leads_before(&paused_long, &overdue_unstarted));

        // Among overdue lanes, an already-started pass unit leads ahead of unstarted.
        let overdue_started = lane(4, 5, 50_000, true, Some(2048));
        assert!(leads_before(&overdue_started, &overdue_unstarted));
        assert!(!leads_before(&overdue_unstarted, &overdue_started));
    }

    #[test]
    fn scheduler_stats_to_js_exports_prefill_and_replan_counters() {
        let stats = SchedulerStats {
            prefill_tokens: 12_345,
            prefill_micros: 678_900,
            replans: 7,
            ..SchedulerStats::default()
        };
        let js = stats.to_js();
        assert_eq!(js.prefill_tokens, 12_345.0);
        assert_eq!(js.prefill_micros, 678_900.0);
        assert_eq!(js.replans, 7.0);
    }

    #[test]
    fn double_preemption_mid_replay_after_one_generated_token_keeps_suppress_sample() {
        let prompt = [10u32, 20, 30, 40];
        let mut turn = TurnState::new(1, prompt.to_vec(), 4, vec![4], None, ()).expect("turn");
        // Prefill finished and sampled G = 1 token (`99`), leaving it pending.
        turn.token_history.push(99);
        turn.num_tokens = 5;

        // First preemption in decode rewinds num_computed_tokens to 0.
        let replay1 = install_preemption_replay_impl(&mut turn, &prompt, 2).expect("replay 1");
        assert!(replay1.suppress_sample);
        assert_eq!(replay1.tokens, prompt);
        assert_eq!(turn.prompt_tokens, 4);
        assert_eq!(turn.num_computed_tokens, 0);
        assert_eq!(turn.num_tokens, 5);

        // Preempted again immediately at num_computed_tokens == 0 before any replay slice runs.
        let replay2 = install_preemption_replay_impl(&mut turn, &prompt, 2).expect("replay 2");
        assert!(replay2.suppress_sample);
        assert_eq!(replay2.tokens, prompt);
        assert_eq!(turn.prompt_tokens, 4);
        assert_eq!(turn.num_computed_tokens, 0);
        assert_eq!(turn.num_tokens, 5);

        // Resumes partial replay (num_computed_tokens < prompt.len()), then preempted again.
        turn.num_computed_tokens = 2;
        let replay3 = install_preemption_replay_impl(&mut turn, &prompt, 2).expect("replay 3");
        assert!(
            replay3.suppress_sample,
            "second preemption mid-replay must keep suppress_sample=true so prefill does not sample a duplicate token"
        );
        assert_eq!(replay3.tokens, prompt);
        assert_eq!(turn.prompt_tokens, 4);
        assert_eq!(turn.num_computed_tokens, 0);
        assert_eq!(turn.num_tokens, 5);
        assert_eq!(turn.token_history, [10, 20, 30, 40, 99]);
    }

    #[test]
    fn double_preemption_mid_replay_after_five_generated_tokens_preserves_full_history() {
        let prompt = [1u32, 2, 3, 4];
        let mut turn = TurnState::new(2, prompt.to_vec(), 4, vec![4], None, ()).expect("turn");
        // G = 5 generated tokens; 101..=104 were computed in decode, 105 is pending.
        turn.token_history.extend([101, 102, 103, 104, 105]);
        turn.num_tokens = 9;
        turn.num_computed_tokens = 8;

        let expected_replay = [1u32, 2, 3, 4, 101, 102, 103, 104];

        // First preemption in decode.
        let replay1 = install_preemption_replay_impl(&mut turn, &prompt, 3).expect("replay 1");
        assert!(replay1.suppress_sample);
        assert_eq!(replay1.tokens, expected_replay);
        assert_eq!(turn.prompt_tokens, 8);
        assert_eq!(turn.num_computed_tokens, 0);

        // Second preemption while mid-replay below original_prompt_len (`num_computed < prompt`).
        turn.num_computed_tokens = 2;
        let replay2 = install_preemption_replay_impl(&mut turn, &prompt, 3).expect("replay 2");
        assert!(replay2.suppress_sample);
        assert_eq!(replay2.tokens, expected_replay);
        assert_eq!(turn.prompt_tokens, 8);
        assert_eq!(turn.num_computed_tokens, 0);
        assert_eq!(turn.num_tokens, 9);

        // Third preemption while mid-replay between prompt and target (`prompt <= num_computed < prompt + 4`).
        turn.num_computed_tokens = 6;
        let replay3 = install_preemption_replay_impl(&mut turn, &prompt, 3).expect("replay 3");
        assert!(replay3.suppress_sample);
        assert_eq!(replay3.tokens, expected_replay);
        assert_eq!(turn.prompt_tokens, 8);
        assert_eq!(turn.num_computed_tokens, 0);
        assert_eq!(turn.num_tokens, 9);
        assert_eq!(turn.token_history, [1, 2, 3, 4, 101, 102, 103, 104, 105]);

        // Verify completing all chunked replay slices (`[3, 6, 8]`) and resuming
        // decode passes `apply_result` cleanly.
        assert_eq!(turn.pinned_prefill_breaks, [3, 6, 8]);
        let mut scheduler = Scheduler::<(), (), ()>::new(1, 8).expect("scheduler");
        scheduler.enqueue_turn(turn).expect("enqueue");
        for expected_slice in [3u32, 3, 2] {
            let Prepared::Plan(replay_plan) = scheduler.prepare_step(None).expect("replay plan")
            else {
                panic!("expected replay prefill plan");
            };
            assert_eq!(replay_plan.rows.len(), 1);
            assert_eq!(replay_plan.rows[0].kind, StepKind::Prefill);
            assert_eq!(replay_plan.rows[0].num_tokens, expected_slice);
            scheduler
                .apply_result(
                    &replay_plan,
                    StepResult {
                        rows: vec![RowStepResult {
                            seq_id: 2,
                            num_computed_tokens: expected_slice,
                            generated_token: None,
                            speculative: None,
                            finished: false,
                            allocation_blocked: false,
                            prefill_micros: 100,
                            prefill_in_flight: false,
                        }],
                        executed_decode_batch: 0,
                        executed_greedy_epilogue_batch: 0,
                        rows_alloc_evicted: 0,
                        prefill_wall_micros: 100,
                        prefill_io_wait_micros: 0,
                        decode_wall_micros: 0,
                    },
                )
                .expect("replay slice should satisfy apply_result");
        }

        let Prepared::Plan(decode_plan) = scheduler.prepare_step(None).expect("decode plan") else {
            panic!("expected decode plan after replay");
        };
        assert_eq!(decode_plan.rows.len(), 1);
        assert_eq!(decode_plan.rows[0].kind, StepKind::Decode);
        assert_eq!(decode_plan.rows[0].token_start, 8);
        assert_eq!(decode_plan.rows[0].num_tokens, 1);
        scheduler
            .apply_result(
                &decode_plan,
                StepResult {
                    rows: vec![RowStepResult {
                        seq_id: 2,
                        num_computed_tokens: 1,
                        generated_token: Some(106),
                        speculative: None,
                        finished: false,
                        allocation_blocked: false,
                        prefill_micros: 0,
                        prefill_in_flight: false,
                    }],
                    executed_decode_batch: 1,
                    executed_greedy_epilogue_batch: 0,
                    rows_alloc_evicted: 0,
                    prefill_wall_micros: 0,
                    prefill_io_wait_micros: 0,
                    decode_wall_micros: 50,
                },
            )
            .expect("post-replay decode should satisfy apply_result");
        assert_eq!(scheduler.running()[0].num_computed_tokens, 9);
        assert_eq!(scheduler.running()[0].num_tokens, 10);
        assert_eq!(scheduler.running()[0].token_history.last(), Some(&106));
    }

    #[test]
    fn multi_chunk_long_prompt_retains_starvation_protection_across_chunks() {
        let mut scheduler = Scheduler::<(), (), ()>::new(32, PREFILL_CHUNK_ROWS)
            .expect("scheduler")
            .with_measured_prefill_cut(MeasuredConfig {
                native_window: 262_144,
                decode_share: 0.0,
            });

        // Contending decoder (seq 1) so each prefill step runs a single lane.
        let mut decoder = TurnState::new(1, vec![1; 4], 4, Vec::new(), None, ()).expect("decoder");
        decoder.token_history.push(7);
        decoder.num_tokens = 5;
        scheduler.enqueue_turn(decoder).expect("enqueue decoder");

        // Long 6-chunk prompt (seq 2, 12,288 tokens) running in 2048-token pass units.
        let mut long_turn = TurnState::new(
            2,
            vec![1; 6 * PREFILL_CHUNK_ROWS as usize],
            0,
            Vec::new(),
            None,
            (),
        )
        .expect("long turn");
        long_turn.prefill_passes = true;
        scheduler.enqueue_turn(long_turn).expect("enqueue long");

        // 15 shorter newcomers (seq 10..25, 300 tokens each) so short demand
        // persists across all 6 chunks of the long prompt.
        for seq in 10..25 {
            let mut short =
                TurnState::new(seq, vec![1; 300], 0, Vec::new(), None, ()).expect("short turn");
            short.prefill_passes = true;
            scheduler.enqueue_turn(short).expect("enqueue short");
        }

        let run_step = |sched: &mut Scheduler<(), (), ()>| -> Option<SeqId> {
            let Prepared::Plan(plan) = sched.prepare_step(None).expect("prepare") else {
                panic!("expected plan");
            };
            let mut prefill_seq = None;
            let mut rows = Vec::with_capacity(plan.rows.len());
            let mut decode_count = 0usize;
            for row in &plan.rows {
                if row.kind == StepKind::Decode {
                    decode_count += 1;
                    rows.push(RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: row.num_tokens,
                        generated_token: Some(7),
                        speculative: None,
                        finished: false,
                        allocation_blocked: false,
                        prefill_micros: 0,
                        prefill_in_flight: false,
                    });
                } else {
                    prefill_seq = Some(row.seq_id);
                    let prompt_tokens = sched
                        .running()
                        .iter()
                        .find(|t| t.seq_id == row.seq_id)
                        .expect("running prefill turn")
                        .prompt_tokens;
                    let finishes_prompt = row.token_start + row.num_tokens >= prompt_tokens;
                    rows.push(RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: row.num_tokens,
                        generated_token: None,
                        speculative: None,
                        finished: finishes_prompt && row.seq_id >= 10,
                        allocation_blocked: false,
                        prefill_micros: 50_000,
                        prefill_in_flight: false,
                    });
                }
            }
            sched
                .apply_result(
                    &plan,
                    StepResult {
                        rows,
                        executed_decode_batch: decode_count,
                        executed_greedy_epilogue_batch: 0,
                        rows_alloc_evicted: 0,
                        prefill_wall_micros: if prefill_seq.is_some() { 50_000 } else { 0 },
                        prefill_io_wait_micros: 0,
                        decode_wall_micros: if decode_count > 0 { 10_000 } else { 0 },
                    },
                )
                .expect("apply_result");
            prefill_seq
        };

        let mut short_overtakes_before_long_done = 0u32;
        let mut overtakes_since_last_long = 0u32;
        let mut gaps_before_chunk = Vec::new();
        let mut long_chunks = 0u32;
        loop {
            let served = run_step(&mut scheduler).expect("prefill row");
            if served == 2 {
                long_chunks += 1;
                gaps_before_chunk.push(overtakes_since_last_long);
                overtakes_since_last_long = 0;
            } else {
                short_overtakes_before_long_done += 1;
                overtakes_since_last_long += 1;
            }
            let long = scheduler
                .running()
                .iter()
                .find(|t| t.seq_id == 2)
                .expect("long turn");
            if long.num_computed_tokens >= long.prompt_tokens {
                assert_eq!(long.overtaken, 0);
                assert_eq!(long.total_overtakes, 0);
                break;
            }
        }
        assert_eq!(long_chunks, 6);
        // Chunk 1 runs after MAX_OVERTAKES (3); chunk 2 hits MAX_TOTAL_OVERTAKES
        // after 1 more overtake and spends OVERDUE_SERVE_CREDIT (2), so every
        // remaining chunk allows exactly 2 short overtakes (steady progress with
        // no starvation AND no multi-chunk monopoly).
        assert_eq!(
            gaps_before_chunk,
            vec![
                MAX_OVERTAKES,
                MAX_TOTAL_OVERTAKES - MAX_OVERTAKES,
                OVERDUE_SERVE_CREDIT,
                OVERDUE_SERVE_CREDIT,
                OVERDUE_SERVE_CREDIT,
                OVERDUE_SERVE_CREDIT,
            ]
        );
        assert_eq!(
            short_overtakes_before_long_done,
            MAX_TOTAL_OVERTAKES + 4 * OVERDUE_SERVE_CREDIT
        );

        // Trickled overtakes (1 short turn arriving before each intermediate chunk,
        // then a burst once cumulative overtakes hit MAX_TOTAL_OVERTAKES) must
        // promote the long prompt via `total_overtakes` without waiting for
        // `overtaken == MAX_OVERTAKES`, and still bound later bursts to
        // `OVERDUE_SERVE_CREDIT`.
        let mut trickled = Scheduler::<(), (), ()>::new(32, PREFILL_CHUNK_ROWS)
            .expect("scheduler")
            .with_measured_prefill_cut(MeasuredConfig {
                native_window: 262_144,
                decode_share: 0.0,
            });
        let mut dec2 = TurnState::new(1, vec![1; 4], 4, Vec::new(), None, ()).expect("decoder");
        dec2.token_history.push(7);
        dec2.num_tokens = 5;
        trickled.enqueue_turn(dec2).expect("enqueue dec2");
        let mut long2 = TurnState::new(
            2,
            vec![1; 6 * PREFILL_CHUNK_ROWS as usize],
            0,
            Vec::new(),
            None,
            (),
        )
        .expect("long2");
        long2.prefill_passes = true;
        trickled.enqueue_turn(long2).expect("enqueue long2");

        let mut next_short: SeqId = 100;
        // First 3 chunks: 1 short arrives per round -> `overtaken` stays <= 1 while
        // `total_overtakes` climbs to 3.
        for expected_total in 1..=3u32 {
            let mut short =
                TurnState::new(next_short, vec![1; 300], 0, Vec::new(), None, ()).expect("short");
            short.prefill_passes = true;
            trickled.enqueue_turn(short).expect("enqueue short");
            let short_id = next_short;
            next_short += 1;

            assert_eq!(run_step(&mut trickled), Some(short_id));
            assert_eq!(run_step(&mut trickled), Some(2));
            let long = trickled
                .running()
                .iter()
                .find(|t| t.seq_id == 2)
                .expect("long2");
            assert_eq!(long.overtaken, 0);
            assert_eq!(long.total_overtakes, expected_total);
        }

        // Round 4: enqueue 3 short turns at once. The first short pushes
        // `total_overtakes` from 3 -> 4 (MAX_TOTAL_OVERTAKES) with `overtaken == 1`,
        // so the long prompt immediately takes overdue priority ahead of the
        // remaining 2 short turns!
        let mut burst_ids = Vec::new();
        for _ in 0..3 {
            let mut short =
                TurnState::new(next_short, vec![1; 300], 0, Vec::new(), None, ()).expect("short");
            short.prefill_passes = true;
            trickled.enqueue_turn(short).expect("enqueue short");
            burst_ids.push(next_short);
            next_short += 1;
        }
        assert_eq!(run_step(&mut trickled), Some(burst_ids[0]));
        let long_after_one = trickled
            .running()
            .iter()
            .find(|t| t.seq_id == 2)
            .expect("long2");
        assert_eq!(long_after_one.overtaken, 1);
        assert_eq!(long_after_one.total_overtakes, MAX_TOTAL_OVERTAKES);

        // Long chunk 4 preempts burst_ids[1] and burst_ids[2], then spends
        // OVERDUE_SERVE_CREDIT (4 -> 2).
        assert_eq!(run_step(&mut trickled), Some(2));
        let long_after_chunk4 = trickled
            .running()
            .iter()
            .find(|t| t.seq_id == 2)
            .expect("long2");
        assert_eq!(long_after_chunk4.overtaken, 0);
        assert_eq!(
            long_after_chunk4.total_overtakes,
            MAX_TOTAL_OVERTAKES - OVERDUE_SERVE_CREDIT
        );

        // `serves_candidate_after_started_passes` must mirror
        // `observe_prefill_unit`:
        // (a) once a lifetime-overdue started lane finishes its held chunk, it
        //     spends `OVERDUE_SERVE_CREDIT` and yields to a shorter newcomer;
        // (b) when a younger started lane finishes while an older unstarted lane
        //     is at `MAX_TOTAL_OVERTAKES - 1`, the older lane promotes to
        //     overdue and beats a fresh shorter newcomer.
        let mut proj = Scheduler::<(), (), ()>::new(8, PREFILL_CHUNK_ROWS)
            .expect("scheduler")
            .with_measured_prefill_cut(MeasuredConfig {
                native_window: 262_144,
                decode_share: 0.0,
            });
        let mut dec3 = TurnState::new(1, vec![1; 4], 4, Vec::new(), None, ()).expect("dec3");
        dec3.token_history.push(7);
        dec3.num_tokens = 5;
        proj.enqueue_turn(dec3).expect("enqueue dec3");
        let mut long3 = TurnState::new(2, vec![1; 40_000], 0, Vec::new(), None, ()).expect("long3");
        long3.prefill_passes = true;
        long3.total_overtakes = MAX_TOTAL_OVERTAKES;
        long3.prefill_unit = Some((0, PREFILL_CHUNK_ROWS));
        proj.enqueue_turn(long3).expect("enqueue long3");
        let _ = proj.prepare_step(None).expect("admit");
        assert!(
            proj.serves_candidate_after_started_passes(9, 0, 300, None, 0, true, None),
            "after an overdue started chunk completes, a shorter newcomer must be able to jump ahead"
        );

        let mut proj_promote = Scheduler::<(), (), ()>::new(8, PREFILL_CHUNK_ROWS)
            .expect("scheduler")
            .with_measured_prefill_cut(MeasuredConfig {
                native_window: 262_144,
                decode_share: 0.0,
            });
        let mut dec4 = TurnState::new(1, vec![1; 4], 4, Vec::new(), None, ()).expect("dec4");
        dec4.token_history.push(7);
        dec4.num_tokens = 5;
        proj_promote.enqueue_turn(dec4).expect("enqueue dec4");
        let mut long4 = TurnState::new(2, vec![1; 40_000], 0, Vec::new(), None, ()).expect("long4");
        long4.prefill_passes = true;
        long4.total_overtakes = MAX_TOTAL_OVERTAKES - 1;
        long4.overtaken = 1;
        proj_promote.enqueue_turn(long4).expect("enqueue long4");
        let mut young_started =
            TurnState::new(3, vec![1; 300], 0, Vec::new(), None, ()).expect("young_started");
        young_started.prefill_passes = true;
        young_started.prefill_unit = Some((0, 300));
        proj_promote
            .enqueue_turn(young_started)
            .expect("enqueue young_started");
        let _ = proj_promote.prepare_step(None).expect("admit");
        assert!(
            !proj_promote.serves_candidate_after_started_passes(9, 0, 300, None, 0, true, None),
            "unstarted older lane at MAX_TOTAL_OVERTAKES - 1 must promote to overdue after younger started pass finishes"
        );
    }

    #[test]
    fn overdue_long_prompt_yields_to_short_newcomer_then_regains_priority() {
        let mut scheduler = Scheduler::<(), (), ()>::new(16, PREFILL_CHUNK_ROWS)
            .expect("scheduler")
            .with_measured_prefill_cut(MeasuredConfig {
                native_window: 262_144,
                decode_share: 0.0,
            });

        // Contending decoder (seq 1).
        let mut decoder = TurnState::new(1, vec![1; 4], 4, Vec::new(), None, ()).expect("decoder");
        decoder.token_history.push(7);
        decoder.num_tokens = 5;
        scheduler.enqueue_turn(decoder).expect("enqueue decoder");

        // Long multi-chunk prompt (seq 2) that has already reached MAX_TOTAL_OVERTAKES.
        let mut long_turn = TurnState::new(
            2,
            vec![1; 6 * PREFILL_CHUNK_ROWS as usize],
            0,
            Vec::new(),
            None,
            (),
        )
        .expect("long turn");
        long_turn.prefill_passes = true;
        long_turn.total_overtakes = MAX_TOTAL_OVERTAKES;
        scheduler.enqueue_turn(long_turn).expect("enqueue long");

        // Enqueue 3 short newcomers under decode contention.
        for seq in [10, 11, 12] {
            let mut short =
                TurnState::new(seq, vec![1; 300], 0, Vec::new(), None, ()).expect("short");
            short.prefill_passes = true;
            scheduler.enqueue_turn(short).expect("enqueue short");
        }

        let step_once = |sched: &mut Scheduler<(), (), ()>| -> SeqId {
            let Prepared::Plan(plan) = sched.prepare_step(None).expect("prepare") else {
                panic!("expected plan");
            };
            let mut prefill_seq = None;
            let mut rows = Vec::with_capacity(plan.rows.len());
            let mut decode_count = 0usize;
            for row in &plan.rows {
                if row.kind == StepKind::Decode {
                    decode_count += 1;
                    rows.push(RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: row.num_tokens,
                        generated_token: Some(7),
                        speculative: None,
                        finished: false,
                        allocation_blocked: false,
                        prefill_micros: 0,
                        prefill_in_flight: false,
                    });
                } else {
                    prefill_seq = Some(row.seq_id);
                    let prompt_tokens = sched
                        .running()
                        .iter()
                        .find(|t| t.seq_id == row.seq_id)
                        .expect("running prefill turn")
                        .prompt_tokens;
                    let finishes = row.token_start + row.num_tokens >= prompt_tokens;
                    rows.push(RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: row.num_tokens,
                        generated_token: None,
                        speculative: None,
                        finished: finishes && row.seq_id >= 10,
                        allocation_blocked: false,
                        prefill_micros: 50_000,
                        prefill_in_flight: false,
                    });
                }
            }
            sched
                .apply_result(
                    &plan,
                    StepResult {
                        rows,
                        executed_decode_batch: decode_count,
                        executed_greedy_epilogue_batch: 0,
                        rows_alloc_evicted: 0,
                        prefill_wall_micros: 50_000,
                        prefill_io_wait_micros: 0,
                        decode_wall_micros: 10_000,
                    },
                )
                .expect("apply_result");
            prefill_seq.expect("prefill row")
        };

        // Step 1: overdue long prompt runs its chunk first, spending OVERDUE_SERVE_CREDIT.
        assert_eq!(step_once(&mut scheduler), 2);
        let long = scheduler.running().iter().find(|t| t.seq_id == 2).unwrap();
        assert_eq!(long.overtaken, 0);
        assert_eq!(
            long.total_overtakes,
            MAX_TOTAL_OVERTAKES - OVERDUE_SERVE_CREDIT
        );

        // Steps 2 & 3: shorter newcomers 10 and 11 jump ahead (2 overtakes = OVERDUE_SERVE_CREDIT),
        // restoring the long prompt back to MAX_TOTAL_OVERTAKES without monopolizing prefill.
        assert_eq!(step_once(&mut scheduler), 10);
        assert_eq!(step_once(&mut scheduler), 11);
        let long = scheduler.running().iter().find(|t| t.seq_id == 2).unwrap();
        assert_eq!(long.overtaken, OVERDUE_SERVE_CREDIT);
        assert_eq!(long.total_overtakes, MAX_TOTAL_OVERTAKES);

        // Step 4: long prompt has regained overdue priority and beats short newcomer 12.
        assert_eq!(step_once(&mut scheduler), 2);
    }
}
