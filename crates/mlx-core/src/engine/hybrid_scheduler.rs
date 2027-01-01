//! Engine-owned continuous-batching lifecycle for hybrid paged-KV plus
//! recurrent-state model families.
//!
//! Plain text autoregressive turns share one scheduler step. Native MTP,
//! multimodal turns, raw generation, calibration, persistence, and training
//! remain ordered barriers and execute through the existing command handler.

#[cfg(not(feature = "test-hooks"))]
mod speculative;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod speculative;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use napi::bindgen_prelude::{Error, Result};
use napi_derive::napi;

use crate::array::MxArray;
use crate::decode_profiler::DecodeProfiler;
use crate::engine;
use crate::engine::backend::{
    ChunkSink, PagedBackend, PagedPrefix, ResetScope, StreamEmitter, ThinkingSetup, TurnOutput,
    TurnTokenObserver,
};
use crate::engine::cmd::{ChatCmd, handle_chat_cmd};
use crate::engine::governor::allocate::{
    Admission, Denial, KvAdmission, Refusal, StateAdmission, UnitSources, Verdict, allocate,
    capacity_exhausted, judge, page_shortfall,
};
use crate::engine::governor::governor::{
    ClaimHandle, ClaimRef, Failure, Governor, MemoryAccounts, Reservation, ResourceWaitStatus,
    Scope, next_request_id,
};
use crate::engine::governor::ledger::{
    CertainReuse, ClaimClass, ClaimRank, ClaimSpec, Need, NeedTiming, ReachClass, Stage,
    Taken as LedgerTaken, UnitKey as LedgerKey, UnitRuns, Victim, VictimQuery, VictimSource,
    WantedChains,
};
use crate::engine::governor::metrics::{
    Gap, GapCause, GapClock, PassWork, Timeline, TtftClock, TtftPart, TtftParts, WholeTurnScope,
};
use crate::engine::governor::wait::{
    LaneWork, ResourceWait, WaitReason, Waiter, defer_resource_retry, defer_wait, note_refusal,
    resource_timeout, retry_ready, sync_claims, tick,
};
use crate::engine::model_command::{FamilyCommand, ModelCommand, handle_model_command};
use crate::engine::progress::{TurnProgress, Waiting};
use crate::engine::scheduler::{
    BlockTelemetry, JudgePolicy, MeasuredConfig, PREFILL_CHUNK_ROWS, PREFILL_PASS_MS,
    PreemptedTurn, PreemptionMode, PreemptionReplay, Prepared, RetryClock, RowGrant, RowStepResult,
    Scheduler, SchedulerAction, SchedulerError, StepExecutor, StepKind, StepPlan, StepResult,
    TurnState, TurnStatus, install_preemption_replay, is_paged_allocation_blocked,
};
use crate::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
use crate::model_thread::{LoopControl, ResponseTx, StreamTx};
use crate::sampling::{check_repetition_cutoff, sample};
use crate::stream::{DeviceType, Stream, StreamContext, WiredResidency};

/// Default per-lane backpressure stall timeout (`35_000 ms` = server's 30s
/// `DEFAULT_SSE_DRAIN_TIMEOUT_MS` + 5s grace so the HTTP SSE writer closes
/// cleanly first while direct JS/native consumers still get a hard backstop).
const DEFAULT_STREAM_STALL_TIMEOUT_MS: u64 = 35_000;
const SSE_DRAIN_GRACE_MS: u64 = 5_000;

#[cfg(feature = "test-hooks")]
thread_local! {
    #[doc(hidden)]
    pub static TEST_STREAM_STALL_TIMEOUT: std::cell::Cell<Option<Duration>> =
        const { std::cell::Cell::new(None) };
}

/// Resolve the maximum duration a single streaming lane may remain
/// backpressure-paused before the scheduler aborts ONLY that lane and reclaims
/// its KV/recurrent/governor resources.
pub(crate) fn stream_stall_timeout() -> Duration {
    #[cfg(feature = "test-hooks")]
    if let Some(override_timeout) = TEST_STREAM_STALL_TIMEOUT.with(|cell| cell.get()) {
        return override_timeout;
    }
    if let Ok(raw) = std::env::var("MLX_STREAM_STALL_TIMEOUT_MS")
        && let Ok(ms) = raw.trim().parse::<u64>()
        && ms > 0
    {
        return Duration::from_millis(ms);
    }
    if let Ok(raw) = std::env::var("MLX_SSE_DRAIN_TIMEOUT_MS")
        && let Ok(ms) = raw.trim().parse::<u64>()
        && ms > 0
    {
        return Duration::from_millis(ms.saturating_add(SSE_DRAIN_GRACE_MS));
    }
    Duration::from_millis(DEFAULT_STREAM_STALL_TIMEOUT_MS)
}
use crate::tokenizer::Qwen3Tokenizer;
use crate::transformer::paged_kv_cache_adapter::BlockRefusal;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, RestoreUploadBudget, SeqId};

/// Uninhabited restore ticket used by cache managers whose prefix restore is
/// synchronous on the model thread.
pub enum NoRestoreTicket {}

/// Model-thread time a drive pass may spend on prefix work (starts,
/// restore uploads and landings, the state tier's tick) beside a running
/// lane before it starts no further prefix unit.
#[cfg(not(feature = "test-hooks"))]
const PREFIX_PASS_MS: f64 = 50.0;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const PREFIX_PASS_MS: f64 = 50.0;

pub enum ScheduledPrefixAdmission<P, R> {
    Ready(P),
    Waiting { provisional: P, restore: R },
}

/// Outcome of preparing a cached-media scheduled turn's prefix: either a normal
/// scheduled prefix admission, or a zero-loss fallback back to the exclusive
/// lane (e.g., when a covering media prefix cell was evicted while parked).
pub enum CachedMediaPrefixOutcome<P, R> {
    Admission(ScheduledPrefixAdmission<P, R>),
    FallbackExclusive,
}

pub struct ScheduledRestoreResult<P> {
    pub prefix: P,
    pub bytes_restored: u64,
    pub wait: Duration,
    pub materialized_blocks: u32,
    pub profiler_prefill_tokens: u32,
    pub extra_prefill_breaks: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct SchedulerCacheSnapshot {
    pub blocks: BlockTelemetry,
    pub max_total_blocks: u32,
    pub bytes_per_block: u64,
}

/// Lock-free seqlock snapshot of the paged KV pool's block counts, updated on
/// the model thread during [`HybridSchedulerState::drive_pass`] so telemetry
/// readers never queue a scheduler barrier and never observe torn counters.
#[derive(Debug, Default)]
pub struct LivePoolSnapshot {
    /// Seqlock generation: `0` = unset, odd = writer active, even `>= 2` = coherent snapshot.
    seq: std::sync::atomic::AtomicU64,
    observed_at_ms: std::sync::atomic::AtomicU64,
    block_capacity: AtomicU32,
    allocated_blocks: AtomicU32,
    free_blocks: AtomicU32,
    reclaimable_blocks: AtomicU32,
}

/// Lock-free point-in-time snapshot of a model's paged KV pool blocks.
#[napi(object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LivePoolStats {
    /// Epoch milliseconds when the model thread last observed these pool counters.
    pub at: f64,
    pub block_capacity: u32,
    pub allocated_blocks: u32,
    pub free_blocks: u32,
    pub reclaimable_blocks: u32,
}

impl LivePoolSnapshot {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&self, blocks: BlockTelemetry) {
        if blocks.total_blocks == 0 {
            self.seq.store(0, Ordering::Release);
            return;
        }
        let cur = self.seq.load(Ordering::Relaxed);
        let unchanged = cur >= 2
            && (cur & 1) == 0
            && self.block_capacity.load(Ordering::Relaxed) == blocks.total_blocks
            && self.allocated_blocks.load(Ordering::Relaxed) == blocks.allocated_blocks
            && self.free_blocks.load(Ordering::Relaxed) == blocks.free_blocks
            && self.reclaimable_blocks.load(Ordering::Relaxed) == blocks.reclaimable_blocks;
        if unchanged {
            return;
        }
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        // Transition to an odd generation before mutating any payload atomic.
        let writing = if cur < 2 {
            1
        } else {
            (cur & !1).wrapping_add(1)
        };
        let done = writing.wrapping_add(1).max(2);
        self.seq.store(writing, Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        self.block_capacity
            .store(blocks.total_blocks, Ordering::Relaxed);
        self.allocated_blocks
            .store(blocks.allocated_blocks, Ordering::Relaxed);
        self.free_blocks
            .store(blocks.free_blocks, Ordering::Relaxed);
        self.reclaimable_blocks
            .store(blocks.reclaimable_blocks, Ordering::Relaxed);
        self.observed_at_ms.store(now_ms, Ordering::Relaxed);
        self.seq.store(done, Ordering::Release);
    }

    pub fn read(&self) -> Option<LivePoolStats> {
        for _ in 0..64 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return None;
            }
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let block_capacity = self.block_capacity.load(Ordering::Relaxed);
            let allocated_blocks = self.allocated_blocks.load(Ordering::Relaxed);
            let free_blocks = self.free_blocks.load(Ordering::Relaxed);
            let reclaimable_blocks = self.reclaimable_blocks.load(Ordering::Relaxed);
            let at = self.observed_at_ms.load(Ordering::Relaxed) as f64;
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return Some(LivePoolStats {
                    at,
                    block_capacity,
                    allocated_blocks,
                    free_blocks,
                    reclaimable_blocks,
                });
            }
            std::hint::spin_loop();
        }
        None
    }
}

/// Per-sequence state a family keeps outside the paged pool (recurrent rows,
/// draft snapshots): what it may hold at once and what it holds now.
#[derive(Clone, Copy, Debug)]
pub struct ScheduledStateCapacity {
    pub budget: u64,
    pub held: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScheduledStateFit {
    Fits,
    AfterReclaim,
    Never,
}

/// `outstanding_bytes` is what queued and running turns reserved but their
/// sequences do not hold yet; it counts like held state. A candidate above
/// the whole budget must error, never defer: no reclaim can make room for it.
pub fn scheduled_state_fit(
    capacity: Option<ScheduledStateCapacity>,
    outstanding_bytes: u64,
    candidate_bytes: u64,
) -> ScheduledStateFit {
    let Some(capacity) = capacity else {
        return ScheduledStateFit::Fits;
    };
    if candidate_bytes > capacity.budget {
        ScheduledStateFit::Never
    } else if capacity
        .held
        .saturating_add(outstanding_bytes)
        .saturating_add(candidate_bytes)
        > capacity.budget
    {
        ScheduledStateFit::AfterReclaim
    } else {
        ScheduledStateFit::Fits
    }
}

mod reserve_vis {
    use super::*;

    /// Result of unified-memory reservation after reclaiming idle parked rows.
    #[derive(Debug)]
    pub enum MemoryReserveOutcome {
        Admitted,
        Defer,
        Reject { total_blocks: u32 },
        FallbackExclusive,
    }

    /// Admission-path memory reservation plan: carries [`MemoryReserveOutcome`]
    /// alongside whether admitting the candidate depends on releasing `seq_id`'s
    /// own idle stale KV table at the replacement's commit point (after the final
    /// cancellation and recurrent-activation checks).
    #[derive(Debug)]
    pub struct AdmissionReservePlan {
        pub outcome: MemoryReserveOutcome,
        pub release_own_stale: bool,
        pub reclaimed_state: bool,
    }

    /// Prompt prefix probe inputs used to re-verify `stored_credit` after an
    /// in-loop reclaim evicts a RAM recurrent prefix cell while another active
    /// turn still pins its KV pages (`reclaimable_blocks` unchanged).
    #[derive(Clone, Copy)]
    pub struct PrefixCreditProbe<'a> {
        pub seq_id: SeqId,
        pub tokens: &'a [u32],
        pub cache_salt: u64,
        pub keep_live: u32,
    }

    /// Read-only cached-media readiness check re-evaluated inside reservation
    /// reclamation so a turn whose covering media prefix vanished (or was dropped
    /// by `reclaim_for_scheduled_state`) falls back to the exclusive lane BEFORE
    /// any unrelated idle peer is evicted.
    #[derive(Clone, Copy)]
    pub struct CachedMediaReadyCheck<'a> {
        pub seq_id: SeqId,
        pub tokens: &'a [u32],
        pub reuse_cache: bool,
        pub cache_salt: u64,
        pub contended: bool,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use reserve_vis::{
    AdmissionReservePlan, CachedMediaReadyCheck, MemoryReserveOutcome, PrefixCreditProbe,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use reserve_vis::{
    AdmissionReservePlan, CachedMediaReadyCheck, MemoryReserveOutcome, PrefixCreditProbe,
};

pub struct SchedulerOwnerContext<'a, S> {
    pub owner_sequences: &'a mut HashMap<String, SeqId>,
    pub owner_states: &'a mut HashMap<String, S>,
    pub next_seq_id: &'a mut SeqId,
}

/// Per-lane request for [`HybridSchedulerBackend::propose_scheduled_batch`].
pub struct ScheduledProposalRequest<'a> {
    pub seq_id: SeqId,
    pub anchor: u32,
    pub max_drafts: usize,
    pub params: &'a engine::params::ChatParams,
    pub rng: &'a mut dyn rand::Rng,
    pub confidence: bool,
}

/// Host scheduling metadata for one contiguous verifier slice. Proposed tokens
/// are not visible in committed history until the matching batch commit.
pub struct ScheduledVerifyRow {
    pub seq_id: SeqId,
    pub first_position: u32,
    pub tokens: Vec<u32>,
    pub speculative: bool,
}

pub struct ScheduledVerifyCommit {
    pub seq_id: SeqId,
    pub keep: usize,
}

/// Per-step request for [`HybridSchedulerBackend::try_verify_scheduled_solo_tree`].
pub struct ScheduledSoloTreeVerifyRequest<'a> {
    pub seq_id: SeqId,
    pub anchor: u32,
    pub first_position: u32,
    pub max_nodes: usize,
    pub max_depth: usize,
    pub token_history: &'a [u32],
    pub params: &'a engine::params::ChatParams,
    pub suppressed_open_token: Option<u32>,
    pub stop_tokens: &'a [u32],
    pub rng: &'a mut dyn rand::Rng,
}

/// Per-lane request inside [`HybridSchedulerBackend::try_verify_scheduled_multi_lane_tree`].
pub struct ScheduledMultiLaneTreeLaneRequest<'a> {
    pub seq_id: SeqId,
    pub anchor: u32,
    pub first_position: u32,
    pub max_nodes: usize,
    pub max_depth: usize,
    pub speculative: bool,
    pub token_history: &'a [u32],
    pub params: &'a engine::params::ChatParams,
    pub suppressed_open_token: Option<u32>,
    pub stop_tokens: &'a [u32],
    pub rng: Option<&'a mut dyn rand::Rng>,
}

/// Per-lane commit payload for [`HybridSchedulerBackend::commit_scheduled_multi_lane_verify_tree`].
pub struct ScheduledMultiLaneTreeCommit<'a> {
    pub seq_id: SeqId,
    pub keep_nodes: &'a [usize],
    pub is_contiguous_prefix: bool,
    pub emitted_tokens: &'a [u32],
}

/// Output of [`HybridSchedulerBackend::try_verify_scheduled_solo_tree`].
pub struct ScheduledSoloTreeVerifyResult {
    pub tree: engine::backend::DsparkTreeGreedyResult,
    /// Deferred empty-row error when a non-root child node matched by the last
    /// emitted token returned the `-1` sentinel (`SAMPLED_TREE_NO_DRAW`). Ignored
    /// if post-walk stop/budget/repetition/cancel clamping already ended or cut
    /// the cycle within `tree.emitted_tokens`; otherwise the caller aborts the
    /// open tree cycle and fails the turn with this error.
    pub trailing_empty_row_error: Option<String>,
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub type TestValidateVerifyRowFn =
    Arc<dyn Fn(Option<&PagedKVCacheAdapter>, &ScheduledVerifyRow) -> Result<()> + Send + Sync>;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_VALIDATE_SCHEDULED_VERIFY_ROW: std::cell::RefCell<Option<TestValidateVerifyRowFn>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub struct TestValidateVerifyRowGuard {
    prev: Option<TestValidateVerifyRowFn>,
}

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for TestValidateVerifyRowGuard {
    fn drop(&mut self) {
        TEST_VALIDATE_SCHEDULED_VERIFY_ROW.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn set_test_validate_scheduled_verify_row(
    hook: TestValidateVerifyRowFn,
) -> TestValidateVerifyRowGuard {
    let prev = TEST_VALIDATE_SCHEDULED_VERIFY_ROW.with(|cell| cell.borrow_mut().replace(hook));
    TestValidateVerifyRowGuard { prev }
}

/// What one prefill pass of a unit left.
pub enum ScheduledPrefillPass {
    /// The unit stopped between its layers; its rows are not computed yet.
    Paused,
    /// The unit ran to its end; the logits of its last row, for a family
    /// that gives them.
    Done(Option<MxArray>),
}

/// Family capabilities required by the shared hybrid scheduler lifecycle.
///
/// This mirrors vLLM's scheduler/cache-manager boundary: the engine owns
/// request state and policy, while a model runner supplies cache access and
/// executes the planned prefill/decode work.
/// Result of asking a backend to promote `LayerKVPool -> SsdKvPool` at a
/// clean step boundary before admitting or continuing a scheduled turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduledSsdKvPromotion {
    /// Current `LayerKVPool` can serve the turn; no promotion needed.
    NotNeeded,
    /// Multi-sequence `SsdKvPool` is active (already active or just promoted
    /// preserving all live peers).
    Active,
    /// Promotion is needed, but a peer is currently paused mid-layer in a
    /// resumable prefill chunk; defer until the next step boundary.
    Defer,
}

pub trait HybridSchedulerBackend: PagedBackend + Sized {
    type FamilyCommand: FamilyCommand<Self>;
    type RestoreTicket;
    type OwnerState: Default;
    type StepExecutor<'a>: StepExecutor<ScheduledTurn<Self::PrefixState>, Error = Error>
    where
        Self: 'a;

    const SCHEDULER_NAME: &'static str;
    const CANCEL_PRECEDES_EOS: bool = false;
    const STREAM_EOS_TOKEN: bool = false;

    /// The model's wired residency, held across every drive iteration.
    fn wired_residency(&self) -> Option<Arc<WiredResidency>> {
        None
    }
    /// `seq_id` was admitted; called before the turn's cancel flag and
    /// prefill slices are read, so a backend that changes its
    /// residency per turn does it here. Every opened turn is closed once, on
    /// whichever path finishes or rejects it.
    fn scheduled_turn_opened(&mut self, _seq_id: SeqId) {}
    fn scheduled_turn_closed(&mut self, _seq_id: SeqId) {}
    /// Synchronizes the set of currently active scheduled sequence IDs
    /// (running, waiting, or parked for SSD restore) so family-local auxiliary
    /// KV reclaim (e.g. Inkling2 Group 1 SWA) never evicts an active lane.
    fn set_active_scheduled_seqs(&mut self, _active: &[SeqId]) {}
    /// The family prefills this prompt (`prompt_tokens`, `cached_prefix` of
    /// them cached) in groups of windows: each slice (its
    /// `scheduler_prefill_ends`, else the whole prompt) is one step, the
    /// step's only prefill row, outside the token budget. Read with the ends
    /// at admission, at every re-pin, and for every whole-flagged prefill
    /// when another turn is admitted.
    fn scheduler_whole_prompt_prefill(&self, _prompt_tokens: u32, _cached_prefix: u32) -> bool {
        false
    }
    /// Sequence-aware variant of [`Self::scheduler_whole_prompt_prefill`]:
    /// defaults to delegating to `scheduler_whole_prompt_prefill(prompt_tokens, cached_prefix)`
    /// so backends that do not inspect `seq_id` keep identical behavior.
    fn scheduler_whole_prompt_prefill_for(
        &self,
        _seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> bool {
        self.scheduler_whole_prompt_prefill(prompt_tokens, cached_prefix)
    }

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter>;
    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter>;
    /// Cumulative paged-KV pool-grow timings across every KV pool owned by this
    /// backend (defaults to [`Self::paged_adapter`]; hybrid multi-group backends
    /// override to sum Group 0 + Group 1).
    fn pool_grow_totals(&self) -> Option<crate::profiling::PoolGrowStats> {
        self.paged_adapter()
            .map(PagedKVCacheAdapter::pool_grow_totals)
    }
    /// The family's memory is the governor's ledger: its rows claim what
    /// their steps allocate and its blocked rows are judged as Splash's
    /// (`JudgePolicy::Ledger`).
    fn reclaims_in_order(&self) -> bool {
        false
    }
    /// The family's prefill rows are cut beside a decoding lane (Splash
    /// `Scheduler::planPrefill`); `None` plans the fixed step budget.
    fn measured_prefill_cut(&self) -> Option<MeasuredConfig> {
        None
    }
    /// Target wall (in milliseconds) for each contended prefill pass when
    /// [`Self::measured_prefill_cut`] is enabled. Defaults to [`PREFILL_PASS_MS`].
    fn measured_prefill_pass_ms(&self) -> u32 {
        PREFILL_PASS_MS
    }
    /// Maximum number of prefill lanes planned into one measured step when
    /// [`Self::measured_prefill_cut`] is enabled. Defaults to
    /// [`crate::engine::scheduler::PREFILL_MAX_LANES`] (Splash `planUnit`
    /// joining); families whose serial prefill joiners delay a finishing
    /// leader's first-token decode override this to `1`.
    fn measured_max_prefill_lanes(&self) -> usize {
        crate::engine::scheduler::PREFILL_MAX_LANES
    }
    /// Additional decode share accrued per extra active decoding lane beyond
    /// the first when [`Self::measured_prefill_cut`] is enabled. Defaults to
    /// `0.0` (flat `decode_share`).
    fn measured_decode_share_per_extra_lane(&self) -> f64 {
        0.0
    }
    /// The model's id with the memory governor; 0 when not registered.
    fn memory_model(&self) -> u64 {
        0
    }
    fn sync_state_marks(&mut self) {}
    /// The memory governor the model registered with.
    fn memory_governor(&self) -> Option<&'static Governor> {
        None
    }
    /// The model's units on the ledger's order, in its take order (Splash's
    /// cache walk), none that `kept` restores through; the scheduler adds
    /// the idle owners.
    fn victim_units(&self, _query: &VictimQuery, _kept: &[u32]) -> UnitRuns {
        UnitRuns::default()
    }
    fn take_victim(
        &mut self,
        _query: &VictimQuery,
        _victim: &Victim,
        _kept: &[u32],
    ) -> LedgerTaken {
        LedgerTaken::default()
    }
    /// Called after the scheduler releases an idle owner to reclaim memory.
    fn note_idle_owner_reclaimed(&self) {}
    /// One tick of the model's SSD tier for its states (Splash
    /// `Engine::tick` → `pollTransfers`); true when anything landed.
    fn tick_state_disk(&mut self, _tick: crate::disk_tier::state_disk::Tick) -> bool {
        false
    }
    /// Sets the model's SSD state tier aside with the states it holds, so
    /// no turn reaches either until [`Self::release_state_tier`]; `None`
    /// when the model has no tier.
    fn hold_state_tier(&mut self) -> Option<crate::disk_tier::state_disk::HeldTier> {
        None
    }
    fn release_state_tier(&mut self, _held: crate::disk_tier::state_disk::HeldTier) {}
    /// Holds the growth of every KV pool of the model while `hold`: a
    /// load's warm-up leaves each pool its size.
    fn set_pool_growth_hold(&mut self, hold: bool) {
        if let Some(adapter) = self.paged_adapter_mut() {
            adapter.set_growth_hold(hold);
        }
    }
    /// A load's warm-up prefills its row classes through the draft: the
    /// family's serving turns draft, and a drafting turn's prefill runs its
    /// own kernels.
    fn warmup_classes_draft(&self) -> bool {
        false
    }
    /// The model's own state a load's warm-up must leave as it found it,
    /// past the paged adapter and the DFlash2 states: named rows of reads.
    fn warmup_state_rows(&self) -> Vec<(&'static str, Vec<u64>)> {
        Vec::new()
    }
    /// Runs a stored state's restore copy on `seq_id`'s live GDN cell and
    /// drops the copy; false when the sequence holds no cell.
    fn warm_state_restore(&mut self, _seq_id: SeqId) -> Result<bool> {
        Ok(false)
    }
    /// A GPU command exhausted Metal memory: every cache its writes may
    /// have reached goes (Splash restarts the engine).
    /// The model's accounts on the governor's books.
    fn memory_accounts(&self) -> Option<MemoryAccounts> {
        None
    }
    /// The model's DFlash2 states for the governor's status.
    fn dflash2_state_status(
        &self,
    ) -> Option<crate::engine::governor::governor::DFlash2StateStatus> {
        None
    }
    fn reset_after_gpu_oom(&mut self) -> Result<()> {
        self.reset_caches(ResetScope::Command)
    }
    /// Each planned row's claim of what its step allocates (Splash
    /// `Engine::prepare`); every row is granted unclaimed by default.
    fn claim_step_rows(state: &mut HybridSchedulerState<Self>, plan: &StepPlan) -> StepClaims {
        let _ = state;
        StepClaims::granted(plan)
    }
    fn scheduler_cache_available(&self) -> bool {
        self.paged_adapter().is_some()
    }
    fn scheduler_capacity(&self) -> usize {
        32
    }
    fn scheduler_block_size(&self) -> Result<u32> {
        self.paged_adapter()
            .map(PagedKVCacheAdapter::block_size)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{} cache manager is unavailable",
                    Self::SCHEDULER_NAME
                ))
            })
    }
    fn scheduler_cache_snapshot(&self) -> Result<Option<SchedulerCacheSnapshot>> {
        let Some(adapter) = self.paged_adapter() else {
            return Ok(None);
        };
        let blocks = adapter.block_telemetry().map_err(Error::from_reason)?;
        let bytes_per_block = adapter.bytes_per_block().map_err(Error::from_reason)?;
        Ok(Some(SchedulerCacheSnapshot {
            blocks: BlockTelemetry {
                total_blocks: blocks.total_blocks,
                free_blocks: blocks.free_blocks,
                reclaimable_blocks: blocks.evictable_blocks,
                allocated_blocks: blocks.allocated_blocks,
            },
            max_total_blocks: blocks.max_total_blocks,
            bytes_per_block,
        }))
    }
    fn scheduler_materialized_blocks(&self, seq_id: SeqId) -> u32 {
        self.paged_adapter()
            .and_then(|adapter| adapter.block_table_for(seq_id))
            .map(|table| table.num_blocks() as u32)
            .unwrap_or(0)
    }
    fn scheduler_has_cold_tier(&self) -> bool {
        self.paged_adapter()
            .is_some_and(|adapter| adapter.cold_tier().is_some())
    }
    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        scheduler_long_prefill_tokens()
    }
    /// Every prefill slice end of `seq`'s prompt (`prompt_tokens`,
    /// `cached_prefix` of them cached) when the family fixes them itself:
    /// ascending, past `cached_prefix`, the last at `prompt_tokens`. They
    /// replace the slice grid walked from the cached prefix.
    fn scheduler_prefill_ends(
        &self,
        _seq_id: SeqId,
        _prompt_tokens: u32,
        _cached_prefix: u32,
    ) -> Option<Vec<u32>> {
        None
    }
    /// The turn books its prompt plus one block and grows KV per step; a
    /// blocked step reclaims, then preempts, and a lone blocked row fails.
    /// Otherwise the whole turn is booked at admission.
    fn scheduler_books_on_demand(&self) -> bool {
        false
    }
    /// The window a scheduled turn clamps on when the family's memory plan
    /// sets it. A plan that prices the draft state into its lane answers one
    /// window for both kinds; otherwise `speculative` turns also pay the
    /// draft state they hold. `None` keeps the pool's own window and
    /// `MLX_PAGED_PER_SEQ_CTX`.
    fn planned_turn_window(&self, _speculative: bool) -> Option<u32> {
        None
    }
    /// Whether a backend can route over-physical-RAM turns to an exclusive
    /// SSD-backed KV swap pool.
    fn supports_exclusive_ssd_kv(&self) -> bool {
        false
    }
    /// Whether this backend supports scheduled multi-sequence execution on
    /// `SsdKvPool` without serializing turns behind an exclusive barrier.
    fn supports_scheduled_ssd_kv(&self) -> bool {
        false
    }
    /// Maximum concurrent active lanes allowed while `SsdKvPool` is active,
    /// bounded by `hot_slots_per_layer / (topk + max_write_blocks)` so hot-slot
    /// pinning can never deadlock. `None` imposes no extra cap.
    fn ssd_kv_max_active_lanes(&self) -> Option<usize> {
        None
    }
    /// Promote `LayerKVPool -> SsdKvPool` at a step boundary when a scheduled
    /// turn outgrows physical KV RAM (or `force_promote` is set due to
    /// aggregate capacity pressure), migrating all live peers without eviction.
    fn prepare_scheduled_ssd_kv_for_turn(
        &mut self,
        _seq_id: SeqId,
        _prompt_tokens: usize,
        _explicit_max_new: Option<i32>,
        _force_promote: bool,
    ) -> Result<ScheduledSsdKvPromotion> {
        Ok(ScheduledSsdKvPromotion::NotNeeded)
    }
    /// Whether an SSD-backed KV pool is currently active (or paged restore is
    /// still pending after teardown).
    fn has_active_ssd_kv(&self) -> bool {
        false
    }
    /// Extra live sequence IDs held by the backend's KV store (such as
    /// `SsdKvPool`) when `paged_adapter()` is `None`, so idle-owner eviction
    /// discovers and reclaims every reclaimable sequence.
    fn extra_live_kv_seq_ids(&self) -> Vec<SeqId> {
        Vec::new()
    }
    /// Return the missing scheduler-block count (`missing_slabs * 32`) needed
    /// for `growths` (`(seq_id, target_tokens)`) on an active multi-sequence
    /// `SsdKvPool`, or `0` when inactive or enough free slabs exist.
    fn ensure_scheduled_ssd_slab_room(&mut self, _growths: &[(SeqId, usize)]) -> usize {
        0
    }
    /// Whether `error` represents a recoverable KV capacity / slab-pool refusal
    /// (in addition to `LayerKVPool`'s `is_paged_allocation_blocked` strings).
    fn is_kv_capacity_error(&self, error: &Error) -> bool {
        is_paged_allocation_blocked(&error.reason)
    }
    /// Tear down any poisoned `SsdKvPool` (e.g. latched non-OOM GPU sync fault),
    /// restore a healthy `LayerKVPool`, and queue any affected sibling `SeqId`s
    /// for [`Self::take_invalidated_ssd_kv_seqs`].
    fn recover_poisoned_ssd_kv_if_needed(&mut self) {}
    /// Drain any `SeqId`s whose live KV/recurrent state was invalidated by a
    /// poisoned `SsdKvPool` teardown, failed post-drop SSD promotion, or idle
    /// media eviction before promotion.
    fn take_invalidated_ssd_kv_seqs(&mut self) -> Vec<SeqId> {
        Vec::new()
    }
    /// Whether a newly tokenized turn must fall back to the exclusive barrier
    /// lane so it can run on (or migrate to) the SSD-backed KV pool.
    fn turn_requires_exclusive_ssd_kv(
        &self,
        _seq: SeqId,
        _prompt_tokens: u32,
        _explicit_max_new: Option<i32>,
    ) -> bool {
        false
    }
    /// The scheduled output budget is the rest of the window: a prompt must
    /// leave room for one new token and the budget is `window - prompt`. The
    /// family publishes the same rule to the host
    /// (`Qwen3_5ContextLimits::rest_of_window_output_budget`). Otherwise the
    /// budget is `window - prompt + 1`.
    fn scheduler_output_budget_is_rest_of_window(&self) -> bool {
        false
    }
    fn reset_owner_on_session_start(&self) -> bool {
        false
    }
    /// The exclusive lane keeps the ownerless session in the scheduler's owner
    /// tables under the empty owner id, so the scheduled lane can serve that
    /// same session. Without this, an ownerless turn must stay exclusive: its
    /// session lives outside the tables the scheduled lane reads.
    fn ownerless_session_in_owner_tables(&self) -> bool {
        false
    }
    fn release_scheduled_cache(&mut self, seq_id: SeqId) -> Result<()> {
        let Some(adapter) = self.paged_adapter_mut() else {
            return Ok(());
        };
        if adapter.block_table_for(seq_id).is_some() {
            adapter
                .release_request_for(seq_id)
                .map(|_| ())
                .map_err(Error::from_reason)?;
        }
        Ok(())
    }
    fn preempt_scheduled_cache(
        &mut self,
        seq_id: SeqId,
        cache_salt: u64,
        mode: PreemptionMode,
    ) -> Result<()> {
        let adapter = self.paged_adapter_mut().ok_or_else(|| {
            Error::from_reason(format!(
                "{} cache manager is unavailable during preemption",
                Self::SCHEDULER_NAME
            ))
        })?;
        adapter
            .register_full_blocks_for_reuse_for(
                seq_id,
                &[],
                cache_salt,
                mode == PreemptionMode::Ssd,
            )
            .and_then(|_| adapter.release_request_for(seq_id).map(|_| ()))
            .map_err(Error::from_reason)
    }
    /// Preemption hook receiving the turn's original `prompt_tokens` length so
    /// families can preserve long replies (`>= prompt_replay + 2048`) as
    /// non-disposable ordinary states (Splash 1.7.2 `Engine::vacateLane`).
    fn preempt_scheduled_cache_with_prompt(
        &mut self,
        seq_id: SeqId,
        _prompt_tokens: u32,
        cache_salt: u64,
        mode: PreemptionMode,
    ) -> Result<()> {
        self.preempt_scheduled_cache(seq_id, cache_salt, mode)
    }
    fn max_position_embeddings(&self) -> i32;
    /// Token ids a prompt may hold: `0..token_vocab_size()`.
    fn token_vocab_size(&self) -> u32 {
        self.tokenizer()
            .map_or(1, |tokenizer| tokenizer.vocab_size())
            .max(1)
    }
    fn recurrent_state_bytes(&self) -> u64 {
        0
    }
    /// Entries kept per sequence outside the scheduler: the paged
    /// adapter's request, turn-end and refusal tables, and the family's.
    fn per_sequence_entries(&self) -> usize {
        self.paged_adapter()
            .map_or(0, PagedKVCacheAdapter::per_sequence_entries)
    }
    /// Recurrent states kept between turns: checkpoints, refused rungs and
    /// the last history checkpoint.
    fn retained_state_entries(&self) -> usize {
        0
    }
    /// Sequences holding scheduled speculation state.
    fn scheduled_speculation_owners(&self) -> usize {
        0
    }
    fn scheduled_recurrent_bytes(&self) -> u64 {
        0
    }
    fn has_scheduled_recurrent(&self, _seq_id: SeqId) -> bool {
        false
    }
    fn can_activate_scheduled_recurrent(&self, _seq_id: SeqId) -> bool {
        true
    }
    fn activate_scheduled_recurrent(&mut self, _seq_id: SeqId) -> Result<()> {
        Ok(())
    }
    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()>;
    fn park_active_scheduled_recurrent(&mut self) -> Result<()> {
        Ok(())
    }
    fn release_scheduled_recurrent_for(&mut self, _seq_id: SeqId) {}
    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray>;
    fn supports_scheduled_speculation(&self) -> bool {
        false
    }
    /// Maximum total draft tokens this backend may propose on a speculative
    /// decode step (default: `params.mtp_depth`). Models that extend neural
    /// MTP drafts with bounded zero-cost n-gram copy continuations return a
    /// higher verify-width ceiling while keeping `params.mtp_depth` as the
    /// neural pass count.
    fn scheduled_draft_allowance(&self, params: &engine::params::ChatParams) -> u32 {
        params.mtp_depth as u32
    }
    fn supports_adaptive_scheduled_speculation(&self) -> bool {
        false
    }
    /// Whether adaptive scheduled speculation also supports non-greedy (sampled)
    /// turns (e.g. Inkling-2-Mini's `AdaptiveDraftDepth` EMA), rather than being
    /// limited to greedy-only `ScheduledVerificationBudget` calibration.
    fn supports_sampled_adaptive_scheduled_speculation(&self) -> bool {
        false
    }
    /// Whether a scheduled-eligible speculative chat turn with these resolved
    /// parameters must use the exclusive whole-turn speculative lane instead of
    /// the multi-lane scheduled verifier (e.g. Inkling-2-Mini DFlash2 greedy
    /// verify-tree / SAM turns, which run in the whole-turn stepper).
    fn speculative_turn_requires_exclusive_lane(
        &self,
        _params: &engine::params::ChatParams,
    ) -> bool {
        false
    }
    /// Whether a turn where [`Self::speculative_turn_requires_exclusive_lane`]
    /// returns `true` can safely fall back to the multi-lane scheduled verifier
    /// when concurrent turns are active or pending (e.g. Inkling-2-Mini DFlash2
    /// `Auto` mode falls back under concurrency while `Always` stays exclusive).
    fn speculative_turn_exclusive_allows_concurrent_fallback(
        &self,
        _params: &engine::params::ChatParams,
    ) -> bool {
        false
    }
    /// Whether the target rows of this backend's sampled, unpenalized
    /// speculative lanes come from the device row kernels
    /// ([`engine::dspark_turn::submit_sampled_rows`]).
    fn scheduled_sampled_rows(&self) -> bool {
        false
    }
    fn scheduled_verification_budget(
        &mut self,
    ) -> Option<&mut engine::verification_budget::ScheduledVerificationBudget> {
        None
    }
    fn complete_scheduled_draft_state(&self, _seq_ids: &[SeqId]) -> Result<()> {
        Ok(())
    }
    fn scheduled_draft_state_bytes(&self, _total_tokens: u32) -> u64 {
        0
    }
    /// Draft state a running speculative turn holds at `total_tokens`;
    /// [`Self::scheduled_draft_state_bytes`] also prices what only its
    /// prefill holds.
    fn scheduled_draft_state_held_bytes(&self, total_tokens: u32) -> u64 {
        self.scheduled_draft_state_bytes(total_tokens)
    }
    /// Draft state a speculative lane allocates whole at its first verify
    /// (its second GDN cell and pending tape): its admission's reservation
    /// of these bytes is held until that verify's step ran. 0 when a turn's
    /// draft state grows with its tokens, claimed step by step.
    fn scheduled_lane_state_bytes(&self) -> u64 {
        0
    }
    /// A family whose recurrent rows and draft snapshots live outside the
    /// paged pool budgets them here and charges nothing to the pool through
    /// `recurrent_state_bytes` / `scheduled_draft_state_bytes`.
    fn scheduled_state_capacity(&self) -> Option<ScheduledStateCapacity> {
        None
    }
    /// Off-pool state budget if the paged KV pool were sized to `total_blocks`.
    /// Families whose dynamic state budget accounts for KV pool size (and
    /// below-ceiling growth-copy headroom) override this using their exact
    /// budget formula.
    fn scheduled_state_budget_at_pool_blocks(&self, _total_blocks: u32) -> Option<u64> {
        self.scheduled_state_capacity().map(|cap| cap.budget)
    }
    /// Give back memory the state budget is charged for (free pool extents)
    /// toward `shortfall` bytes; true when anything was freed.
    fn reclaim_for_scheduled_state(&mut self, _shortfall: u64) -> bool {
        false
    }
    /// Off-pool state this turn adds beside what the family already holds.
    fn scheduled_state_candidate_bytes(
        &self,
        _seq_id: SeqId,
        _total_tokens: u32,
        _speculative: bool,
    ) -> u64 {
        0
    }
    /// Off-pool state this turn adds beside what the family already holds,
    /// classified from the incoming turn's media plan (`turn_has_media`) rather
    /// than whatever idle row `seq_id` previously held.
    fn scheduled_state_candidate_bytes_with_media(
        &self,
        seq_id: SeqId,
        requested_tokens: u32,
        speculative: bool,
        turn_has_media: bool,
    ) -> u64 {
        let _ = turn_has_media;
        self.scheduled_state_candidate_bytes(seq_id, requested_tokens, speculative)
    }
    /// Off-pool state `seq_id` holds now; a live turn's reservation is charged
    /// only beyond this.
    fn scheduled_state_held_bytes(&self, _seq_id: SeqId) -> u64 {
        0
    }
    /// The rows of `tokens` a scheduled start that reuses the cache resumes
    /// at from a stored state, read only. It ranks the start for admission
    /// and nothing else: what the start books is unchanged.
    fn scheduled_prefix_probe(&self, _tokens: &[u32], _cache_salt: u64) -> u32 {
        0
    }
    /// Per-sequence variant of [`Self::scheduled_prefix_probe`] so backends
    /// supporting scheduled cached-media turns can probe media-keyed prefixes
    /// using per-sequence media specs.
    fn scheduled_prefix_probe_for(&self, _seq_id: SeqId, tokens: &[u32], cache_salt: u64) -> u32 {
        self.scheduled_prefix_probe(tokens, cache_salt)
    }
    /// Variant of [`Self::scheduled_prefix_probe_for`] that also passes the
    /// live `tokens_identity` guard paired with `tokens` so backends can safely
    /// memoize the prompt block-hash chain across admission probe and
    /// `prime_prefix_state` without cloning `tokens` or risking ABA staleness.
    fn scheduled_prefix_probe_with_identity(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        _tokens_identity: Option<&Arc<()>>,
        cache_salt: u64,
    ) -> u32 {
        self.scheduled_prefix_probe_for(seq_id, tokens, cache_salt)
    }
    /// Unchanged between two reads only when
    /// [`Self::scheduled_prefix_probe`]'s answers are.
    fn scheduled_prefix_probe_generation(&self) -> u64 {
        0
    }
    /// Whether this backend can admit follow-up turns carrying cached images
    /// onto the shared multi-lane scheduled path when a covering media prefix
    /// already exists (skipping ViT and the exclusive barrier).
    fn supports_scheduled_cached_media(&self) -> bool {
        false
    }
    /// O(1) pre-check before hashing queued image payloads: returns
    /// `Some(limits)` only when a live media row or RAM-resident media prefix
    /// exists that could plausibly match this command (and the command is not
    /// a continuation attaching new images). Returns `None` to reject
    /// immediately with zero image hashing.
    fn cached_media_digest_limit(
        &self,
        _owner_seq: Option<SeqId>,
        _is_continue: bool,
        _last_message_has_images: bool,
        _cache_salt: u64,
    ) -> Option<CachedMediaDigestLimits> {
        None
    }
    /// Whether `seq_id`'s live paged KV row is compatible with a scheduled
    /// media turn's `tokens` and `cache_salt` (matching salt, ordered media
    /// digests, covering `last_image_end`, and strict extension). Returns
    /// `false` when the live row cannot be reused so `keep_live` stays `0`
    /// and stale-owner projection can release the incompatible table.
    fn live_media_prefix_compatible(
        &self,
        _seq_id: SeqId,
        _tokens: &[u32],
        _cache_salt: u64,
    ) -> bool {
        true
    }
    /// Fast non-mutating pre-check used at barrier routing time against
    /// pre-hashed `image_digests` (computed at most once per queued command):
    /// returns `true` only when `image_digests` plausibly match a live media
    /// row or RAM-resident media prefix (or partial RAM prefix + cached vision
    /// features) so cold images skip `prepare_chat` immediately and take the
    /// exclusive barrier (reporting `slot_reason = Some("exclusive")` even when
    /// all scheduled lanes are full).
    fn may_admit_cached_media(
        &self,
        _owner_seq: Option<SeqId>,
        _is_continue: bool,
        _cache_salt: u64,
        _image_digests: &[crate::engine::cache::ImageCacheDigest],
    ) -> bool {
        false
    }
    /// Header-only media planning + covering-prefix probe during `prepare_chat`.
    /// Returns `Ok(true)` after rewriting `admitted` to expanded tokens with
    /// empty `images` and `context_media = IMAGES` on a covering hit, or
    /// `Ok(false)` to fall back cleanly to the exclusive barrier.
    fn try_prepare_cached_media_turn(
        &mut self,
        _seq_id: SeqId,
        _admitted: &mut engine::session::AdmittedPagedTurn,
        _streaming: bool,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Whether a running scheduled sequence may be preempted and replayed from
    /// scratch. Cached-media lanes return `false` because raw image payloads
    /// are dropped after admission.
    fn seq_preemptible(&self, _seq_id: SeqId) -> bool {
        true
    }
    /// Clear any per-sequence scheduled cached-media metadata on rejection,
    /// fallback, cancellation, or completion cleanup.
    fn clear_scheduled_media_spec(&mut self, _seq_id: SeqId) {}
    /// Return false when this prefix cannot seed complete draft state. The
    /// request keeps its paged target cache and continues as scheduled AR.
    fn begin_scheduled_speculation(&mut self, _seq_id: SeqId, _position: u32) -> Result<bool> {
        Err(Error::from_reason("scheduled speculation is unavailable"))
    }
    fn reserve_scheduled_speculation(&mut self, _seq_id: SeqId, _queries: usize) -> Result<bool> {
        Ok(false)
    }
    fn propose_scheduled(
        &mut self,
        _seq_id: SeqId,
        _anchor: u32,
        _max_drafts: usize,
        _params: &engine::params::ChatParams,
        _rng: &mut dyn rand::Rng,
        _confidence: bool,
    ) -> Result<engine::backend::DsparkProposal> {
        Err(Error::from_reason("scheduled proposals are unavailable"))
    }
    /// Batched multi-lane draft proposal across a scheduled speculative wave.
    /// Defaults to invoking [`Self::propose_scheduled`] per request.
    fn propose_scheduled_batch(
        &mut self,
        requests: &mut [ScheduledProposalRequest<'_>],
    ) -> Vec<Result<engine::backend::DsparkProposal>> {
        requests
            .iter_mut()
            .map(|req| {
                self.propose_scheduled(
                    req.seq_id,
                    req.anchor,
                    req.max_drafts,
                    req.params,
                    req.rng,
                    req.confidence,
                )
            })
            .collect()
    }
    /// Restore any pre-proposal draft ring handles mutated by a failed batched
    /// proposal before retrying `seq_id` solo via [`Self::propose_scheduled`].
    fn restore_scheduled_draft_handles(&mut self, _seq_id: SeqId) {}
    /// Notify the backend that batched GPU evaluation of device-resident
    /// scheduled draft proposals succeeded cleanly.
    fn finish_scheduled_propose_eval(&mut self) {}
    /// Notify the backend that batched GPU evaluation of scheduled draft
    /// proposals failed so any pending proposal timer is cleared.
    fn abort_scheduled_propose_eval(&mut self) {}
    /// Pre-validate a single row before submitting a packed speculative verify
    /// wave so one lane's frontier or draft-owner mismatch fails only that
    /// lane instead of aborting healthy peers in the same wave.
    fn validate_scheduled_verify_row(&mut self, _row: &ScheduledVerifyRow) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(hook) = TEST_VALIDATE_SCHEDULED_VERIFY_ROW.with(|cell| cell.borrow().clone()) {
            return hook(self.paged_adapter(), _row);
        }
        Ok(())
    }
    fn run_scheduled_verify(&mut self, _rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        Err(Error::from_reason("scheduled verification is unavailable"))
    }
    /// Whether [`Self::run_scheduled_verify_device`] can consume device-resident
    /// draft token IDs (`[L]` Int32 per speculative lane) without a pre-verify
    /// GPU→CPU draft sync, booking placeholder KV records that
    /// [`Self::patch_scheduled_verify_tokens`] overwrites after the single verify sync.
    fn supports_device_scheduled_verify(&self) -> bool {
        false
    }
    /// Whether [`Self::run_scheduled_decode_greedy`] can run a pure-greedy
    /// decode wave directly into `[batch]` Int32 argmax token IDs without
    /// materializing `[batch, 1, vocab]` logits.
    fn supports_greedy_scheduled_decode(&self) -> bool {
        false
    }
    /// Execute a pure-greedy batched decode wave returning `[batch]` Int32
    /// argmax token IDs directly.
    fn run_scheduled_decode_greedy(&mut self, _rows: &[(SeqId, u32)]) -> Result<MxArray> {
        Err(Error::from_reason("scheduled greedy decode is unavailable"))
    }
    /// Whether [`Self::run_scheduled_verify_device`] supports `greedy_argmax = true`,
    /// returning `[total_rows]` Int32 argmax token IDs directly instead of full
    /// `[total_rows, vocab]` logits.
    fn supports_greedy_scheduled_verify(&self) -> bool {
        false
    }
    /// Execute a packed verify wave, optionally consuming per-lane device-resident
    /// draft IDs (`device_draft_ids[i]`: `Some(&[L_i] Int32)` for device lanes whose
    /// `rows[i].tokens` carry `[anchor, 0, ...]` placeholders of length `1 + L_i`, or
    /// `None` for host-token rows) and optionally returning `[total_rows]` Int32 argmax
    /// IDs directly when `greedy_argmax` is `true`.
    fn run_scheduled_verify_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        _device_draft_ids: &[Option<&MxArray>],
        _greedy_argmax: bool,
    ) -> Result<MxArray> {
        self.run_scheduled_verify(rows)
    }
    /// Patch the trailing placeholder verify token records of `seq_id` with real
    /// host token IDs (`[anchor, draft_0, ...]`) after the single verify sync and
    /// before [`Self::commit_scheduled_verify`].
    fn patch_scheduled_verify_tokens(&mut self, _seq_id: SeqId, _tokens: &[u32]) -> Result<()> {
        Ok(())
    }
    fn commit_scheduled_verify(
        &mut self,
        _rows: &[ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        Err(Error::from_reason(
            "scheduled verification commit is unavailable",
        ))
    }
    /// Whether `seq` still owns an active scheduled draft context after
    /// [`Self::commit_scheduled_verify`]. Backends that invalidate draft state
    /// while preserving an already-committed target KV turn return `false` so
    /// the scheduler clears speculation on that lane and finishes it
    /// autoregressively from its committed frontier.
    fn has_scheduled_draft_owner(&self, _seq: SeqId) -> bool {
        true
    }
    /// Record that the in-flight scheduled verify wave failed GPU readback /
    /// completion before [`Self::commit_scheduled_verify`] runs so backends
    /// that mutated recurrent state in-place can quarantine affected lanes
    /// before rolling back KV pages.
    fn note_scheduled_verify_failed(&mut self, _seq_ids: &[SeqId], _reason: &str) {}
    /// Maximum nodes one solo verify-tree step may verify (defaults to `16`;
    /// Qwen4 CUDA Chain-32 overrides to `32`).
    fn solo_tree_max_nodes(&self) -> usize {
        16
    }
    /// Attempt a single-cycle solo verify-tree step (up to `max_nodes <= solo_tree_max_nodes()`)
    /// when only one speculative decode row is active in the current scheduler step.
    ///
    /// Returning `Ok(None)` falls back seamlessly to the existing 1D speculative wave
    /// without consuming `req.rng` or mutating KV/ShortConv state.
    fn try_verify_scheduled_solo_tree(
        &mut self,
        _req: ScheduledSoloTreeVerifyRequest<'_>,
    ) -> Result<Option<ScheduledSoloTreeVerifyResult>> {
        Ok(None)
    }
    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree`].
    fn commit_scheduled_solo_verify_tree(
        &mut self,
        _seq_id: SeqId,
        _keep_nodes: &[usize],
        _is_contiguous_prefix: bool,
        _emitted_tokens: &[u32],
    ) -> Result<()> {
        Err(Error::from_reason(
            "scheduled solo verify tree is unavailable",
        ))
    }
    /// Commit the clamped accepted path from [`Self::try_verify_scheduled_solo_tree`],
    /// informing the backend whether another speculative tree cycle will follow
    /// (`false` on terminal EOS / stop / cancel / token-budget waves or final
    /// 1-token AR steps so backends skip speculative next-cycle DecodeAhead).
    fn commit_scheduled_solo_verify_tree_with_continue(
        &mut self,
        seq_id: SeqId,
        keep_nodes: &[usize],
        is_contiguous_prefix: bool,
        emitted_tokens: &[u32],
        _will_continue: bool,
    ) -> Result<()> {
        self.commit_scheduled_solo_verify_tree(
            seq_id,
            keep_nodes,
            is_contiguous_prefix,
            emitted_tokens,
        )
    }
    /// Abort and retract an uncommitted solo verify-tree cycle opened by
    /// [`Self::try_verify_scheduled_solo_tree`].
    fn abort_scheduled_solo_verify_tree(&mut self, _seq_id: SeqId) {}
    /// Attempt a multi-lane verify-tree step across concurrent speculative
    /// and/or AR lanes in ONE batched forward pass and ONE GPU acceptance sync.
    /// The scheduler gathers `L` in `2..=cap` (see
    /// [`Self::multi_lane_tree_max_lanes`]) with `total_rows <= 32`; a backend
    /// may still reject a wave it cannot serve and the coordinator falls back
    /// to the 1D wave.
    ///
    /// Returning `Ok(None)` falls back seamlessly to the existing 1D speculative
    /// wave without consuming any lane's RNG or mutating KV/GDN state.
    /// Per-lane walk errors (such as an empty sampled root row) are returned in
    /// that lane's `Err` slot after rolling back only that lane, while whole-wave
    /// `Err` is reserved for shared forward / GPU evaluation failures.
    fn try_verify_scheduled_multi_lane_tree(
        &mut self,
        _lanes: &mut [ScheduledMultiLaneTreeLaneRequest<'_>],
    ) -> Result<Option<Vec<Result<ScheduledSoloTreeVerifyResult>>>> {
        Ok(None)
    }
    /// Most lanes one multi-lane verify-tree wave may gather for this backend.
    ///
    /// Defaults to `4`; a family whose kernels are validated for wider waves
    /// overrides it (Qwen4 Metal serves `8`). The scheduler still enforces
    /// `total_rows <= 32` and falls back to the 1D wave when the backend
    /// declines a specific lane set.
    fn multi_lane_tree_max_lanes(&self) -> usize {
        4
    }
    /// Commit the clamped accepted paths from
    /// [`Self::try_verify_scheduled_multi_lane_tree`].
    fn commit_scheduled_multi_lane_verify_tree(
        &mut self,
        _commits: &[ScheduledMultiLaneTreeCommit<'_>],
    ) -> Result<Vec<Result<()>>> {
        Err(Error::from_reason(
            "scheduled multi-lane verify tree is unavailable",
        ))
    }
    /// Commit the clamped accepted paths from
    /// [`Self::try_verify_scheduled_multi_lane_tree`], passing per-lane
    /// `will_continue` flags (parallel to `commits`; `false` on terminal EOS /
    /// stop / cancel / token-budget lanes or final 1-token AR lanes so backends
    /// omit them from speculative next-cycle DecodeAhead).
    fn commit_scheduled_multi_lane_verify_tree_with_continue(
        &mut self,
        commits: &[ScheduledMultiLaneTreeCommit<'_>],
        _will_continue: &[bool],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_multi_lane_verify_tree(commits)
    }
    /// Abort and retract uncommitted multi-lane verify-tree cycles for `seq_ids`.
    fn abort_scheduled_multi_lane_verify_tree(&mut self, _seq_ids: &[SeqId]) {}
    fn release_scheduled_speculation(&mut self, _seq_id: SeqId) {}

    fn replace_cached_token_history(&mut self, history: Vec<u32>);
    fn owner_tokens(state: &Self::OwnerState) -> &[u32];
    fn install_owner_state(&mut self, seq_id: SeqId, state: &Self::OwnerState) {
        let _ = seq_id;
        self.replace_cached_token_history(Self::owner_tokens(state).to_vec());
    }
    fn capture_owner_state(&mut self, seq_id: SeqId) -> Self::OwnerState;
    fn release_owner_resources(
        &mut self,
        seq_id: Option<SeqId>,
        _state: Option<&Self::OwnerState>,
    ) -> Result<()> {
        if let Some(seq_id) = seq_id {
            self.release_scheduled_cache(seq_id)?;
            self.release_scheduled_recurrent_for(seq_id);
        }
        Ok(())
    }
    fn build_scheduled_prefix(
        &self,
        base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        full_tokens: Vec<u32>,
        first_chunk: bool,
    ) -> Self::PrefixState;
    fn run_scheduled_prefill_slice(
        &mut self,
        _seq_id: SeqId,
        source: &[u32],
        base: &Self::PrefixState,
        start: usize,
        end: usize,
        generation_stream: Stream,
        first_chunk: bool,
    ) -> Result<Option<MxArray>> {
        let prefix = self.build_scheduled_prefix(
            base,
            start,
            end.saturating_sub(start),
            source.to_vec(),
            first_chunk,
        );
        self.paged_prefill(&source[start..end], &prefix, generation_stream)
            .map(Some)
    }
    /// Whether [`Self::run_scheduled_prefill_pass`] / [`Self::run_scheduled_prefill_slice`]
    /// already synchronizes the GPU stream and clears the MLX cache before returning a
    /// completed prefill slice (e.g. `qwen3_5`'s `paged_forward.rs`). Backends that return
    /// `true` skip the duplicate `synchronize_and_clear_cache_checked` in the scheduler loop.
    fn prefill_slice_already_synchronized(&self) -> bool {
        false
    }
    /// Called when the scheduler's post-slice GPU completion check fails on
    /// `stream`, so backends can invalidate any unverified async state (such as
    /// detached `Device` draft snapshots) submitted on `stream` before turn
    /// cleanup or SSD packing runs.
    fn on_scheduled_prefill_sync_failed(&mut self, _stream: Stream) {}
    /// Whether `seq_id`'s contended prefill units run in passes of a few
    /// layers (Splash `PassCommand`), decode steps between them.
    fn prefill_runs_in_passes(&self, _seq_id: SeqId) -> bool {
        false
    }
    /// The rows of `seq_id`'s paused unit its passes ran, by layers done.
    fn prefill_rows_done(&self, _seq_id: SeqId) -> Option<u32> {
        None
    }
    /// One pass of the prefill unit `[start, end)`, within `budget_ms`; to
    /// the unit's end without one. A family without passes runs the slice.
    #[allow(clippy::too_many_arguments)]
    fn run_scheduled_prefill_pass(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        base: &Self::PrefixState,
        start: usize,
        end: usize,
        generation_stream: Stream,
        first_chunk: bool,
        _budget_ms: Option<f64>,
    ) -> Result<ScheduledPrefillPass> {
        self.run_scheduled_prefill_slice(
            seq_id,
            source,
            base,
            start,
            end,
            generation_stream,
            first_chunk,
        )
        .map(ScheduledPrefillPass::Done)
    }
    /// Host I/O wait (e.g. offloaded PLE `pread` + decode/upload, in µs)
    /// incurred during the most recent prefill pass/slice, drained once per
    /// executed prefill row so the scheduler can exclude non-GPU host wait
    /// from `decode_debt_ms` while keeping true wall time for histograms.
    fn take_last_prefill_host_io_wait_micros(&mut self) -> u64 {
        0
    }
    /// Speculatively arm host async PLE decode for `source[start..end]` BEFORE
    /// this step's decode wave executes so SSD I/O + NEON decode overlaps with
    /// the ~15–40 ms GPU decode wave. Default no-op.
    fn prearm_scheduled_prefill_ple(
        &mut self,
        _seq_id: SeqId,
        _source: &[u32],
        _start: usize,
        _end: usize,
    ) {
    }
    /// Called after the sampled GPU values have materialized, before host
    /// result handling. Forced tokens and failed samples do not qualify.
    fn observe_scheduled_decode_batch(&mut self, _completed: bool) {}

    fn finish_scheduled_decode_batch(&mut self, _rows: &[(SeqId, u32)]) -> Result<()> {
        Ok(())
    }
    fn prepare_scheduled_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        _owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        self.activate_paged_seq(seq_id)?;
        self.prime_prefix_state(tokens, reuse_cache, block_size as usize, &[], cache_salt)
            .map(ScheduledPrefixAdmission::Ready)
    }
    /// A preempted turn's prefix replay: delegates to
    /// [`Self::prepare_scheduled_prefix`] by default. Families that distinguish
    /// preemption replays from fresh shared-prefix hits override this.
    fn prepare_preemption_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        self.prepare_scheduled_prefix(
            seq_id,
            tokens,
            owner_history,
            reuse_cache,
            cache_salt,
            block_size,
        )
    }
    /// A start's prefix while other turns are admitted on the model: a
    /// family that restores beside them without holding the model thread
    /// parks the turn here. A lone start takes
    /// [`Self::prepare_scheduled_prefix`].
    fn prepare_contended_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        self.prepare_scheduled_prefix(
            seq_id,
            tokens,
            owner_history,
            reuse_cache,
            cache_salt,
            block_size,
        )
    }
    /// Whether admitting `tokens` under contention is expected to park an
    /// asynchronous background cold-tier restore (rather than running
    /// synchronous prefix/state preparation on the model thread).
    ///
    /// Used by `admission_waits` to overlap background SSD reads with a peer's
    /// held layer-sliced prefill pass without ever stalling active lanes on
    /// synchronous disk I/O.
    fn will_park_async_cold_restore(
        &self,
        _seq_id: SeqId,
        _tokens: &[u32],
        _reuse_cache: bool,
        _cache_salt: u64,
    ) -> bool {
        false
    }
    /// Read-only pre-admission check for a turn carrying scheduled
    /// cached-media fallback metadata: returns `false` if the covering media
    /// prefix is no longer available under the current contention state so
    /// admission can fall back to the exclusive lane BEFORE evicting unrelated
    /// idle peers or releasing stale tables.
    fn cached_media_prefix_ready(
        &self,
        _seq_id: SeqId,
        _tokens: &[u32],
        _reuse_cache: bool,
        _cache_salt: u64,
        _contended: bool,
    ) -> bool {
        true
    }
    /// Prefix preparation for a turn carrying scheduled cached-media fallback
    /// metadata. Returns [`CachedMediaPrefixOutcome::FallbackExclusive`] if the
    /// covering media prefix vanished before admission commit so the scheduler
    /// can re-enqueue the original command onto the exclusive lane with zero
    /// error or state corruption.
    #[allow(clippy::too_many_arguments)]
    fn prepare_cached_media_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        block_size: u32,
        contended: bool,
    ) -> Result<CachedMediaPrefixOutcome<Self::PrefixState, Self::RestoreTicket>> {
        let admission = if contended {
            self.prepare_contended_prefix(
                seq_id,
                tokens,
                owner_history,
                reuse_cache,
                cache_salt,
                block_size,
            )?
        } else {
            self.prepare_scheduled_prefix(
                seq_id,
                tokens,
                owner_history,
                reuse_cache,
                cache_salt,
                block_size,
            )?
        };
        Ok(CachedMediaPrefixOutcome::Admission(admission))
    }
    /// One poll of a parked restore; `uploads` is the pass's upload budget,
    /// shared by every restore the pass polls. `prompt_tokens` is the turn's
    /// active prefill/replay token sequence (`preemption_replay.tokens` when
    /// `is_preemption_replay` is true, else the original prompt).
    fn poll_scheduled_restore(
        &mut self,
        _seq_id: SeqId,
        _restore: &mut Self::RestoreTicket,
        _uploads: &mut RestoreUploadBudget,
        _prompt_tokens: &[u32],
        _owner_history: &[u32],
        _is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Self::PrefixState>>> {
        Ok(None)
    }
    /// The restore's data is in place and its turn lands through
    /// [`Self::land_scheduled_restore`], in the turn's own context.
    fn scheduled_restore_lands(_restore: &Self::RestoreTicket) -> bool {
        false
    }
    /// The landing of a restore whose data is in place, run with the
    /// turn's sequence active and its admission context installed;
    /// `Ok(None)` leaves it parked. `prompt_tokens` is the turn's active
    /// prefill/replay token sequence (`preemption_replay.tokens` when
    /// `is_preemption_replay` is true, else the original prompt).
    fn land_scheduled_restore(
        &mut self,
        _seq_id: SeqId,
        _restore: &mut Self::RestoreTicket,
        _prompt_tokens: &[u32],
        _owner_history: &[u32],
        _is_preemption_replay: bool,
    ) -> Result<Option<ScheduledRestoreResult<Self::PrefixState>>> {
        Err(Error::from_reason(format!(
            "{} has no restore landing",
            Self::SCHEDULER_NAME
        )))
    }
    fn restore_reserved_blocks(_restore: &Self::RestoreTicket) -> u32 {
        0
    }
    fn extra_prefill_breaks(&self, _prompt_tokens: u32, _cached_prefix: u32) -> Vec<u32> {
        Vec::new()
    }
    /// Install raw structural prefix breakpoint offsets for `seq_id` prior to
    /// prefix preparation so family-specific break/capture logic can align and
    /// preserve them. Default no-op.
    fn set_seq_prefix_breakpoints(
        &mut self,
        _seq_id: SeqId,
        _prompt_tokens: u32,
        _breakpoints: &[u32],
    ) {
    }
    /// Per-sequence extra prefill breaks strictly inside
    /// `(cached_prefix, prompt_tokens)`. Default delegates to
    /// [`Self::extra_prefill_breaks`].
    fn extra_prefill_breaks_for(
        &self,
        _seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Vec<u32> {
        self.extra_prefill_breaks(prompt_tokens, cached_prefix)
    }
    /// Minimum uncached shared-prefix length (tokens) for opt-in concurrent
    /// cold-prefix coalescing. `None` disables coalescing for this family.
    fn prefix_coalesce_min_tokens(&self) -> Option<u32> {
        None
    }
    /// Whether `seq_id` is eligible to lead concurrent cold-prefix coalescing
    /// (e.g. cache reuse enabled and no multimodal image lineage).
    fn can_lead_prefix_coalesce(&self, _seq_id: SeqId) -> bool {
        false
    }
    /// Register a block-aligned shared-prefix capture boundary on an active
    /// leader sequence so its prefill publishes a durable `Ordinary + is_head`
    /// state anchor at `boundary`. Returns `true` iff the leader will capture
    /// and publish `boundary` as a durable head anchor.
    fn register_shared_prefill_break(&mut self, _leader_seq: SeqId, _boundary: u32) -> bool {
        false
    }
    /// Unregister a dynamic shared-prefix capture boundary previously registered
    /// by [`Self::register_shared_prefill_break`] when no held follower still
    /// waits on it. Implementations must leave the leader's own static
    /// structural breakpoints intact. Default no-op.
    fn unregister_shared_prefill_break(&mut self, _leader_seq: SeqId, _boundary: u32) {}
    fn profiler_prefill_tokens(&self, prefix: &Self::PrefixState, _prompt_tokens: u32) -> u32 {
        prefix.suffix_len() as u32
    }
    fn step_executor(&mut self) -> Self::StepExecutor<'_>;
    /// Default chat barrier behavior. Override only when an exclusive turn
    /// must install or reconcile family-specific owner state.
    fn execute_chat_barrier(
        &mut self,
        command: ChatCmd,
        _owners: SchedulerOwnerContext<'_, Self::OwnerState>,
    ) {
        handle_chat_cmd(self, command);
    }

    fn execute_barrier(
        &mut self,
        command: ModelCommand<Self::FamilyCommand>,
        owners: SchedulerOwnerContext<'_, Self::OwnerState>,
    ) {
        match command {
            ModelCommand::Chat(chat) => self.execute_chat_barrier(*chat, owners),
            ModelCommand::PrerenderedChat { cmd, prerendered } => {
                let _scope = crate::engine::cmd::BarrierPrerenderScope::enter(prerendered);
                self.execute_chat_barrier(*cmd, owners);
            }
            other => handle_model_command(self, other),
        }
    }
}

/// Extract the [`ChatConfig`] carried by a chat turn command, or `None` for
/// cache-management commands (`ResetCaches`, `ReleaseCacheOwner`).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn chat_cmd_config(command: &ChatCmd) -> Option<&ChatConfig> {
    chat_cmd_config_impl(command)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn chat_cmd_config(command: &ChatCmd) -> Option<&ChatConfig> {
    chat_cmd_config_impl(command)
}

fn chat_cmd_config_impl(command: &ChatCmd) -> Option<&ChatConfig> {
    match command {
        ChatCmd::SessionStart { config, .. }
        | ChatCmd::SessionContinue { config, .. }
        | ChatCmd::SessionContinueTool { config, .. }
        | ChatCmd::StreamSessionStart { config, .. }
        | ChatCmd::StreamSessionContinue { config, .. }
        | ChatCmd::StreamSessionContinueTool { config, .. } => Some(config),
        ChatCmd::ResetCaches { .. } | ChatCmd::ReleaseCacheOwner { .. } => None,
    }
}

/// Extract a non-empty `cache_owner_id` from a chat turn command.
pub(crate) fn chat_cmd_owner_id(command: &ChatCmd) -> Option<&str> {
    chat_cmd_config(command)
        .and_then(|config| config.cache_owner_id.as_deref())
        .filter(|id| !id.is_empty())
}

/// Whether `command` starts a fresh chat session (sync or streaming).
pub(crate) fn chat_cmd_is_session_start(command: &ChatCmd) -> bool {
    matches!(
        command,
        ChatCmd::SessionStart { .. } | ChatCmd::StreamSessionStart { .. }
    )
}

/// Send an error reply for any [`ChatCmd`] variant, honoring cancellation via
/// [`ScheduledReply::send_error`] for chat turn commands.
pub(crate) fn chat_cmd_send_error(command: ChatCmd, error: Error) {
    match command {
        ChatCmd::SessionStart {
            reply, cancelled, ..
        }
        | ChatCmd::SessionContinue {
            reply, cancelled, ..
        }
        | ChatCmd::SessionContinueTool {
            reply, cancelled, ..
        } => ScheduledReply::Sync(reply).send_error(error, cancelled.as_ref()),
        ChatCmd::StreamSessionStart {
            stream_tx,
            cancelled,
            ..
        }
        | ChatCmd::StreamSessionContinue {
            stream_tx,
            cancelled,
            ..
        }
        | ChatCmd::StreamSessionContinueTool {
            stream_tx,
            cancelled,
            ..
        } => ScheduledReply::Stream(stream_tx).send_error(error, cancelled.as_ref()),
        ChatCmd::ResetCaches { reply } => {
            let _ = reply.send(Err(error));
        }
        ChatCmd::ReleaseCacheOwner { reply, .. } => {
            let _ = reply.send(Err(error));
        }
    }
}

/// Fail any queued [`ModelCommand`] with `reason` when the scheduler stops
/// fatally so waiting sync and streaming callers never hang.
fn fail_model_command<C>(command: ModelCommand<C>, reason: &str) {
    match command {
        ModelCommand::Chat(chat) | ModelCommand::PrerenderedChat { cmd: chat, .. } => {
            chat_cmd_send_error(*chat, Error::from_reason(reason.to_string()));
        }
        ModelCommand::SchedulerStats { reply } => {
            let _ = reply.send(Err(Error::from_reason(reason.to_string())));
        }
        ModelCommand::MemoryControl | ModelCommand::Family(_) => {}
    }
}

/// Look up or allocate a [`SeqId`] for `owner_id` in `owners.owner_sequences`.
pub(crate) fn get_or_alloc_owner_seq<S>(
    owners: &mut SchedulerOwnerContext<'_, S>,
    owner_id: &str,
) -> SeqId {
    if let Some(&seq_id) = owners.owner_sequences.get(owner_id) {
        return seq_id;
    }
    let seq_id = *owners.next_seq_id;
    *owners.next_seq_id = owners.next_seq_id.saturating_add(1);
    owners.owner_sequences.insert(owner_id.to_owned(), seq_id);
    seq_id
}

mod dual_lane_vis {
    use super::*;

    /// Shared contract for dual-lane (flat vs. paged) `execute_chat_barrier`
    /// routers (Gemma4, Muse-Glimmer, Inkling2).
    pub trait DualLaneChatBarrier: HybridSchedulerBackend {
        /// Error message when a continuation attempts to switch a live owner
        /// between flat and paged cache layouts, or `None` if the backend cannot
        /// switch lanes dynamically.
        const LAYOUT_CONFLICT_ERROR: Option<&'static str> = None;

        /// Prepare backend state before running a `ChatCmd::ResetCaches` barrier.
        fn prepare_reset_barrier(&mut self);

        /// Whether `command` runs on the flat-cache lane rather than the paged lane.
        fn command_uses_flat_lane(&self, command: &ChatCmd) -> bool;

        /// Prepare backend state before running an ownerless barrier command.
        fn prepare_ownerless_barrier(&mut self, flat_lane: bool);

        /// Optional cleanup after an ownerless barrier command completes.
        fn finish_ownerless_barrier(&mut self, _flat_lane: bool) {}

        /// Whether a saved `OwnerState` represents a live flat-lane owner.
        fn owner_has_flat_state(state: &Self::OwnerState) -> bool;

        /// Install an owner's flat-lane state prior to `handle_chat_cmd`.
        fn install_flat_owner_state(&mut self, state: Self::OwnerState);

        /// Capture (and drain from `self`) an owner's flat-lane state after
        /// `handle_chat_cmd`. Called unconditionally so failed turns do not leave
        /// stale flat caches installed on `self`.
        fn capture_flat_owner_state(&mut self) -> Self::OwnerState;

        /// Install an owner's paged-lane state and active `seq_id` prior to
        /// `handle_chat_cmd`.
        fn install_paged_owner_state(&mut self, seq_id: SeqId, state: Self::OwnerState);

        /// Capture an owner's paged-lane metadata after a live `handle_chat_cmd`.
        fn capture_paged_owner_state(&mut self) -> Self::OwnerState;

        /// Optional cleanup when a paged-lane barrier command finishes without a
        /// live session (e.g. Inkling2 releases the orphaned scheduled cache slot).
        fn release_dead_paged_owner(&mut self, _seq_id: SeqId) {}
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use dual_lane_vis::DualLaneChatBarrier;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use dual_lane_vis::DualLaneChatBarrier;

/// Pattern 1 barrier router: dual-lane (flat vs. paged) owner isolation with
/// session-start cleanup, continuation layout validation, and ownerless
/// fallback.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn execute_dual_lane_chat_barrier<B: DualLaneChatBarrier>(
    backend: &mut B,
    command: ChatCmd,
    owners: SchedulerOwnerContext<'_, B::OwnerState>,
) {
    execute_dual_lane_chat_barrier_inner(backend, command, owners);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn execute_dual_lane_chat_barrier<B: DualLaneChatBarrier>(
    backend: &mut B,
    command: ChatCmd,
    owners: SchedulerOwnerContext<'_, B::OwnerState>,
) {
    execute_dual_lane_chat_barrier_inner(backend, command, owners);
}

fn execute_dual_lane_chat_barrier_inner<B: DualLaneChatBarrier>(
    backend: &mut B,
    command: ChatCmd,
    mut owners: SchedulerOwnerContext<'_, B::OwnerState>,
) {
    if matches!(&command, ChatCmd::ResetCaches { .. }) {
        backend.prepare_reset_barrier();
        handle_chat_cmd(backend, command);
        return;
    }
    let flat_lane = backend.command_uses_flat_lane(&command);
    let Some(owner_id) = chat_cmd_owner_id(&command).map(str::to_owned) else {
        backend.prepare_ownerless_barrier(flat_lane);
        handle_chat_cmd(backend, command);
        backend.finish_ownerless_barrier(flat_lane);
        return;
    };
    if chat_cmd_is_session_start(&command) {
        let preserve_flat_state = flat_lane
            && !owners.owner_sequences.contains_key(&owner_id)
            && owners
                .owner_states
                .get(&owner_id)
                .is_some_and(B::owner_has_flat_state);
        if !preserve_flat_state {
            let seq_id = owners.owner_sequences.get(&owner_id).copied();
            if let Err(error) =
                backend.release_owner_resources(seq_id, owners.owner_states.get(&owner_id))
            {
                chat_cmd_send_error(command, error);
                return;
            }
            owners.owner_sequences.remove(&owner_id);
            owners.owner_states.remove(&owner_id);
        }
    } else {
        let state = owners.owner_states.get(&owner_id);
        let has_seq = owners.owner_sequences.contains_key(&owner_id);
        let has_flat = state.is_some_and(B::owner_has_flat_state);
        let matching_lane = if flat_lane {
            has_flat
        } else {
            has_seq && !has_flat
        };
        if !matching_lane {
            let conflicting = if flat_lane { has_seq } else { has_flat };
            let message = match (conflicting, B::LAYOUT_CONFLICT_ERROR) {
                (true, Some(conflict)) => conflict,
                _ => {
                    "chat session continuation requires an initialized cache owner (call chatSessionStart first)"
                }
            };
            chat_cmd_send_error(command, Error::from_reason(message));
            return;
        }
    }
    let state = owners.owner_states.remove(&owner_id).unwrap_or_default();
    if flat_lane {
        backend.install_flat_owner_state(state);
        handle_chat_cmd(backend, command);
        let live = crate::engine::backend::ChatBackend::has_live_session(backend);
        let saved = backend.capture_flat_owner_state();
        if live {
            owners.owner_states.insert(owner_id, saved);
        } else {
            owners.owner_sequences.remove(&owner_id);
        }
    } else {
        let seq_id = get_or_alloc_owner_seq(&mut owners, &owner_id);
        backend.install_paged_owner_state(seq_id, state);
        handle_chat_cmd(backend, command);
        if crate::engine::backend::ChatBackend::has_live_session(backend) {
            let saved = backend.capture_paged_owner_state();
            owners.owner_states.insert(owner_id, saved);
        } else {
            backend.release_dead_paged_owner(seq_id);
            owners.owner_sequences.remove(&owner_id);
        }
    }
}

/// Pattern 2 barrier router: exclusive-owner sequence activation where every
/// chat command (including ownerless / `""` mapped via `.unwrap_or_default()`)
/// activates a `SeqId` in the owner tables, while `ResetCaches` and
/// `ReleaseCacheOwner` bypass owner routing directly to `handle_chat_cmd`.
pub(crate) fn execute_exclusive_owner_barrier<B>(
    backend: &mut B,
    command: ChatCmd,
    mut owners: SchedulerOwnerContext<'_, Vec<u32>>,
    activate: impl FnOnce(&mut B, SeqId) -> Result<()>,
    saved_history: impl FnOnce(&B) -> Vec<u32>,
    park: impl FnOnce(&mut B),
) where
    B: HybridSchedulerBackend<OwnerState = Vec<u32>>,
{
    let Some(owner) =
        chat_cmd_config(&command).map(|config| config.cache_owner_id.clone().unwrap_or_default())
    else {
        handle_chat_cmd(backend, command);
        return;
    };
    let seq = get_or_alloc_owner_seq(&mut owners, &owner);
    if let Err(error) = activate(backend, seq) {
        chat_cmd_send_error(command, error);
        owners.owner_sequences.remove(&owner);
        owners.owner_states.remove(&owner);
        return;
    }
    handle_chat_cmd(backend, command);
    let saved = saved_history(backend);
    if saved.is_empty() {
        // Admission/media failures can return before run_paged_turn's abort
        // hook. Empty rows have no reusable frontier and must not occupy an
        // owner slot (including successful requests with reuse disabled).
        if let Some(adapter) = backend.paged_adapter_mut() {
            let _ = adapter.release_request_for(seq);
        }
        backend.release_scheduled_recurrent_for(seq);
        owners.owner_sequences.remove(&owner);
        owners.owner_states.remove(&owner);
    } else {
        owners.owner_states.insert(owner, saved);
        park(backend);
    }
}

/// Engine-owned scheduler policy. Model families declare execution/cache
/// capabilities; they do not proxy global scheduling configuration.
fn configured_scheduler_capacity(physical_capacity: usize) -> usize {
    static VALUE: OnceLock<usize> = OnceLock::new();
    (*VALUE.get_or_init(|| {
        std::env::var("MLX_SCHED_MAX_NUM_SEQS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(8)
            .min(32)
    }))
    .min(physical_capacity.max(1))
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn scheduler_max_num_seqs_for(physical_capacity: usize) -> usize {
    configured_scheduler_capacity(physical_capacity)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn scheduler_max_num_seqs_for(physical_capacity: usize) -> usize {
    configured_scheduler_capacity(physical_capacity)
}

fn scheduler_long_prefill_tokens() -> u32 {
    static VALUE: OnceLock<u32> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("MLX_SCHED_LONG_PREFILL_TOKENS")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|&value| value > 0)
            .unwrap_or(2048)
    })
}

/// Pinned prefill slice ends for one prompt: the family's slice grid
/// (`scheduler_prefill_slice_tokens`) walked from `start` (the cached prefix)
/// to `target`, plus the family's `extra_prefill_breaks` strictly inside, in
/// ascending order without repeats. Each slice's attention and K/V round per
/// slice, so a whole-turn lane that must give the scheduled lane's bits walks
/// the same ends.
pub fn prefill_slice_ends(
    start: u32,
    target: u32,
    slice_tokens: u32,
    extra_breaks: impl IntoIterator<Item = u32>,
) -> Vec<u32> {
    let mut ends = Vec::new();
    let mut boundary = start;
    while boundary < target {
        boundary = boundary.saturating_add(slice_tokens.max(1)).min(target);
        ends.push(boundary);
    }
    ends.extend(
        extra_breaks
            .into_iter()
            .filter(|&boundary| boundary > start && boundary < target),
    );
    ends.sort_unstable();
    ends.dedup();
    ends
}

pub(crate) fn scheduler_per_seq_context() -> u32 {
    static VALUE: OnceLock<u32> = OnceLock::new();
    *VALUE.get_or_init(|| scheduler_per_seq_context_override().unwrap_or(32_768))
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn scheduler_per_seq_context_override() -> Option<u32> {
    scheduler_per_seq_context_override_impl()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn scheduler_per_seq_context_override() -> Option<u32> {
    scheduler_per_seq_context_override_impl()
}

fn scheduler_per_seq_context_override_impl() -> Option<u32> {
    static VALUE: OnceLock<Option<u32>> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("MLX_PAGED_PER_SEQ_CTX")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|&value| value > 0)
    })
}

/// The context a scheduled turn clamps on: the planned window when the
/// family's memory plan sets one, else the pool window under
/// `override_cap`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn scheduled_window(
    trained_context: u32,
    planned: Option<u32>,
    pool_tokens: u32,
    override_cap: Option<u32>,
) -> u32 {
    scheduled_window_impl(trained_context, planned, pool_tokens, override_cap)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn scheduled_window(
    trained_context: u32,
    planned: Option<u32>,
    pool_tokens: u32,
    override_cap: Option<u32>,
) -> u32 {
    scheduled_window_impl(trained_context, planned, pool_tokens, override_cap)
}

fn scheduled_window_impl(
    trained_context: u32,
    planned: Option<u32>,
    pool_tokens: u32,
    override_cap: Option<u32>,
) -> u32 {
    match planned {
        Some(window) => scheduled_turn_context(trained_context, window, None),
        None => scheduled_turn_context(trained_context, pool_tokens, override_cap),
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn scheduled_turn_context(
    trained_context: u32,
    pool_tokens: u32,
    override_cap: Option<u32>,
) -> u32 {
    scheduled_turn_context_impl(trained_context, pool_tokens, override_cap)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn scheduled_turn_context(
    trained_context: u32,
    pool_tokens: u32,
    override_cap: Option<u32>,
) -> u32 {
    scheduled_turn_context_impl(trained_context, pool_tokens, override_cap)
}

fn scheduled_turn_context_impl(
    trained_context: u32,
    pool_tokens: u32,
    override_cap: Option<u32>,
) -> u32 {
    let trained = trained_context.max(1);
    let pool = pool_tokens.max(1);
    let mut cap = trained.min(pool);
    if let Some(limit) = override_cap.filter(|&value| value > 0) {
        cap = cap.min(limit);
    }
    cap
}

/// Tokens one sequence can actually use after charging recurrent state
/// (Mamba/GDN) against the same unified-memory pool as paged KV blocks.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn pool_tokens_after_recurrent(
    pool_tokens: u32,
    block_size: u32,
    bytes_per_block: u64,
    recurrent_state_bytes: u64,
) -> u32 {
    pool_tokens_after_recurrent_impl(
        pool_tokens,
        block_size,
        bytes_per_block,
        recurrent_state_bytes,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn pool_tokens_after_recurrent(
    pool_tokens: u32,
    block_size: u32,
    bytes_per_block: u64,
    recurrent_state_bytes: u64,
) -> u32 {
    pool_tokens_after_recurrent_impl(
        pool_tokens,
        block_size,
        bytes_per_block,
        recurrent_state_bytes,
    )
}

fn pool_tokens_after_recurrent_impl(
    pool_tokens: u32,
    block_size: u32,
    bytes_per_block: u64,
    recurrent_state_bytes: u64,
) -> u32 {
    if bytes_per_block == 0 || block_size == 0 {
        return pool_tokens.max(1);
    }
    let rec_blocks = recurrent_state_bytes
        .div_ceil(bytes_per_block)
        .min(u64::from(u32::MAX)) as u32;
    let rec_tokens = rec_blocks.saturating_mul(block_size);
    pool_tokens.saturating_sub(rec_tokens).max(1)
}

/// Whether a reservation plus one row of recurrent state can ever fit in an
/// empty pool. If not, admission must error — not defer — or the row wedges
/// `prepared_waiting` forever.
pub fn reservation_fits_empty_pool(
    reservation_blocks: u32,
    total_blocks: u32,
    bytes_per_block: u64,
    recurrent_state_bytes: u64,
) -> bool {
    let need = u64::from(reservation_blocks)
        .saturating_mul(bytes_per_block)
        .saturating_add(recurrent_state_bytes);
    let cap = u64::from(total_blocks).saturating_mul(bytes_per_block);
    need <= cap
}

/// Max-pool admission ceiling: a reservation that cannot fit even the
/// pool's maximum (grow-target) block count must hard-error at admission —
/// no grow path can reach past the max pool. A reservation below the max
/// but above CURRENT free capacity is handled by
/// `try_reserve_reclaiming_idle`, which may grow the pool once on its
/// no-live-turns Reject edge before rejecting.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn exceeds_max_pool_ceiling(
    snapshot: &SchedulerCacheSnapshot,
    reservation_blocks: u32,
    candidate_state_bytes: u64,
) -> bool {
    exceeds_max_pool_ceiling_impl(snapshot, reservation_blocks, candidate_state_bytes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn exceeds_max_pool_ceiling(
    snapshot: &SchedulerCacheSnapshot,
    reservation_blocks: u32,
    candidate_state_bytes: u64,
) -> bool {
    exceeds_max_pool_ceiling_impl(snapshot, reservation_blocks, candidate_state_bytes)
}

fn exceeds_max_pool_ceiling_impl(
    snapshot: &SchedulerCacheSnapshot,
    reservation_blocks: u32,
    candidate_state_bytes: u64,
) -> bool {
    !reservation_fits_empty_pool(
        reservation_blocks,
        snapshot.max_total_blocks,
        snapshot.bytes_per_block,
        candidate_state_bytes,
    )
}

/// Block shortfall a one-shot pool grow must add on the no-live-turns
/// Reject edge of `try_reserve_reclaiming_idle_with`, or `None` to keep the
/// existing Reject path. The shortfall is measured in BYTES — reservation
/// blocks plus candidate and already-scheduled recurrent state — because
/// admission is a byte inequality over one shared budget, and each grown
/// block adds `bytes_per_block` of budget. `None` when the pool already
/// sits at its max, the reservation exceeds the max-pool ceiling, or the
/// byte shortfall is zero.
#[cfg(not(feature = "test-hooks"))]
fn grow_needed_blocks(
    snapshot: &SchedulerCacheSnapshot,
    reservation_blocks: u32,
    candidate_state_bytes: u64,
    existing_scheduled_state_bytes: u64,
) -> Option<u32> {
    grow_needed_blocks_impl(
        snapshot,
        reservation_blocks,
        candidate_state_bytes,
        existing_scheduled_state_bytes,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn grow_needed_blocks(
    snapshot: &SchedulerCacheSnapshot,
    reservation_blocks: u32,
    candidate_state_bytes: u64,
    existing_scheduled_state_bytes: u64,
) -> Option<u32> {
    grow_needed_blocks_impl(
        snapshot,
        reservation_blocks,
        candidate_state_bytes,
        existing_scheduled_state_bytes,
    )
}

fn grow_needed_blocks_impl(
    snapshot: &SchedulerCacheSnapshot,
    reservation_blocks: u32,
    candidate_state_bytes: u64,
    existing_scheduled_state_bytes: u64,
) -> Option<u32> {
    if snapshot.blocks.total_blocks >= snapshot.max_total_blocks {
        return None;
    }
    if exceeds_max_pool_ceiling(snapshot, reservation_blocks, candidate_state_bytes) {
        return None;
    }
    let bytes_per_block = snapshot.bytes_per_block.max(1);
    let available_bytes = u64::from(snapshot.blocks.free_blocks)
        .saturating_add(u64::from(snapshot.blocks.reclaimable_blocks))
        .saturating_mul(bytes_per_block);
    let need_bytes = u64::from(reservation_blocks)
        .saturating_mul(bytes_per_block)
        .saturating_add(candidate_state_bytes)
        .saturating_add(existing_scheduled_state_bytes);
    let shortfall_bytes = need_bytes.saturating_sub(available_bytes);
    let shortfall_blocks = shortfall_bytes
        .div_ceil(bytes_per_block)
        .min(u64::from(u32::MAX)) as u32;
    (shortfall_blocks > 0).then_some(shortfall_blocks)
}

/// Keep-live blocks already allocated for `seq_id` that a continuation
/// will reuse. Subtracted from `reservation_blocks` at admit so the
/// full-prompt ISL is not charged on top of KV that is neither free nor
/// reclaimable. Mismatch or `!reuse` credits 0 — prefix prepare rebuilds.
#[cfg(not(feature = "test-hooks"))]
fn reusable_keep_live_blocks(
    adapter: Option<&PagedKVCacheAdapter>,
    seq_id: SeqId,
    prompt: &[u32],
    reuse: bool,
) -> u32 {
    reusable_keep_live_blocks_impl(adapter, seq_id, prompt, reuse)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn reusable_keep_live_blocks(
    adapter: Option<&PagedKVCacheAdapter>,
    seq_id: SeqId,
    prompt: &[u32],
    reuse: bool,
) -> u32 {
    reusable_keep_live_blocks_impl(adapter, seq_id, prompt, reuse)
}

fn reusable_keep_live_blocks_impl(
    adapter: Option<&PagedKVCacheAdapter>,
    seq_id: SeqId,
    prompt: &[u32],
    reuse: bool,
) -> u32 {
    if live_held_prefix(adapter, seq_id, prompt, reuse).is_none() {
        return 0;
    }
    adapter
        .and_then(|adapter| adapter.block_table_for(seq_id))
        .map(|table| table.num_blocks() as u32)
        .unwrap_or(0)
}

/// The tokens of `prompt` a live continuation of `seq_id` keeps: the held
/// request's, when the prompt continues it.
fn live_held_prefix(
    adapter: Option<&PagedKVCacheAdapter>,
    seq_id: SeqId,
    prompt: &[u32],
    reuse: bool,
) -> Option<usize> {
    if !reuse {
        return None;
    }
    let adapter = adapter?;
    if !adapter.is_live_for_continue_for(seq_id) {
        return None;
    }
    let held = adapter.request_tokens_for(seq_id)?;
    prompt.starts_with(held).then_some(held.len())
}

fn scheduler_watermark_fraction() -> f64 {
    static VALUE: OnceLock<f64> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("MLX_SCHED_WATERMARK_FRACTION")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
            .unwrap_or(0.05)
    })
}

/// Encoded-image count and byte budgets checked before hashing queued image
/// payloads so over-count or oversized turns skip SHA-256 and route straight
/// to exclusive validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachedMediaDigestLimits {
    pub max_images: usize,
    pub max_bytes_per_image: usize,
    pub max_total_bytes: usize,
}

fn collect_chat_image_slices(
    messages: &[crate::tokenizer::ChatMessage],
    limits: CachedMediaDigestLimits,
) -> Option<Vec<&[u8]>> {
    let mut image_slices: Vec<&[u8]> = Vec::new();
    let mut total_bytes = 0usize;
    for msg in messages {
        if let Some(ref images) = msg.images {
            for img in images {
                let bytes = img.as_ref();
                if bytes.len() > limits.max_bytes_per_image {
                    return None;
                }
                total_bytes = total_bytes.checked_add(bytes.len())?;
                if total_bytes > limits.max_total_bytes {
                    return None;
                }
                image_slices.push(bytes);
                if image_slices.len() > limits.max_images {
                    return None;
                }
            }
        }
    }
    (!image_slices.is_empty()).then_some(image_slices)
}

fn compute_chat_image_digests(
    messages: &[crate::tokenizer::ChatMessage],
    limits: CachedMediaDigestLimits,
) -> Option<Vec<crate::engine::cache::ImageCacheDigest>> {
    let image_slices = collect_chat_image_slices(messages, limits)?;
    Some(crate::engine::cache::compute_image_cache_keys(&image_slices).1)
}

/// Blocks a scheduled turn books at admission, and the tokens they cover.
/// On demand: the prompt plus one growth block, never more than the whole
/// turn. Otherwise the whole turn.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn scheduled_booking(
    on_demand: bool,
    prompt_tokens: u32,
    max_new_tokens: u32,
    block_size: u32,
) -> (u32, u32) {
    scheduled_booking_impl(on_demand, prompt_tokens, max_new_tokens, block_size)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn scheduled_booking(
    on_demand: bool,
    prompt_tokens: u32,
    max_new_tokens: u32,
    block_size: u32,
) -> (u32, u32) {
    scheduled_booking_impl(on_demand, prompt_tokens, max_new_tokens, block_size)
}

fn scheduled_booking_impl(
    on_demand: bool,
    prompt_tokens: u32,
    max_new_tokens: u32,
    block_size: u32,
) -> (u32, u32) {
    let block_size = block_size.max(1);
    let requested_tokens =
        engine::scheduler::scheduled_materialized_tokens(prompt_tokens, max_new_tokens);
    let full_blocks = requested_tokens.div_ceil(block_size);
    if !on_demand {
        return (full_blocks, requested_tokens);
    }
    let blocks = prompt_tokens
        .div_ceil(block_size)
        .saturating_add(u32::from(max_new_tokens != 0))
        .min(full_blocks);
    (
        blocks,
        requested_tokens.min(blocks.saturating_mul(block_size)),
    )
}

/// Blocks a preempted on-demand turn that blocked books to resume, never
/// less than it already booked. A prefill replay books its prompt: its first
/// token is sampled from the prefill logits and writes no row. A decode
/// replay books its history plus the step it blocked at (the pending token
/// and `draft_rows`), never past the whole turn; the running step caps its
/// drafts at the output left the same way.
pub(crate) fn resume_booking_blocks(
    booked_blocks: u32,
    history_tokens: u32,
    draft_rows: u32,
    requested_tokens: u32,
    block_size: u32,
    prefill_replay: bool,
) -> u32 {
    let rows = if prefill_replay {
        history_tokens
    } else {
        let next_step = history_tokens.saturating_add(1);
        next_step
            .saturating_add(draft_rows)
            .min(requested_tokens.max(next_step))
    };
    booked_blocks.max(rows.div_ceil(block_size.max(1)))
}

/// State a running on-demand speculative turn holds at `tokens` past the
/// charge it was admitted or resumed with; 0 for any other turn.
fn uncharged_draft_state_bytes<B: HybridSchedulerBackend>(
    inner: &B,
    turn: &TurnState<ScheduledTurn<B::PrefixState>>,
    tokens: u32,
) -> u64 {
    if !inner.scheduler_books_on_demand()
        || !turn.recurrent_state_reservation_active
        || turn.payload.scheduled_speculation.is_none()
    {
        return 0;
    }
    inner
        .recurrent_state_bytes()
        .saturating_add(inner.scheduled_draft_state_held_bytes(tokens))
        .saturating_sub(turn.recurrent_state_bytes)
}

/// Off-pool state a running turn holds this step at `tokens`, plus its
/// booked blocks the pool has not handed out yet. An on-demand speculative
/// turn is priced at what it holds once decoding (its prefill hidden rows
/// are freed) and never below its charge while prefilling; any other turn
/// at its charge.
fn step_state_bytes<B: HybridSchedulerBackend>(
    inner: &B,
    turn: &TurnState<ScheduledTurn<B::PrefixState>>,
    tokens: u32,
    bytes_per_block: u64,
) -> u64 {
    let state = if !turn.recurrent_state_reservation_active {
        0
    } else if inner.scheduler_books_on_demand() && turn.payload.scheduled_speculation.is_some() {
        let held = inner
            .recurrent_state_bytes()
            .saturating_add(inner.scheduled_draft_state_held_bytes(tokens));
        if turn.num_computed_tokens >= turn.prompt_tokens {
            held
        } else {
            held.max(turn.recurrent_state_bytes)
        }
    } else {
        turn.recurrent_state_bytes
    };
    let booked = if turn.block_reservation_active
        && turn.block_reservation_total != 0
        && turn.block_size != 0
    {
        turn.block_reservation_total
            .saturating_sub(inner.scheduler_materialized_blocks(turn.seq_id))
    } else {
        0
    };
    state.saturating_add(u64::from(booked).saturating_mul(bytes_per_block))
}

/// Blocks a pool grow must add before `decision` admits, or `None` when no
/// grow below the max pool can. Live turns' unallocated bookings and the
/// watermark are in `decision`; the watermark grows with the pool by
/// `watermark_fraction` of each added block.
#[cfg(not(feature = "test-hooks"))]
fn grow_needed_blocks_for(
    snapshot: &SchedulerCacheSnapshot,
    decision: &engine::scheduler::MemoryAdmission,
    watermark_fraction: f64,
) -> Option<u32> {
    grow_needed_blocks_for_impl(snapshot, decision, watermark_fraction)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn grow_needed_blocks_for(
    snapshot: &SchedulerCacheSnapshot,
    decision: &engine::scheduler::MemoryAdmission,
    watermark_fraction: f64,
) -> Option<u32> {
    grow_needed_blocks_for_impl(snapshot, decision, watermark_fraction)
}

fn grow_needed_blocks_for_impl(
    snapshot: &SchedulerCacheSnapshot,
    decision: &engine::scheduler::MemoryAdmission,
    watermark_fraction: f64,
) -> Option<u32> {
    if snapshot.blocks.total_blocks >= snapshot.max_total_blocks {
        return None;
    }
    let bytes_per_block = snapshot.bytes_per_block.max(1);
    let available = u64::from(snapshot.blocks.free_blocks)
        .saturating_add(u64::from(snapshot.blocks.reclaimable_blocks))
        .saturating_mul(bytes_per_block);
    let shortfall = decision
        .reserved_block_bytes
        .saturating_add(decision.reserved_state_bytes)
        .saturating_add(decision.watermark_bytes)
        .saturating_sub(available);
    if shortfall == 0 {
        return None;
    }
    let fraction = if decision.watermark_bytes > 0 {
        watermark_fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let per_block = bytes_per_block as f64 * (1.0 - fraction);
    if per_block <= 0.0 {
        return None;
    }
    let blocks = (shortfall as f64 / per_block).ceil();
    let room = snapshot
        .max_total_blocks
        .saturating_sub(snapshot.blocks.total_blocks);
    (blocks <= f64::from(room)).then_some(blocks as u32)
}

fn is_cancelled<P>(turn: &TurnState<P>) -> bool {
    turn.cancelled
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
}

fn stop_requested<P>(turn: &TurnState<ScheduledTurn<P>>) -> bool {
    match &turn.payload.response {
        ScheduledReply::Stream(stream) => stream.stop_requested(),
        ScheduledReply::Sync(_) => false,
    }
}

/// A stop reached a turn that generated tokens: it ends as a completion
/// (Splash `Engine::stop` → `settle` → `finish(Stop)`), never as a refusal.
fn stopped_with_tokens<P>(turn: &TurnState<ScheduledTurn<P>>) -> bool {
    stop_requested(turn) && !turn.payload.generated_tokens.is_empty()
}

/// A running turn's stop counts the token its last prefill slice sampled
/// (Splash `Engine::stop` reads `generatedTokens`): its decode row commits
/// it and ends `Stop`.
fn stopped_after_sampling<P>(turn: &TurnState<ScheduledTurn<P>>) -> bool {
    stop_requested(turn) && turn.token_history.len() > turn.prompt_tokens as usize
}

/// A failed prefill slice of a stopped turn ends `Stop`, unless the GPU ran
/// out of memory: that failure must reach the restart (Splash restarts on
/// `metal_out_of_memory` however the request ended).
#[cfg(not(feature = "test-hooks"))]
fn failed_slice_vacates<P>(turn: &mut TurnState<ScheduledTurn<P>>, error: &Error) -> bool {
    failed_slice_vacates_impl(turn, error)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn failed_slice_vacates<P>(turn: &mut TurnState<ScheduledTurn<P>>, error: &Error) -> bool {
    failed_slice_vacates_impl(turn, error)
}

fn failed_slice_vacates_impl<P>(turn: &mut TurnState<ScheduledTurn<P>>, error: &Error) -> bool {
    !crate::engine::governor::is_gpu_out_of_memory(&error.reason) && stop_vacates(turn)
}

/// A stopped turn that generated tokens and holds no pages ends as a
/// completion; marks it and returns true.
pub(crate) fn stop_vacates<P>(turn: &mut TurnState<ScheduledTurn<P>>) -> bool {
    if !stopped_with_tokens(turn) {
        return false;
    }
    turn.payload.vacated_stop = true;
    turn.payload.finish_reason = "cancelled".to_string();
    true
}

mod scheduled_reply_vis {
    use super::*;

    pub enum ScheduledReply {
        Sync(ResponseTx<ChatResult>),
        Stream(StreamTx<ChatStreamChunk>),
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use scheduled_reply_vis::ScheduledReply;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use scheduled_reply_vis::ScheduledReply;

impl ScheduledReply {
    pub(crate) fn sink(&self) -> Option<&dyn ChunkSink> {
        match self {
            Self::Sync(_) => None,
            Self::Stream(stream) => Some(stream),
        }
    }

    pub(crate) fn stream_tx(&self) -> Option<&StreamTx<ChatStreamChunk>> {
        match self {
            Self::Sync(_) => None,
            Self::Stream(stream) => Some(stream),
        }
    }

    pub(crate) fn send_error(self, error: Error, cancelled: &AtomicBool) {
        match self {
            Self::Sync(reply) => {
                let error = if cancelled.load(Ordering::Relaxed) {
                    Error::from_reason(engine::session::CHAT_SESSION_CANCELLED)
                } else {
                    error
                };
                let _ = reply.send(Err(error));
            }
            Self::Stream(stream) => ChunkSink::send(&stream, Err(error)),
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// The base seed of this thread's speculative lanes: a lane's rng is then
    /// a function of it and the owner id.
    pub static TEST_LANE_SEED: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

pub struct ScheduledTurn<P> {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) owner_id: String,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub owner_id: String,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) scheduled_speculation: Option<rand::rngs::StdRng>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub scheduled_speculation: Option<rand::rngs::StdRng>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) pending_token_emitted: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub pending_token_emitted: bool,
    pub(crate) tokenizer: Arc<Qwen3Tokenizer>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) eos_id: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub eos_id: u32,
    pub(crate) config: ChatConfig,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) params: engine::params::ChatParams,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub params: engine::params::ChatParams,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) thinking: ThinkingSetup,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub thinking: ThinkingSetup,
    pub prompt_tokens: Vec<u32>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) prefix_breakpoints: Vec<u32>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub prefix_breakpoints: Vec<u32>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) prefix: P,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub prefix: P,
    pub(crate) is_delta: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) reuse_cache: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub reuse_cache: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) response: ScheduledReply,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub response: ScheduledReply,
    pub generated_tokens: Vec<u32>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) finish_reason: String,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub finish_reason: String,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) reasoning_tracker: engine::penalties::ReasoningTracker,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub reasoning_tracker: engine::penalties::ReasoningTracker,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) extra_eos_ids: Vec<u32>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub extra_eos_ids: Vec<u32>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) generation_start: Option<Instant>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub generation_start: Option<Instant>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) first_token_instant: Option<Instant>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub first_token_instant: Option<Instant>,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) generation_stream: Stream,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub generation_stream: Stream,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) profiler: crate::decode_profiler::DecodeProfiler,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub profiler: crate::decode_profiler::DecodeProfiler,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) emitter: Option<Box<dyn StreamEmitter>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub emitter: Option<Box<dyn StreamEmitter>>,
    pub(crate) turn_token_observer: Option<Box<dyn TurnTokenObserver>>,
    pub(crate) stream_skip_special: bool,
    pub(crate) decode_ids: Vec<u32>,
    pub(crate) decode_prefix: String,
    pub(crate) decode_prefix_index: usize,
    pub(crate) streamed_text_len: usize,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) last_is_reasoning: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub last_is_reasoning: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) failure: Option<Error>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub failure: Option<Error>,
    /// A stop reached the turn while it held no pages (preempted, waiting, or
    /// replaying after preemption): it ends as a completion on what it
    /// generated (Splash `Engine::stop` → `settle` → `finish(Stop)`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) vacated_stop: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub vacated_stop: bool,
    pub(crate) allocation_failed: bool,
    pub preemption_replay: Option<PreemptionReplay>,
    /// Token bound the off-pool state reservation was sized for. An
    /// on-demand block reservation covers fewer tokens, so a resume must
    /// not derive the bound from it.
    pub(crate) requested_tokens: u32,
    /// The request's memory claim (Splash `Request::claim`), from its
    /// admission to its end.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) claim: Option<ClaimHandle<'static>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub claim: Option<ClaimHandle<'static>>,
    /// The GDN cell its admission reserved, held until its first step ran
    /// (the cell's arrays are allocated lazily).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) cell: Option<Reservation<'static>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub cell: Option<Reservation<'static>>,
    /// The lane state its admission reserved
    /// ([`HybridSchedulerBackend::scheduled_lane_state_bytes`]), held from
    /// its first step until its first decode step ran.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) draft_lane: Option<Reservation<'static>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub draft_lane: Option<Reservation<'static>>,
    /// RAII pin keeping this turn's prompt metadata alive in
    /// `TurnTokenHistory` across queuing, preemption, and decode until the
    /// turn finishes or is dropped.
    pub(crate) turn_history_pin: Option<crate::tokenizer::turn_history::PendingPromptPin>,
    pub(crate) clock: TurnClock,
    /// Where this turn's initial reused prompt prefix came from
    /// (`"warm_live"`, `"ram_state"`, `"ssd_state"`, `"cold_cache"`, or `"none"`).
    pub(crate) prefix_match_source: Option<&'static str>,
    /// The admitted render's count; a sync reply settles it.
    pub(crate) prompt_parts: Option<engine::prompt_parts::PendingPromptParts>,
    /// When this streaming lane first paused on downstream backpressure;
    /// cleared once the mailbox drains below its low-water mark.
    pub(crate) stream_stalled_since: Option<Instant>,
}

impl<P> ScheduledTurn<P> {
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn prefix_for_test(&self) -> &P {
        &self.prefix
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn gap_prefill_seconds_for_test(&self) -> f64 {
        self.clock.gap.prefill_seconds()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn enable_perf_clock_for_test(&mut self) {
        self.clock = TurnClock::with_ttft(self.clock.ttft, true);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn token_event_for_test(&mut self) {
        self.clock.token_event();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn perf_snapshot_for_test(
        &self,
    ) -> (
        Option<crate::profiling::TurnTtftPartsMs>,
        Option<crate::profiling::TurnDecodeGapCauses>,
    ) {
        self.clock.perf_snapshot()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_test(
        owner_id: String,
        scheduled_speculation: Option<rand::rngs::StdRng>,
        tokenizer: Arc<Qwen3Tokenizer>,
        eos_id: u32,
        config: ChatConfig,
        params: engine::params::ChatParams,
        thinking: ThinkingSetup,
        prompt_tokens: Vec<u32>,
        prefix: P,
        reuse_cache: bool,
        response: ScheduledReply,
        reasoning_tracker: engine::penalties::ReasoningTracker,
        generation_stream: Stream,
        profiler: crate::decode_profiler::DecodeProfiler,
        requested_tokens: u32,
    ) -> Self {
        Self {
            owner_id,
            scheduled_speculation,
            pending_token_emitted: false,
            tokenizer,
            eos_id,
            config,
            params,
            thinking,
            prompt_tokens,
            prefix_breakpoints: Vec::new(),
            prefix,
            is_delta: false,
            reuse_cache,
            response,
            generated_tokens: Vec::new(),
            finish_reason: "length".into(),
            reasoning_tracker,
            extra_eos_ids: Vec::new(),
            generation_start: None,
            first_token_instant: None,
            generation_stream,
            profiler,
            emitter: None,
            turn_token_observer: None,
            stream_skip_special: false,
            decode_ids: Vec::new(),
            decode_prefix: String::new(),
            decode_prefix_index: 0,
            streamed_text_len: 0,
            last_is_reasoning: false,
            failure: None,
            vacated_stop: false,
            allocation_failed: false,
            preemption_replay: None,
            requested_tokens,
            claim: None,
            cell: None,
            draft_lane: None,
            turn_history_pin: None,
            clock: TurnClock::default(),
            prefix_match_source: None,
            prompt_parts: None,
            stream_stalled_since: None,
        }
    }
}

/// A scheduled request's clocks: what held it before its first tokens
/// (Splash `Request::held`) and its token events, for decode gaps.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TurnClock {
    ttft: TtftClock,
    gap: GapClock,
    token_events: u64,
    seen_events: u64,
    /// Per-turn decode-gap cause accumulator, populated whenever
    /// `report_performance || perf_metrics` is enabled on the turn (`None` = zero overhead).
    turn_gaps: Option<crate::profiling::TurnDecodeGapCauses>,
    /// The adapter's cumulative pool-grow totals at this turn's admission
    /// attempt, captured whenever `report_performance || perf_metrics` is enabled.
    /// The delta at finish includes every grow through this adapter in that
    /// window, so a concurrent lane's grow through the same adapter is
    /// included too. A grow driven through another adapter that shares the
    /// `LayerKVPool` is not counted here.
    pool_grow_baseline: Option<crate::profiling::PoolGrowStats>,
}

impl TurnClock {
    pub(crate) fn with_ttft(ttft: TtftClock, perf_enabled: bool) -> Self {
        Self {
            ttft,
            gap: GapClock::default(),
            token_events: 0,
            seen_events: 0,
            turn_gaps: perf_enabled.then(crate::profiling::TurnDecodeGapCauses::default),
            pool_grow_baseline: None,
        }
    }

    /// Whether per-turn TTFT/gap accounting is enabled on this clock.
    pub(crate) fn is_perf_enabled(&self) -> bool {
        self.turn_gaps.is_some()
    }

    /// Set the pool-grow baseline captured when the turn's admission attempt
    /// starts. Pass `None` when per-request `perf_metrics` is off.
    pub(crate) fn with_pool_grow_baseline(
        mut self,
        baseline: Option<crate::profiling::PoolGrowStats>,
    ) -> Self {
        self.pool_grow_baseline = baseline;
        self
    }

    /// Per-turn pool-grow delta since the admission baseline; `None` when
    /// per-request `perf_metrics` did not capture one.
    pub(crate) fn pool_grow_delta(
        &self,
        current: crate::profiling::PoolGrowStats,
    ) -> Option<crate::profiling::PoolGrowStats> {
        self.pool_grow_baseline
            .map(|baseline| current.delta_since(&baseline))
    }

    /// Tokens went out to the client.
    pub(crate) fn token_event(&mut self) {
        self.token_events += 1;
    }

    /// Accumulate a completed inter-token gap into this turn's cause counters
    /// when per-request `perf_metrics` is active. Zero overhead when off.
    pub(crate) fn record_gap(&mut self, gap: &Gap) {
        let Some(causes) = self.turn_gaps.as_mut() else {
            return;
        };
        if let Some(cause) = gap.cause {
            match cause {
                GapCause::PrefillUnit => {
                    causes.prefill_unit = causes.prefill_unit.saturating_add(1);
                    causes.prefill_ms += gap.prefill_seconds * 1000.0;
                }
                GapCause::ClaimWait => {
                    causes.claim_wait = causes.claim_wait.saturating_add(1);
                }
                GapCause::SsdRead => {
                    causes.ssd_read = causes.ssd_read.saturating_add(1);
                }
                GapCause::PoolRelease => {
                    causes.pool_release = causes.pool_release.saturating_add(1);
                }
                GapCause::Replan => {
                    causes.replan = causes.replan.saturating_add(1);
                }
                GapCause::Other => {
                    causes.other = causes.other.saturating_add(1);
                }
            }
        }
    }

    /// One drive pass for this turn: what held it before its first tokens
    /// (`holds`, up to two sub-intervals for a mixed decode+prefill pass, and
    /// `claim_waits` when the turn has a ledger claim) and what its gap clock
    /// learned this pass (prefill time beside it, and the ledger's
    /// release/replan counters). A token event since the last pass closes the
    /// gap. When `emitted_before_prefill` is true (a decoding lane in a mixed
    /// decode+prefill pass whose token was emitted during the decode phase
    /// before prefill ran), only the decode sub-interval is charged to TTFT /
    /// the closing gap, the token is stamped at the end of the decode phase,
    /// and the post-emission prefill hold carries into the next ITL gap.
    /// Returns the TTFT parts going out for the first time and the completed
    /// gap, when any, for the caller to publish. This accounting runs for both
    /// ledger and legacy turns; only publication to the governor is
    /// ledger-only.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn account_pass_holds(
        &mut self,
        now: f64,
        holds: [(f64, Option<TtftPart>); 3],
        prefill_beside: f64,
        claim_waits: bool,
        emitted_before_prefill: bool,
        releases: u64,
        replans: u64,
    ) -> (Option<TtftParts>, Option<Gap>) {
        if self.token_events <= self.seen_events {
            for (hold_seconds, part) in holds {
                self.ttft.hold(hold_seconds, part);
            }
            self.gap.worked(prefill_beside, claim_waits);
            return (None, None);
        }
        self.seen_events = self.token_events;
        if emitted_before_prefill {
            self.ttft.hold(holds[0].0, holds[0].1);
            self.gap.worked(0.0, claim_waits);
            let post_emission_s: f64 = holds[1..].iter().map(|(s, _)| s.max(0.0)).sum();
            let token_at = (now - post_emission_s).max(0.0);
            let parts = self.ttft.first_tokens();
            let gap = self.gap.token(token_at, releases, replans);
            if let Some(gap) = gap {
                self.record_gap(&gap);
            }
            for &(hold_seconds, part) in &holds[1..] {
                self.ttft.hold(hold_seconds, part);
            }
            self.gap.worked(prefill_beside, claim_waits);
            return (parts, gap);
        }
        for (hold_seconds, part) in holds {
            self.ttft.hold(hold_seconds, part);
        }
        self.gap.worked(prefill_beside, claim_waits);
        let parts = self.ttft.first_tokens();
        let gap = self.gap.token(now, releases, replans);
        if let Some(gap) = gap {
            self.record_gap(&gap);
        }
        (parts, gap)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn account_pass(
        &mut self,
        now: f64,
        seconds: f64,
        part: Option<TtftPart>,
        prefill_beside: f64,
        claim_waits: bool,
        releases: u64,
        replans: u64,
    ) -> (Option<TtftParts>, Option<Gap>) {
        self.account_pass_holds(
            now,
            [(seconds, part), (0.0, None), (0.0, None)],
            prefill_beside,
            claim_waits,
            false,
            releases,
            replans,
        )
    }

    /// Snapshot per-turn TTFT breakdown (ms) and decode-gap cause counters.
    /// Returns `(None, None)` when per-request `perf_metrics` is disabled.
    pub(crate) fn perf_snapshot(
        &self,
    ) -> (
        Option<crate::profiling::TurnTtftPartsMs>,
        Option<crate::profiling::TurnDecodeGapCauses>,
    ) {
        let Some(gaps) = self.turn_gaps else {
            return (None, None);
        };
        let held = self.ttft.held;
        let ttft_parts = crate::profiling::TurnTtftPartsMs {
            own_prefill: held[TtftPart::OwnPrefill as usize] * 1000.0,
            claim_wait: held[TtftPart::ClaimWait as usize] * 1000.0,
            decode: held[TtftPart::Decode as usize] * 1000.0,
            other_prefill: held[TtftPart::OtherPrefill as usize] * 1000.0,
        };
        (Some(ttft_parts), Some(gaps))
    }
}

mod queued_vis {
    use super::*;

    /// When a command reached the model thread (Splash counts a request's TTFT
    /// from its submission) and the claimless timeline then.
    #[derive(Clone, Copy, Debug)]
    pub struct Arrival {
        pub(super) at: Instant,
        pub(super) mark: Timeline,
    }

    /// A command off the channel, with its arrival.
    pub struct Queued<C> {
        pub(super) command: ModelCommand<C>,
        pub(super) arrival: Arrival,
        /// Set when a cached-media turn fell back from scheduled admission so it
        /// goes directly to the exclusive barrier without re-probing in a loop.
        pub(super) forced_exclusive: bool,
        /// Lazily cached validated per-image SHA-256 digests so a waiting image
        /// turn at full scheduled lanes never re-hashes PNG payloads across passes.
        pub(super) image_digests:
            std::cell::OnceCell<Option<Vec<crate::engine::cache::ImageCacheDigest>>>,
        #[cfg(any(test, feature = "test-hooks"))]
        pub(super) image_digest_computes: std::cell::Cell<usize>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use queued_vis::{Arrival, Queued};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use queued_vis::{Arrival, Queued};

impl<C> Queued<C> {
    #[cfg(not(feature = "test-hooks"))]
    fn new(command: ModelCommand<C>, arrival: Arrival, forced_exclusive: bool) -> Self {
        Self::new_inner(command, arrival, forced_exclusive)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(command: ModelCommand<C>, arrival: Arrival, forced_exclusive: bool) -> Self {
        Self::new_inner(command, arrival, forced_exclusive)
    }

    fn new_inner(command: ModelCommand<C>, arrival: Arrival, forced_exclusive: bool) -> Self {
        Self {
            command,
            arrival,
            forced_exclusive,
            image_digests: std::cell::OnceCell::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            image_digest_computes: std::cell::Cell::new(0),
        }
    }

    fn has_cached_image_digests(&self) -> bool {
        self.image_digests.get().is_some()
    }

    fn has_computed_image_digests(&self) -> bool {
        self.image_digests.get().is_some_and(Option::is_some)
    }

    fn cached_image_digests(
        &self,
        messages: &[crate::tokenizer::ChatMessage],
        limits: CachedMediaDigestLimits,
        #[cfg(any(test, feature = "test-hooks"))] total_computes: &std::cell::Cell<usize>,
    ) -> Option<&[crate::engine::cache::ImageCacheDigest]> {
        self.image_digests
            .get_or_init(|| {
                let image_slices = collect_chat_image_slices(messages, limits)?;
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    self.image_digest_computes
                        .set(self.image_digest_computes.get() + 1);
                    total_computes.set(total_computes.get() + 1);
                }
                Some(crate::engine::cache::compute_image_cache_keys(&image_slices).1)
            })
            .as_deref()
    }
}

impl<C> From<ModelCommand<C>> for Queued<C> {
    fn from(command: ModelCommand<C>) -> Self {
        Self::new(
            command,
            Arrival {
                at: Instant::now(),
                mark: Timeline::default(),
            },
            false,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChatCmdVariant {
    SessionStart,
    SessionContinue,
    SessionContinueTool,
    StreamSessionStart,
    StreamSessionContinue,
    StreamSessionContinueTool,
}

/// Original `ChatCmd` payload retained ONLY for scheduled cached-media turns
/// until they commit into `self.scheduler`, enabling zero-loss fallback back to
/// the exclusive barrier if a covering media prefix misses or is evicted while
/// parked. Text-only turns keep `None` (zero overhead).
struct FallbackChatCmd {
    variant: ChatCmdVariant,
    messages: Vec<crate::tokenizer::ChatMessage>,
    config: ChatConfig,
    arrival: Arrival,
}

impl FallbackChatCmd {
    fn into_chat_cmd(self, response: ScheduledReply, cancelled: Arc<AtomicBool>) -> ChatCmd {
        let Self {
            variant,
            messages,
            config,
            ..
        } = self;
        match (variant, response) {
            (ChatCmdVariant::SessionStart, ScheduledReply::Sync(reply)) => ChatCmd::SessionStart {
                messages,
                config,
                reply,
                cancelled,
            },
            (ChatCmdVariant::SessionContinue, ScheduledReply::Sync(reply)) => {
                ChatCmd::SessionContinue {
                    messages,
                    config,
                    reply,
                    cancelled,
                }
            }
            (ChatCmdVariant::SessionContinueTool, ScheduledReply::Sync(reply)) => {
                ChatCmd::SessionContinueTool {
                    messages,
                    config,
                    reply,
                    cancelled,
                }
            }
            (ChatCmdVariant::StreamSessionStart, ScheduledReply::Stream(stream_tx)) => {
                ChatCmd::StreamSessionStart {
                    messages,
                    config,
                    stream_tx,
                    cancelled,
                }
            }
            (ChatCmdVariant::StreamSessionContinue, ScheduledReply::Stream(stream_tx)) => {
                ChatCmd::StreamSessionContinue {
                    messages,
                    config,
                    stream_tx,
                    cancelled,
                }
            }
            (ChatCmdVariant::StreamSessionContinueTool, ScheduledReply::Stream(stream_tx)) => {
                ChatCmd::StreamSessionContinueTool {
                    messages,
                    config,
                    stream_tx,
                    cancelled,
                }
            }
            // Variant and ScheduledReply kind are paired at `prepare_chat` entry.
            (_, ScheduledReply::Sync(reply)) => ChatCmd::SessionStart {
                messages,
                config,
                reply,
                cancelled,
            },
            (_, ScheduledReply::Stream(stream_tx)) => ChatCmd::StreamSessionStart {
                messages,
                config,
                stream_tx,
                cancelled,
            },
        }
    }
}

mod prepare_vis {
    use super::*;

    pub enum PrepareOutcome {
        Prepared(Box<PreparedTurn>),
        FallbackExclusive(Box<ChatCmd>),
        Consumed,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PendingWait {
        None,
        LanesOrHeld,
        Drain,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use prepare_vis::{PendingWait, PrepareOutcome};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use prepare_vis::{PendingWait, PrepareOutcome};

#[cfg(all(test, not(feature = "test-hooks")))]
#[allow(dead_code)]
impl PrepareOutcome {
    fn is_prepared(&self) -> bool {
        matches!(self, Self::Prepared(_))
    }
}

#[cfg(feature = "test-hooks")]
impl PrepareOutcome {
    #[doc(hidden)]
    pub fn is_prepared(&self) -> bool {
        matches!(self, Self::Prepared(_))
    }
}

enum AdmitPreparedOutcome<B: HybridSchedulerBackend> {
    Admitted(Box<TurnState<ScheduledTurn<B::PrefixState>>>),
    Finished,
    Deferred(Box<PreparedTurn>, Waiting),
    FallbackExclusive(Queued<B::FamilyCommand>),
}

enum StartPreparedOutcome<C> {
    Started,
    Deferred,
    FallbackExclusive(Queued<C>),
}

impl<C> std::ops::Deref for Queued<C> {
    type Target = ModelCommand<C>;

    fn deref(&self) -> &ModelCommand<C> {
        &self.command
    }
}

/// The progress of a streaming chat command, if `command` is one.
fn command_progress<C>(command: &ModelCommand<C>) -> Option<&Arc<TurnProgress>> {
    command.as_chat().and_then(ChatCmd::progress)
}

fn reply_progress(response: &ScheduledReply) -> Option<&Arc<TurnProgress>> {
    response.sink().and_then(|sink| sink.progress())
}

fn mark(progress: Option<&Arc<TurnProgress>>, waiting: Waiting) {
    if let Some(progress) = progress {
        progress.enter(waiting);
    }
}

const PREFIX_COALESCE_STALL_SECONDS: f64 = 10.0;
const PREFIX_COALESCE_MAX_WAIT_SECONDS: f64 = 60.0;
const PREFIX_COALESCE_MAX_RELINKS: u8 = 2;

mod prepared_turn_vis {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct PrefixCoalesce {
        pub leader_seq: SeqId,
        pub target_break: u32,
        pub started_at: f64,
        pub last_progress_at: f64,
        pub last_leader_progress: (u32, u32),
        pub relinks: u8,
    }

    pub struct PreparedTurn {
        pub admitted: engine::session::AdmittedPagedTurn,
        /// Prefill ends pinned beside the family's own.
        pub extra_breaks: Vec<u32>,
        pub response: ScheduledReply,
        pub cancelled: Arc<AtomicBool>,
        pub owner_id: String,
        pub seq_id: SeqId,
        pub newly_assigned: bool,
        pub reservation_blocks: u32,
        pub block_size: u32,
        pub reservation_state_bytes: u64,
        pub requested_tokens: u32,
        /// The request's claim, from its first admission attempt.
        pub claim: Option<ClaimHandle<'static>>,
        /// Splash `Request::resourceWait` before the request has a lane.
        pub resource_wait: ResourceWait,
        pub enqueued_at: Instant,
        pub(super) ttft: TtftClock,
        /// Splash `Phase::Queued`: the scheduler did not want it in its last
        /// admission attempt.
        pub held: bool,
        /// Splash `Request::order`, taken when it is first held.
        pub order: Option<u64>,
        /// Splash `Request::overtaken` while it is held.
        pub overtaken: u32,
        /// The last stored-state probe of its prompt: hashing a long prompt's
        /// chain on every admission pass is the cost the generation saves.
        pub stored_prefix: std::cell::Cell<Option<ProbedPrefix>>,
        /// Active opt-in concurrent cold-prefix coalescing hold state while
        /// waiting for a leader sequence to publish a shared prefix anchor.
        pub coalesce: Option<PrefixCoalesce>,
        /// Set once a coalescing hold ends due to timeout, stall, leader refusal,
        /// or relink exhaustion so the turn proceeds to admission without
        /// re-pinning.
        pub coalesce_exhausted: bool,
        /// Reconstructible original `ChatCmd` kept only for cached-media turns
        /// until committed into `self.scheduler` (dropped immediately on commit).
        pub(super) fallback_cmd: Option<super::FallbackChatCmd>,
        /// Adapter cumulative pool-grow totals captured before this turn's
        /// first memory/prefix admission attempt when `perf_metrics` is on,
        /// preserved across deferred admission retries.
        pub(super) pool_grow_baseline: Option<crate::profiling::PoolGrowStats>,
    }

    /// [`HybridSchedulerBackend::scheduled_prefix_probe`]'s answer at one
    /// generation.
    #[derive(Clone, Copy)]
    pub struct ProbedPrefix {
        pub generation: u64,
        pub tokens: u32,
    }

    /// Who a prepared turn answers and the sequence it runs as.
    pub struct TurnRoute {
        pub response: ScheduledReply,
        pub cancelled: Arc<AtomicBool>,
        pub owner_id: String,
        pub seq_id: SeqId,
        pub newly_assigned: bool,
        pub arrival: Arrival,
        pub extra_breaks: Vec<u32>,
        pub allow_concurrent_speculative: bool,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum DeferredCleanupProgress {
        None,
        OwnerReleaseProcessed,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use prepared_turn_vis::{
    DeferredCleanupProgress, PrefixCoalesce, PreparedTurn, ProbedPrefix, TurnRoute,
};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use prepared_turn_vis::{
    DeferredCleanupProgress, PrefixCoalesce, PreparedTurn, ProbedPrefix, TurnRoute,
};

#[cfg(feature = "test-hooks")]
impl PreparedTurn {
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_test(
        admitted: engine::session::AdmittedPagedTurn,
        response: ScheduledReply,
        cancelled: Arc<AtomicBool>,
        owner_id: String,
        seq_id: SeqId,
        reservation_blocks: u32,
        block_size: u32,
        reservation_state_bytes: u64,
        requested_tokens: u32,
    ) -> Self {
        Self {
            admitted,
            extra_breaks: Vec::new(),
            response,
            cancelled,
            owner_id,
            seq_id,
            newly_assigned: false,
            reservation_blocks,
            block_size,
            reservation_state_bytes,
            requested_tokens,
            claim: None,
            resource_wait: ResourceWait::default(),
            enqueued_at: Instant::now(),
            ttft: TtftClock::default(),
            held: false,
            order: None,
            overtaken: 0,
            stored_prefix: std::cell::Cell::new(None),
            coalesce: None,
            coalesce_exhausted: false,
            fallback_cmd: None,
            pool_grow_baseline: None,
        }
    }
}

fn block_aligned_shared_prefix(a: &[u32], b: &[u32], block_size: u32) -> u32 {
    if block_size == 0 {
        return 0;
    }
    let max_strict = a.len().min(b.len()).saturating_sub(1);
    if max_strict < block_size as usize {
        return 0;
    }
    let lcp = a[..max_strict]
        .iter()
        .zip(&b[..max_strict])
        .take_while(|(x, y)| x == y)
        .count();
    let lcp_u32 = u32::try_from(lcp).unwrap_or(u32::MAX);
    (lcp_u32 / block_size) * block_size
}

struct PreparedDecodeRow {
    plan_index: usize,
    seq_id: SeqId,
    token_id: u32,
    terminal: bool,
    at_length: bool,
    stops_at_eos: bool,
    cancelled: bool,
    repetition: Option<&'static str>,
    observer_stopped: bool,
    batch_index: Option<usize>,
}

pub struct HybridStepExecutor<'a, B: HybridSchedulerBackend> {
    inner: &'a mut B,
}

impl<B: HybridSchedulerBackend> HybridStepExecutor<'_, B> {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new(inner: &mut B) -> HybridStepExecutor<'_, B> {
        HybridStepExecutor { inner }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(inner: &mut B) -> HybridStepExecutor<'_, B> {
        HybridStepExecutor { inner }
    }

    /// A row's work is its request's (Splash `Engine::stateClaim`): what it
    /// publishes claims with its rank and rights.
    #[cfg(not(feature = "test-hooks"))]
    fn request_scope(turn: &TurnState<ScheduledTurn<B::PrefixState>>) -> Option<Scope> {
        Self::request_scope_inner(turn)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn request_scope(turn: &TurnState<ScheduledTurn<B::PrefixState>>) -> Option<Scope> {
        Self::request_scope_inner(turn)
    }

    fn request_scope_inner(turn: &TurnState<ScheduledTurn<B::PrefixState>>) -> Option<Scope> {
        turn.payload
            .claim
            .as_ref()
            .map(|claim| Scope::enter(claim.claim()))
    }

    #[cfg(not(feature = "test-hooks"))]
    fn blocked(row: &engine::scheduler::StepRow) -> RowStepResult {
        Self::blocked_inner(row)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn blocked(row: &engine::scheduler::StepRow) -> RowStepResult {
        Self::blocked_inner(row)
    }

    fn blocked_inner(row: &engine::scheduler::StepRow) -> RowStepResult {
        RowStepResult {
            seq_id: row.seq_id,
            num_computed_tokens: 0,
            generated_token: None,
            speculative: None,
            finished: false,
            allocation_blocked: true,
            prefill_micros: 0,
            prefill_in_flight: false,
        }
    }

    fn elapsed_micros(started: Instant) -> u64 {
        started
            .elapsed()
            .as_micros()
            .try_into()
            .unwrap_or(u64::MAX)
            .max(1)
    }

    fn fail(
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        row: &engine::scheduler::StepRow,
        error: Error,
    ) -> RowStepResult {
        turn.payload.allocation_failed |= is_paged_allocation_blocked(&error.reason);
        turn.payload.failure = Some(error);
        Self::end_row(turn, row)
    }

    fn fail_row(
        &self,
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        row: &engine::scheduler::StepRow,
        error: Error,
    ) -> RowStepResult {
        turn.payload.allocation_failed |= self.inner.is_kv_capacity_error(&error);
        Self::fail(turn, row, error)
    }

    fn end_row(
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        row: &engine::scheduler::StepRow,
    ) -> RowStepResult {
        turn.payload.profiler.snapshot_memory_after();
        turn.payload.profiler.report();
        RowStepResult {
            seq_id: row.seq_id,
            num_computed_tokens: row.num_tokens,
            generated_token: None,
            speculative: None,
            finished: true,
            allocation_blocked: false,
            prefill_micros: 0,
            prefill_in_flight: false,
        }
    }

    fn stream_token(
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        token_id: u32,
        is_reasoning: bool,
    ) {
        let payload = &mut turn.payload;
        let text = payload.tokenizer.step_decode_stream_owned(
            token_id,
            payload.stream_skip_special,
            &mut payload.decode_ids,
            &mut payload.decode_prefix,
            &mut payload.decode_prefix_index,
            &payload.generated_tokens,
            payload.streamed_text_len,
        );
        payload.streamed_text_len = payload.streamed_text_len.saturating_add(text.len());
        if let (Some(sink), Some(emitter)) = (payload.response.sink(), payload.emitter.as_mut()) {
            emitter.on_token_id(
                token_id,
                &text,
                is_reasoning,
                payload.params.include_reasoning,
                sink,
            );
        }
    }

    fn execute_prefill(
        &mut self,
        row: &engine::scheduler::StepRow,
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        pass_ms: Option<u32>,
    ) -> Result<(RowStepResult, u64)> {
        if row.cancel_snapshot {
            if stop_vacates(turn) {
                return Ok((Self::end_row(turn, row), 0));
            }
            return Ok((
                Self::fail(
                    turn,
                    row,
                    Error::from_reason(engine::session::CHAT_SESSION_CANCELLED),
                ),
                0,
            ));
        }
        let start = row.token_start as usize;
        let end = start.saturating_add(row.num_tokens as usize);
        let source_len = turn
            .payload
            .preemption_replay
            .as_ref()
            .map_or(turn.payload.prompt_tokens.len(), |replay| {
                replay.tokens.len()
            });
        if end > source_len {
            return Ok((
                Self::fail(
                    turn,
                    row,
                    Error::from_reason(format!(
                        "{} scheduler prefill slice exceeds prompt",
                        B::SCHEDULER_NAME
                    )),
                ),
                0,
            ));
        }
        if let Err(error) = self.inner.activate_paged_seq(row.seq_id) {
            if self.inner.is_kv_capacity_error(&error) {
                return Ok((Self::blocked(row), 0));
            }
            return Ok((self.fail_row(turn, row, error), 0));
        }
        self.inner
            .set_turn_cancel_flag(turn.cancelled.as_ref().map(Arc::clone));
        let started = Instant::now();
        turn.payload.profiler.begin_prefill();
        let cached_prefix = turn.payload.preemption_replay.as_ref().map_or(
            turn.payload.prefix.effective_cached_prefix_len(),
            |replay| replay.cached_prefix as usize,
        );
        let first_chunk = start == cached_prefix;
        // A unit a pass started did its once-only work on that pass.
        let unit_started = turn.prefill_unit == Some((row.token_start, row.num_tokens));
        let budget_ms = pass_ms.filter(|_| turn.prefill_passes).map(f64::from);
        let progress = turn
            .payload
            .response
            .sink()
            .and_then(|sink| sink.progress());
        if first_chunk
            && !unit_started
            && let Some(progress) = progress
        {
            progress.begin_prefill(
                source_len.saturating_sub(cached_prefix) as u32,
                cached_prefix as u32,
            );
        }
        if first_chunk && !unit_started && turn.payload.scheduled_speculation.is_some() {
            match self
                .inner
                .begin_scheduled_speculation(row.seq_id, start as u32)
            {
                Ok(true) => {}
                Ok(false) => {
                    self.inner.release_scheduled_speculation(row.seq_id);
                    turn.payload.scheduled_speculation = None;
                    turn.decode_draft_allowance = 0;
                    turn.recurrent_state_bytes = self.inner.recurrent_state_bytes();
                    turn.scheduled_state_bytes = 0;
                }
                Err(error) => return Ok((Self::fail(turn, row, error), 0)),
            }
        }
        let source = turn
            .payload
            .preemption_replay
            .as_ref()
            .map_or(turn.payload.prompt_tokens.as_slice(), |replay| {
                replay.tokens.as_slice()
            });
        let suppress_sample = turn
            .payload
            .preemption_replay
            .as_ref()
            .is_some_and(|replay| replay.suppress_sample);
        let pass_result = self.inner.run_scheduled_prefill_pass(
            row.seq_id,
            source,
            &turn.payload.prefix,
            start,
            end,
            turn.payload.generation_stream,
            first_chunk,
            budget_ms,
        );
        // Drain measured host I/O wait (e.g. offloaded PLE pread+decode) once right
        // after the pass so we can exclude it from GPU `own_prefill_us` while
        // still forwarding the exact same `row_io_wait` to `StepResult`.
        let row_io_wait = self.inner.take_last_prefill_host_io_wait_micros();
        self.downgrade_missing_draft_owner(turn);
        let logits = match pass_result {
            Ok(ScheduledPrefillPass::Done(logits)) => logits,
            Ok(ScheduledPrefillPass::Paused) => {
                turn.payload.profiler.end_prefill();
                let prefill_micros = Self::elapsed_micros(started);
                let own_gpu_micros = prefill_micros.saturating_sub(row_io_wait);
                if let Some(progress) = turn
                    .payload
                    .response
                    .sink()
                    .and_then(|sink| sink.progress())
                {
                    let own_delta = if suppress_sample { 0 } else { own_gpu_micros };
                    if let Some(done) = self.inner.prefill_rows_done(row.seq_id) {
                        progress.advance_prefill_with_own_us(
                            (start + done as usize).saturating_sub(cached_prefix) as u32,
                            own_delta,
                        );
                    } else {
                        progress.add_own_prefill_us(own_delta);
                    }
                }
                return Ok((
                    RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: 0,
                        generated_token: None,
                        speculative: None,
                        finished: false,
                        allocation_blocked: false,
                        prefill_micros,
                        prefill_in_flight: true,
                    },
                    row_io_wait,
                ));
            }
            Err(error) if self.inner.is_kv_capacity_error(&error) => {
                turn.payload.profiler.end_prefill();
                return Ok((Self::blocked(row), row_io_wait));
            }
            Err(error) => {
                turn.payload.profiler.end_prefill();
                // A stop that lands inside a replay slice cancels the slice
                // from the live flag; the turn still ends `Stop` on what it
                // generated (Splash `Engine::stop` → `settle`).
                if failed_slice_vacates(turn, &error) {
                    return Ok((Self::end_row(turn, row), row_io_wait));
                }
                return Ok((self.fail_row(turn, row, error), row_io_wait));
            }
        };
        turn.payload.profiler.end_prefill();
        if end < source_len {
            if !self.inner.prefill_slice_already_synchronized()
                && let Err(error) = synchronize_and_maybe_clear_cache_checked(
                    turn.payload.generation_stream,
                    "scheduled_prefill_slice",
                )
            {
                self.inner
                    .on_scheduled_prefill_sync_failed(turn.payload.generation_stream);
                return Ok((Self::fail(turn, row, error), row_io_wait));
            }
            let prefill_micros = Self::elapsed_micros(started);
            let own_gpu_micros = prefill_micros.saturating_sub(row_io_wait);
            if let Some(progress) = turn
                .payload
                .response
                .sink()
                .and_then(|sink| sink.progress())
            {
                progress.advance_prefill_with_own_us(
                    end.saturating_sub(cached_prefix) as u32,
                    if suppress_sample { 0 } else { own_gpu_micros },
                );
            }
            return Ok((
                RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: row.num_tokens,
                    generated_token: None,
                    speculative: None,
                    finished: false,
                    allocation_blocked: false,
                    prefill_micros,
                    prefill_in_flight: false,
                },
                row_io_wait,
            ));
        }
        if suppress_sample {
            if !self.inner.prefill_slice_already_synchronized()
                && let Err(error) = synchronize_and_maybe_clear_cache_checked(
                    turn.payload.generation_stream,
                    "scheduled_replay_slice",
                )
            {
                self.inner
                    .on_scheduled_prefill_sync_failed(turn.payload.generation_stream);
                return Ok((Self::fail(turn, row, error), row_io_wait));
            }
            turn.payload.preemption_replay = None;
            return Ok((
                RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: row.num_tokens,
                    generated_token: None,
                    speculative: None,
                    finished: false,
                    allocation_blocked: false,
                    prefill_micros: Self::elapsed_micros(started),
                    prefill_in_flight: false,
                },
                row_io_wait,
            ));
        }
        turn.payload.preemption_replay = None;
        let Some(logits) = logits else {
            return Ok((
                Self::fail(
                    turn,
                    row,
                    Error::from_reason(format!(
                        "{} final prefill slice produced no logits",
                        B::SCHEDULER_NAME
                    )),
                ),
                row_io_wait,
            ));
        };
        let logits = match engine::penalties::apply_all_penalties_with_prompt_len(
            logits,
            &turn.token_history,
            turn.initial_prompt_tokens,
            &turn.payload.params,
        )
        .and_then(|logits| {
            engine::penalties::apply_suppressed_open_token(logits, &turn.payload.reasoning_tracker)
        }) {
            Ok(logits) => logits,
            Err(error) => return Ok((Self::fail(turn, row, error), row_io_wait)),
        };
        let config = turn.payload.params.sampling_config;
        let sampled = if let Some(rng) = turn.payload.scheduled_speculation.as_mut()
            && !crate::sampling::is_greedy_temperature(
                config.and_then(|config| config.temperature).unwrap_or(1.0),
            ) {
            match try_sample_first_token_device_rows(&logits, config, rng) {
                Ok(Some(token)) => Ok(token),
                Ok(None) => crate::sampling::sampling_distribution(&logits, config)
                    .and_then(|distribution| distribution.astype(crate::array::DType::Float32))
                    .and_then(one_sampling_row)
                    .and_then(|distribution| {
                        crate::sampling::sample_dense_distribution_array(&distribution, rng)
                    }),
                Err(error) => Err(error),
            }
        } else {
            sample(&logits, config)
        };
        let mut sampled = match sampled {
            Ok(sampled) => sampled,
            Err(error) => return Ok((Self::fail(turn, row, error), row_io_wait)),
        };
        if let Err(error) = turn
            .payload
            .reasoning_tracker
            .enforce_next_token(&mut sampled)
        {
            return Ok((Self::fail(turn, row, error), row_io_wait));
        }
        let sample_eval_res =
            MxArray::eval_arrays_with_context(&[&sampled], "scheduled_prefill_sample");
        let sync_res = match sample_eval_res {
            Ok(()) => {
                if crate::accelerator::active_backend()
                    == crate::accelerator::ActiveBackend::CudaGpu
                    && !crate::accelerator::supports_secondary_gpu_streams()
                {
                    // Single-stream CUDA: synchronous `eval_arrays` on `sampled`
                    // already drained the sole GPU stream through the last
                    // enqueued prefill + sample op; preserve prefill cache-trim
                    // cadence without a redundant `cudaStreamSynchronize`.
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                    Ok(())
                } else {
                    synchronize_and_maybe_clear_cache_checked(
                        turn.payload.generation_stream,
                        "scheduled_prefill_sample_sync",
                    )
                }
            }
            Err(error) => {
                crate::array::clear_cache();
                Err(error)
            }
        };
        if let Err(error) = sync_res {
            self.inner
                .on_scheduled_prefill_sync_failed(turn.payload.generation_stream);
            return Ok((Self::fail(turn, row, error), row_io_wait));
        }
        let prefill_micros = Self::elapsed_micros(started);
        let own_gpu_micros = prefill_micros.saturating_sub(row_io_wait);
        if let Some(progress) = turn
            .payload
            .response
            .sink()
            .and_then(|sink| sink.progress())
        {
            progress.first_token_with_own_us(own_gpu_micros);
            turn.payload.profiler.note_progress_first_token();
        }
        if turn.payload.params.max_new_tokens == 0 {
            turn.payload.clock.token_event();
            if turn.payload.params.report_performance || turn.payload.params.perf_metrics {
                turn.payload.first_token_instant = Some(Instant::now());
            }
            turn.payload.profiler.snapshot_memory_after();
            turn.payload.profiler.report();
            return Ok((
                RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: row.num_tokens,
                    generated_token: None,
                    speculative: None,
                    finished: true,
                    allocation_blocked: false,
                    prefill_micros,
                    prefill_in_flight: false,
                },
                row_io_wait,
            ));
        }
        let token = match sampled.item_at_int32(0) {
            Ok(token) if token >= 0 => token as u32,
            Ok(_) => {
                return Ok((
                    Self::fail(
                        turn,
                        row,
                        Error::from_reason("prefill sampling has no valid probability mass"),
                    ),
                    row_io_wait,
                ));
            }
            Err(error) => return Ok((Self::fail(turn, row, error), row_io_wait)),
        };
        Ok((
            RowStepResult {
                seq_id: row.seq_id,
                num_computed_tokens: row.num_tokens,
                generated_token: Some(token),
                speculative: None,
                finished: false,
                allocation_blocked: false,
                prefill_micros,
                prefill_in_flight: false,
            },
            row_io_wait,
        ))
    }

    fn finish_decode_row(
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        row: &PreparedDecodeRow,
        is_reasoning: bool,
    ) {
        turn.payload.clock.token_event();
        turn.payload.profiler.mark_first_token();
        turn.payload.last_is_reasoning = is_reasoning;
        if B::CANCEL_PRECEDES_EOS && row.cancelled {
            turn.payload.finish_reason = String::from("cancelled");
        } else if row.stops_at_eos && !B::STREAM_EOS_TOKEN {
            turn.payload.finish_reason = String::from("stop");
        } else if row.cancelled {
            turn.payload.finish_reason = String::from("cancelled");
        } else {
            if turn.payload.response.sink().is_some() {
                Self::stream_token(turn, row.token_id, is_reasoning);
            }
            if row.observer_stopped || row.stops_at_eos {
                turn.payload.finish_reason = String::from("stop");
            } else if let Some(reason) = row.repetition {
                turn.payload.finish_reason = reason.to_string();
            }
        }
        // The prefill-sampled token is emitted only here, one decode forward
        // later; stamping TTFT at the sample hides that forward (seconds on a
        // cold request) inside decode time.
        if (turn.payload.params.report_performance || turn.payload.params.perf_metrics)
            && turn.payload.first_token_instant.is_none()
        {
            turn.payload.first_token_instant = Some(Instant::now());
        }
    }

    fn prepare_sample_next(
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        mut logits: MxArray,
    ) -> Result<engine::batch_sampling::PendingSample> {
        let sampled = if let Some(forced) = turn.payload.reasoning_tracker.take_forced_token() {
            MxArray::from_int32(&[forced as i32], &[1])?
        } else {
            turn.payload.profiler.begin("rep_penalty");
            logits = engine::penalties::apply_all_penalties_with_prompt_len(
                logits,
                &turn.token_history,
                turn.initial_prompt_tokens,
                &turn.payload.params,
            )?;
            logits = engine::penalties::apply_suppressed_open_token(
                logits,
                &turn.payload.reasoning_tracker,
            )?;
            turn.payload.profiler.end();
            turn.payload.profiler.begin("sample");
            let sampled = sample(&logits, turn.payload.params.sampling_config)?;
            turn.payload.profiler.end();
            sampled
        };
        Ok(engine::batch_sampling::PendingSample {
            token: sampled,
            logits,
        })
    }

    fn prepare_decode_rows(
        plan: &StepPlan,
        running: &mut [TurnState<ScheduledTurn<B::PrefixState>>],
    ) -> Result<(
        Vec<PreparedDecodeRow>,
        Vec<(usize, RowStepResult)>,
        Vec<(SeqId, u32)>,
    )> {
        let mut work = Vec::new();
        let mut early = Vec::new();
        let mut batch = Vec::new();
        for (plan_index, planned) in plan
            .rows
            .iter()
            .enumerate()
            .filter(|(_, row)| row.kind == StepKind::Decode)
        {
            let turn = running
                .iter_mut()
                .find(|turn| turn.seq_id == planned.seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "{} scheduler planned missing decode sequence {}",
                        B::SCHEDULER_NAME,
                        planned.seq_id
                    ))
                })?;
            let Some(&token_id) = turn.token_history.last() else {
                early.push((
                    plan_index,
                    Self::fail(
                        turn,
                        planned,
                        Error::from_reason("scheduler decode row has no current token"),
                    ),
                ));
                continue;
            };
            turn.payload.generated_tokens.push(token_id);
            let stops_at_eos =
                token_id == turn.payload.eos_id || turn.payload.extra_eos_ids.contains(&token_id);
            let repetition = check_repetition_cutoff(
                &turn.payload.generated_tokens,
                turn.payload.params.max_consecutive_tokens,
                turn.payload.params.max_ngram_repeats,
                turn.payload.params.ngram_size,
            );
            let observer_stopped = !planned.cancel_snapshot
                && !(stops_at_eos && !B::STREAM_EOS_TOKEN)
                && turn
                    .payload
                    .turn_token_observer
                    .as_mut()
                    .is_some_and(|observer| observer.observe_token_id(token_id));
            let terminal =
                stops_at_eos || planned.cancel_snapshot || repetition.is_some() || observer_stopped;
            let at_length = turn.payload.generated_tokens.len()
                >= turn.payload.params.max_new_tokens.max(0) as usize;
            // GDN state is not rewindable. A terminal/length token is never
            // forwarded merely to materialize K/V.
            let batch_index = (!terminal && !at_length).then(|| {
                let index = batch.len();
                batch.push((planned.seq_id, token_id));
                index
            });
            work.push(PreparedDecodeRow {
                plan_index,
                seq_id: planned.seq_id,
                token_id,
                terminal,
                at_length,
                stops_at_eos,
                cancelled: planned.cancel_snapshot,
                repetition,
                observer_stopped,
                batch_index,
            });
        }
        Ok((work, early, batch))
    }

    fn execute_decode_rows(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<ScheduledTurn<B::PrefixState>>],
    ) -> Result<(Vec<(usize, RowStepResult)>, usize, usize)> {
        if running.iter().any(|turn| {
            turn.payload.scheduled_speculation.is_some() || turn.payload.pending_token_emitted
        }) {
            return self.execute_speculative_rows(plan, running);
        }
        let (work, mut results, batch_rows) = Self::prepare_decode_rows(plan, running)?;
        let executed_decode_batch = batch_rows.len();
        crate::array::maybe_clear_cache_for_paged_step(plan.global_step as i32);
        for row in &work {
            if row.batch_index.is_some() {
                let turn = running
                    .iter_mut()
                    .find(|turn| turn.seq_id == row.seq_id)
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "{} decode sequence {} disappeared before forward",
                            B::SCHEDULER_NAME,
                            row.seq_id
                        ))
                    })?;
                turn.payload.profiler.begin("forward");
            }
        }
        let mut pre_any_suppressed_open = false;
        let pre_greedy_wave = work
            .iter()
            .filter(|row| row.batch_index.is_some())
            .map(|row| {
                let turn = running
                    .iter()
                    .find(|turn| turn.seq_id == row.seq_id)
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "{} decode sequence {} disappeared before forward",
                            B::SCHEDULER_NAME,
                            row.seq_id
                        ))
                    })?;
                if turn
                    .payload
                    .reasoning_tracker
                    .suppressed_open_token()
                    .is_some()
                {
                    pre_any_suppressed_open = true;
                }
                Ok((
                    &turn.payload.params,
                    turn.payload.reasoning_tracker.ending_after(row.token_id),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let use_greedy_decode = !batch_rows.is_empty()
            && self.inner.supports_greedy_scheduled_decode()
            && !pre_any_suppressed_open
            && engine::batch_sampling::can_batch_greedy_wave(pre_greedy_wave);
        let logits = if batch_rows.is_empty() {
            Ok(None)
        } else if use_greedy_decode {
            let _stream_context = StreamContext::new(Stream::default(DeviceType::Gpu));
            self.inner
                .run_scheduled_decode_greedy(&batch_rows)
                .and_then(|tokens| {
                    self.inner.finish_scheduled_decode_batch(&batch_rows)?;
                    Ok(Some(tokens))
                })
        } else {
            let _stream_context = StreamContext::new(Stream::default(DeviceType::Gpu));
            self.inner
                .run_paged_decode_step_batched(&batch_rows)
                .and_then(|logits| {
                    self.inner.finish_scheduled_decode_batch(&batch_rows)?;
                    Ok(Some(logits))
                })
        };
        for row in &work {
            let turn = running
                .iter_mut()
                .find(|turn| turn.seq_id == row.seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "{} decode sequence {} disappeared after forward",
                        B::SCHEDULER_NAME,
                        row.seq_id
                    ))
                })?;
            if row.batch_index.is_some() {
                turn.payload.profiler.end();
            }
            // Count the current token before either sampling path chooses the
            // next one. Blocked forwards retry this token, so leave their
            // reasoning state untouched until the forward succeeds.
            if row.batch_index.is_none() || logits.is_ok() {
                turn.payload.last_is_reasoning =
                    turn.payload.reasoning_tracker.observe_token(row.token_id);
            }
        }
        let mut any_suppressed_open = false;
        let greedy_wave = work
            .iter()
            .filter(|row| row.batch_index.is_some())
            .map(|row| {
                let turn = running
                    .iter()
                    .find(|turn| turn.seq_id == row.seq_id)
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "{} decode sequence {} disappeared before sampling",
                            B::SCHEDULER_NAME,
                            row.seq_id
                        ))
                    })?;
                if turn
                    .payload
                    .reasoning_tracker
                    .suppressed_open_token()
                    .is_some()
                {
                    any_suppressed_open = true;
                }
                Ok((
                    &turn.payload.params,
                    turn.payload.reasoning_tracker.ending(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let sampled_forward = greedy_wave.iter().all(|(_, forced)| !forced);
        let greedy_tokens = match &logits {
            Ok(Some(tokens)) if use_greedy_decode => {
                let tokens_i32 = if tokens.dtype().ok() == Some(crate::array::DType::Int32) {
                    Ok(tokens.clone())
                } else {
                    tokens.astype(crate::array::DType::Int32)
                };
                tokens_i32.and_then(|tokens_i32| {
                    let expected = batch_rows.len();
                    let actual = tokens_i32.size()? as usize;
                    if actual != expected {
                        return Err(Error::from_reason(format!(
                            "{} scheduled greedy decode returned {actual} tokens for {expected} rows",
                            B::SCHEDULER_NAME
                        )));
                    }
                    MxArray::eval_arrays_with_context(&[&tokens_i32], "scheduled_greedy_sampling")?;
                    let vals = tokens_i32.to_int32()?;
                    if vals.len() != expected {
                        return Err(Error::from_reason(format!(
                            "{} scheduled greedy decode readback returned {} tokens for {expected} rows",
                            B::SCHEDULER_NAME,
                            vals.len()
                        )));
                    }
                    Ok(Some(vals.iter().map(|&token| token as u32).collect()))
                })
            }
            Ok(Some(logits))
                if !any_suppressed_open
                    && engine::batch_sampling::can_batch_greedy_wave(greedy_wave) =>
            {
                engine::batch_sampling::batch_greedy_tokens_or_fallback(logits)
            }
            _ => Ok(None),
        };
        let executed_greedy_epilogue_batch = greedy_tokens
            .as_ref()
            .ok()
            .and_then(Option::as_ref)
            .map_or(0, Vec::len);
        let mut sampling_eval_time = None;
        let mut next_tokens: Vec<_> = if let Err(error) = &greedy_tokens {
            batch_rows
                .iter()
                .map(|_| Some(Err(Error::from_reason(error.reason.clone()))))
                .collect()
        } else if let Ok(Some(tokens)) = greedy_tokens {
            tokens.into_iter().map(|token| Some(Ok(token))).collect()
        } else if let Ok(Some(logits)) = &logits {
            let mut pending = Vec::with_capacity(batch_rows.len());
            for row in &work {
                let Some(index) = row.batch_index else {
                    continue;
                };
                debug_assert_eq!(index, pending.len());
                let turn = running
                    .iter_mut()
                    .find(|turn| turn.seq_id == row.seq_id)
                    .ok_or_else(|| {
                        Error::from_reason("decode sequence disappeared before sampling")
                    })?;
                let sample = logits
                    .slice_axis(0, index as i64, index as i64 + 1)
                    .and_then(|row| row.squeeze(Some(&[1])))
                    .and_then(|logits| Self::prepare_sample_next(turn, logits));
                pending.push(sample);
            }
            let started = running
                .iter()
                .any(|turn| turn.payload.profiler.is_enabled())
                .then(Instant::now);
            let sampled = engine::batch_sampling::evaluate_pending_samples(pending);
            sampling_eval_time = started.map(|t| t.elapsed());
            sampled.into_iter().map(Some).collect()
        } else {
            Vec::new()
        };
        self.inner.observe_scheduled_decode_batch(
            sampled_forward
                && !next_tokens.is_empty()
                && next_tokens.iter().all(|token| matches!(token, Some(Ok(_)))),
        );
        for row in work {
            let planned = plan.rows.get(row.plan_index).ok_or_else(|| {
                Error::from_reason(format!(
                    "{} decode result index {} exceeds the step plan",
                    B::SCHEDULER_NAME,
                    row.plan_index
                ))
            })?;
            let turn = running
                .iter_mut()
                .find(|turn| turn.seq_id == row.seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "{} decode sequence {} disappeared before result handling",
                        B::SCHEDULER_NAME,
                        row.seq_id
                    ))
                })?;
            let next = match (&logits, row.batch_index) {
                (Err(error), Some(_)) if self.inner.is_kv_capacity_error(error) => {
                    let rolled_back = turn.payload.generated_tokens.pop();
                    debug_assert_eq!(rolled_back, Some(row.token_id));
                    if rolled_back.is_some()
                        && let Some(observer) = turn.payload.turn_token_observer.as_mut()
                    {
                        observer.rollback_last_token();
                    }
                    results.push((row.plan_index, Self::blocked(planned)));
                    continue;
                }
                (Err(error), Some(_)) => {
                    results.push((
                        row.plan_index,
                        self.fail_row(turn, planned, Error::from_reason(error.reason.clone())),
                    ));
                    continue;
                }
                (Ok(Some(_)), Some(index)) => {
                    match next_tokens.get_mut(index).and_then(Option::take) {
                        Some(Ok(token)) => Some(token),
                        Some(Err(error)) => {
                            results.push((row.plan_index, Self::fail(turn, planned, error)));
                            continue;
                        }
                        None => {
                            return Err(Error::from_reason(format!(
                                "{} sampling omitted batch row {index}",
                                B::SCHEDULER_NAME,
                            )));
                        }
                    }
                }
                _ => None,
            };
            if row.batch_index.is_some()
                && let Some(elapsed) = sampling_eval_time
            {
                // Each request waited on the same wave. This is per-request
                // latency, not additive GPU time across the batch.
                turn.payload
                    .profiler
                    .record_duration("sample_eval", elapsed);
            }
            turn.payload.profiler.step();
            Self::finish_decode_row(turn, &row, turn.payload.last_is_reasoning);
            let finished = row.terminal || row.at_length;
            if finished {
                turn.payload.profiler.snapshot_memory_after();
                turn.payload.profiler.report();
            }
            results.push((
                row.plan_index,
                RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: planned.num_tokens,
                    generated_token: (!finished).then_some(next).flatten(),
                    speculative: None,
                    finished,
                    allocation_blocked: false,
                    prefill_micros: 0,
                    prefill_in_flight: false,
                },
            ));
        }
        Ok((
            results,
            executed_decode_batch,
            executed_greedy_epilogue_batch,
        ))
    }

    /// Speculatively arm host async PLE decode for the leading unstarted
    /// prefill slice BEFORE this step's decode wave executes so SSD I/O +
    /// NEON decode overlaps with the ~15–40 ms GPU decode wave.
    ///
    /// - Priority 1: first non-cancelled `StepKind::Prefill` row in `plan.rows`.
    ///   If its unit has NOT started yet (`turn.prefill_unit != Some((start, rows))`),
    ///   pre-arm `[row.token_start .. row.token_start + row.num_tokens)`.
    ///   Always returns immediately (even when `unit_started`) so a paused
    ///   resumable pass's already-armed Chunk `N+1` PLE is never displaced.
    /// - Priority 2: when `plan.rows` has no non-cancelled prefill row (e.g.
    ///   deferred by `decode_debt_ms` or `prefix_owed`), bail if any active
    ///   running prefill turn already holds an in-flight paused `prefill_unit`
    ///   (preserving its Chunk `N+1` PLE); otherwise pick the leading ready
    ///   prefill turn under `leads_before` ordering and pre-arm its next slice.
    fn prearm_pending_prefill_ple(
        &mut self,
        plan: &StepPlan,
        running: &[TurnState<ScheduledTurn<B::PrefixState>>],
    ) {
        if let Some(row) = plan
            .rows
            .iter()
            .find(|row| row.kind == StepKind::Prefill && !row.cancel_snapshot)
        {
            if let Some(turn) = running.iter().find(|turn| turn.seq_id == row.seq_id) {
                let unit_started = turn.prefill_unit == Some((row.token_start, row.num_tokens));
                if !unit_started {
                    let source = turn
                        .payload
                        .preemption_replay
                        .as_ref()
                        .map_or(turn.payload.prompt_tokens.as_slice(), |replay| {
                            replay.tokens.as_slice()
                        });
                    let start = row.token_start as usize;
                    let end = start.saturating_add(row.num_tokens as usize);
                    if end <= source.len() && end > start + 1 {
                        self.inner
                            .prearm_scheduled_prefill_ple(row.seq_id, source, start, end);
                    }
                }
            }
            return;
        }

        let is_ready_prefill = |turn: &&TurnState<ScheduledTurn<B::PrefixState>>| -> bool {
            turn.status == TurnStatus::Running
                && turn.num_computed_tokens < turn.prompt_tokens
                && turn.num_tokens > turn.num_computed_tokens
                && !turn.cancel_snapshot
                && !turn.stream_paused
        };
        if running
            .iter()
            .filter(is_ready_prefill)
            .any(|turn| turn.prefill_unit.is_some())
        {
            return;
        }
        let Some(leader) = running.iter().filter(is_ready_prefill).min_by(|a, b| {
            let a_overdue = a.overtaken >= engine::scheduler::MAX_OVERTAKES;
            let b_overdue = b.overtaken >= engine::scheduler::MAX_OVERTAKES;
            b_overdue
                .cmp(&a_overdue)
                .then_with(|| {
                    if a_overdue {
                        std::cmp::Ordering::Equal
                    } else {
                        let a_rem = a.prompt_tokens.saturating_sub(a.num_computed_tokens);
                        let b_rem = b.prompt_tokens.saturating_sub(b.num_computed_tokens);
                        a_rem.cmp(&b_rem)
                    }
                })
                .then_with(|| a.arrival_order().cmp(&b.arrival_order()))
        }) else {
            return;
        };
        let source = leader
            .payload
            .preemption_replay
            .as_ref()
            .map_or(leader.payload.prompt_tokens.as_slice(), |replay| {
                replay.tokens.as_slice()
            });
        let start = leader.num_computed_tokens as usize;
        let end = if leader.exact_prefill_breaks || leader.whole_prompt_prefill {
            leader
                .pinned_prefill_breaks
                .iter()
                .copied()
                .find(|&b| b > leader.num_computed_tokens)
                .unwrap_or(leader.prompt_tokens) as usize
        } else {
            start
                .saturating_add(PREFILL_CHUNK_ROWS as usize)
                .min(leader.prompt_tokens as usize)
        };
        if end <= source.len() && end > start + 1 {
            self.inner
                .prearm_scheduled_prefill_ple(leader.seq_id, source, start, end);
        }
    }
}

impl<B: HybridSchedulerBackend> StepExecutor<ScheduledTurn<B::PrefixState>>
    for HybridStepExecutor<'_, B>
{
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<ScheduledTurn<B::PrefixState>>],
    ) -> std::result::Result<StepResult, Self::Error> {
        let mut rows = Vec::with_capacity(plan.rows.len());
        rows.resize_with(plan.rows.len(), || None);
        let has_decode = plan.rows.iter().any(|row| row.kind == StepKind::Decode);
        if plan
            .rows
            .iter()
            .any(|row| row.kind == StepKind::Decode && !row.cancel_snapshot)
        {
            self.prearm_pending_prefill_ple(plan, running);
        }
        let decode_started = has_decode.then(Instant::now);
        let (decode_results, executed_decode_batch, executed_greedy_epilogue_batch) =
            self.execute_decode_rows(plan, running)?;
        let decode_wall_micros = decode_started.map_or(0, Self::elapsed_micros);
        let mut prefill_started = None;
        let mut prefill_io_wait_micros = 0u64;
        let batched_decode_blocked = decode_results
            .iter()
            .any(|(_, result)| result.allocation_blocked);
        for (index, result) in decode_results {
            rows[index] = Some(result);
        }
        for (index, planned) in plan.rows.iter().enumerate() {
            if rows[index].is_some() {
                continue;
            }
            let turn = running
                .iter_mut()
                .find(|turn| turn.seq_id == planned.seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "{} scheduler planned missing sequence {}",
                        B::SCHEDULER_NAME,
                        planned.seq_id
                    ))
                })?;
            let _request = Self::request_scope(turn);
            prefill_started.get_or_insert_with(Instant::now);
            let (row_result, row_io_wait) = self
                .execute_prefill(planned, turn, plan.prefill_pass_ms)
                .unwrap_or_else(|error| {
                    let io_wait = self.inner.take_last_prefill_host_io_wait_micros();
                    (Self::fail(turn, planned, error), io_wait)
                });
            if !row_result.allocation_blocked && row_result.prefill_micros > 0 {
                prefill_io_wait_micros = prefill_io_wait_micros.saturating_add(row_io_wait);
            }
            rows[index] = Some(row_result);
        }
        let prefill_wall_micros = prefill_started.map_or(0, Self::elapsed_micros);
        let prefill_io_wait_micros = prefill_io_wait_micros.min(prefill_wall_micros);
        Ok(StepResult {
            rows: rows
                .into_iter()
                .enumerate()
                .map(|(index, row)| {
                    row.ok_or_else(|| {
                        Error::from_reason(format!(
                            "{} scheduler produced no result for plan row {index}",
                            B::SCHEDULER_NAME
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            executed_decode_batch: if batched_decode_blocked {
                0
            } else {
                executed_decode_batch
            },
            executed_greedy_epilogue_batch: if batched_decode_blocked {
                0
            } else {
                executed_greedy_epilogue_batch
            },
            rows_alloc_evicted: running
                .iter()
                .filter(|turn| turn.payload.allocation_failed)
                .count() as u32,
            prefill_wall_micros,
            prefill_io_wait_micros,
            decode_wall_micros,
        })
    }
}

/// A step's claims: each plan row's grant, and the bytes admitted for the
/// lazy allocations its eval makes, held until the step has run.
pub struct StepClaims {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) grants: Vec<RowGrant>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub grants: Vec<RowGrant>,
    reservations: Vec<Reservation<'static>>,
}

impl StepClaims {
    pub(crate) fn granted(plan: &StepPlan) -> Self {
        Self {
            grants: vec![None; plan.rows.len()],
            reservations: Vec::new(),
        }
    }
}

mod sched_units_vis {
    use super::*;

    /// The scheduler's units (Splash's cache walk): the model's beside the
    /// idle owners' kept tables and parked rows, in one stamp order, a state
    /// first on a tie. The claimant's own owner is no unit.
    pub struct SchedUnits<'a, B: HybridSchedulerBackend> {
        pub state: &'a mut HybridSchedulerState<B>,
        pub claimant: SeqId,
        /// The prompt the claim restores through (Splash `VictimQuery::kept`).
        pub kept: &'a [u32],
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use sched_units_vis::SchedUnits;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use sched_units_vis::SchedUnits;

impl<B: HybridSchedulerBackend> SchedUnits<'_, B> {
    /// An owner's blocks count for a blocks need, its parked row for a
    /// bytes need; a need the host refused walks only what meets it in
    /// place (Splash `Cache::walkFor`). Without certain reuse a claim
    /// keeps the owners whose chains a waiting request restores.
    fn owner_units(&self, query: &VictimQuery) -> Vec<Victim> {
        let state = &*self.state;
        let host_refused = query.need.host_refused;
        let pages_only = host_refused && query.need.pages > 0;
        let adapter = state.inner.paged_adapter();
        let mut owners = state.idle_owners(self.claimant);
        if query.rights.certain_reuse != CertainReuse::All {
            let wanted = state
                .memory_governor()
                .wanted_chains(state.inner.memory_model());
            owners.retain(|&seq_id| {
                !state
                    .owner_sequences
                    .iter()
                    .find(|(_, owner_seq)| **owner_seq == seq_id)
                    .and_then(|(owner_id, _)| state.owner_states.get(owner_id))
                    .is_some_and(|owner| wanted.keeps(B::owner_tokens(owner)))
            });
        }
        let freed = if query.need.pages > 0 {
            adapter
                .map(|adapter| adapter.releasable_blocks_of(&owners))
                .unwrap_or_default()
        } else {
            HashSet::new()
        };
        owners
            .into_iter()
            .map(|seq_id| {
                let pages = adapter
                    .and_then(|adapter| adapter.block_table_for(seq_id))
                    .map_or(0, |table| {
                        table
                            .blocks()
                            .iter()
                            .filter(|block| freed.contains(&block.block_id))
                            .count() as u32
                    });
                let bytes = if pages_only || !state.inner.has_scheduled_recurrent(seq_id) {
                    0
                } else {
                    state.inner.recurrent_state_bytes()
                };
                let stamp = state.owner_stamp(seq_id);
                Victim {
                    key: LedgerKey::Owner(seq_id),
                    stamp,
                    bytes,
                    pages,
                    stage: Stage::FreeNow,
                    later: false,
                }
            })
            .filter(|unit| unit.bytes > 0 || unit.pages > 0)
            .collect()
    }
}

impl<B: HybridSchedulerBackend> VictimSource for SchedUnits<'_, B> {
    /// The model's checkpoints go first (Splash `Phase::Checkpoints`),
    /// ahead of an older idle owner; the owners join the model's stamp
    /// order.
    fn units(&self, query: &VictimQuery) -> Vec<Victim> {
        let mut owners = self.owner_units(query);
        owners.sort_by_key(|unit| unit.stamp);
        self.state
            .inner
            .victim_units(query, self.kept)
            .merge_into_units(owners)
    }

    /// An owner's take credits the measured drop in MLX's active bytes and
    /// the blocks it made takeable.
    fn take(&mut self, query: &VictimQuery, victim: &Victim) -> LedgerTaken {
        let LedgerKey::Owner(seq_id) = victim.key else {
            return self.state.inner.take_victim(query, victim, self.kept);
        };
        let takeable = |state: &HybridSchedulerState<B>| {
            state
                .inner
                .paged_adapter()
                .map_or(0, PagedKVCacheAdapter::takeable_blocks)
        };
        let active = crate::array::memory::active_memory_bytes();
        let blocks = takeable(self.state);
        if !self.state.release_owner(seq_id) {
            return LedgerTaken::default();
        }
        self.state.inner.note_idle_owner_reclaimed();
        let now_bytes = active.saturating_sub(crate::array::memory::active_memory_bytes());
        let pages = takeable(self.state).saturating_sub(blocks);
        LedgerTaken {
            outcome: if now_bytes > 0 || pages > 0 {
                crate::engine::governor::ledger::FreeOutcome::Met
            } else {
                crate::engine::governor::ledger::FreeOutcome::Short
            },
            now_bytes,
            later_bytes: 0,
            pages,
        }
    }
}

impl<B: HybridSchedulerBackend> UnitSources for SchedUnits<'_, B> {
    fn sources(&mut self) -> Vec<&mut dyn VictimSource> {
        vec![self]
    }

    fn poll_landings(&mut self) {
        self.state
            .inner
            .tick_state_disk(crate::disk_tier::state_disk::Tick::Poll);
    }
}

/// A row's step claim (Splash `growLane`): its KV to the work end, then
/// its draft state's growth, a bytes claim.
struct RowAdmission {
    kv: KvAdmission<u32>,
    state: Option<StateAdmission<'static>>,
}

impl Admission for RowAdmission {
    fn granted(&self) -> bool {
        self.kv.granted() && self.state.as_ref().is_none_or(Admission::granted)
    }

    fn failure(&self) -> Option<Failure> {
        if self.kv.granted() {
            self.state.as_ref().and_then(Admission::failure)
        } else {
            self.kv.failure()
        }
    }

    fn in_place(&self, held: u32) -> Need {
        if self.kv.granted() {
            Need::default()
        } else {
            self.kv.in_place(held)
        }
    }

    fn memory_denied(&self) -> bool {
        if self.kv.granted() {
            self.state.as_ref().is_some_and(Admission::memory_denied)
        } else {
            self.kv.memory_denied()
        }
    }

    fn blocks(&self) -> Option<BlockRefusal> {
        if self.kv.granted() {
            None
        } else {
            self.kv.blocks()
        }
    }
}

/// Splash `Cache::ensureTokens`: `seq_id`'s KV up to `end` tokens, capped
/// at the pool's capacity, as an allocation of `claim`.
fn ensure_tokens(
    adapter: Option<&mut PagedKVCacheAdapter>,
    seq_id: SeqId,
    end: u32,
    claim: ClaimRef<'_>,
) -> KvAdmission<u32> {
    let Some(adapter) = adapter else {
        return KvAdmission {
            result: Ok(0),
            refusal: None,
            failure: None,
        };
    };
    adapter.clear_refusals();
    let current = adapter.current_token_count_for(seq_id).unwrap_or(0);
    let end = end.min(adapter.max_capacity_tokens());
    let result = adapter
        .reserve_rows_for(seq_id, end.saturating_sub(current))
        .map_err(Error::from_reason);
    let refusal = if result.is_err() {
        adapter.take_block_refusal()
    } else {
        None
    };
    KvAdmission {
        result,
        refusal,
        failure: claim.governor.failure(claim.id),
    }
}

/// What a request's admission claim decided (Splash `Engine::admit`).
enum Admitted {
    /// The GDN cell's reservation, when the request had none live.
    Granted(Option<Reservation<'static>>),
    Wait,
    Fail(Error),
}

/// A running or preempted scheduled turn.
#[cfg(not(feature = "test-hooks"))]
type Turn<B> = TurnState<ScheduledTurn<<B as PagedBackend>::PrefixState>>;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub type Turn<B> = TurnState<ScheduledTurn<<B as PagedBackend>::PrefixState>>;

#[cfg(not(feature = "test-hooks"))]
type Action<B> = SchedulerAction<
    ScheduledTurn<<B as PagedBackend>::PrefixState>,
    Queued<<B as HybridSchedulerBackend>::FamilyCommand>,
    ModelCommand<<B as HybridSchedulerBackend>::FamilyCommand>,
>;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub type Action<B> = SchedulerAction<
    ScheduledTurn<<B as PagedBackend>::PrefixState>,
    Queued<<B as HybridSchedulerBackend>::FamilyCommand>,
    ModelCommand<<B as HybridSchedulerBackend>::FamilyCommand>,
>;

pub struct HybridSchedulerState<B: HybridSchedulerBackend> {
    pub inner: B,
    #[cfg(not(feature = "test-hooks"))]
    enabled: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub enabled: bool,
    #[cfg(not(feature = "test-hooks"))]
    scheduler: Scheduler<
        ScheduledTurn<B::PrefixState>,
        Queued<B::FamilyCommand>,
        ModelCommand<B::FamilyCommand>,
    >,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub scheduler: Scheduler<
        ScheduledTurn<B::PrefixState>,
        Queued<B::FamilyCommand>,
        ModelCommand<B::FamilyCommand>,
    >,
    #[cfg(not(feature = "test-hooks"))]
    pending: VecDeque<Queued<B::FamilyCommand>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub pending: VecDeque<Queued<B::FamilyCommand>>,
    #[cfg(not(feature = "test-hooks"))]
    prepared_waiting: Option<Box<PreparedTurn>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub prepared_waiting: Option<Box<PreparedTurn>>,
    /// The starts the scheduler holds back (Splash `Engine::admitQueued`'s
    /// `queue`), in submission order: they hold back nothing.
    #[cfg(not(feature = "test-hooks"))]
    held: VecDeque<Box<PreparedTurn>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub held: VecDeque<Box<PreparedTurn>>,
    #[cfg(not(feature = "test-hooks"))]
    pending_restores: HashMap<SeqId, B::RestoreTicket>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub pending_restores: HashMap<SeqId, B::RestoreTicket>,
    pub owner_sequences: HashMap<String, SeqId>,
    pub owner_states: HashMap<String, B::OwnerState>,
    /// Turn-end stamp of each idle owner's kept table, on the model's one
    /// cache clock.
    #[cfg(not(feature = "test-hooks"))]
    owner_last_used: HashMap<SeqId, u64>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub owner_last_used: HashMap<SeqId, u64>,
    /// The work end each row of the latest step claimed (Splash
    /// `Denied::workEnd`): a lane that yields resumes to its own.
    #[cfg(not(feature = "test-hooks"))]
    row_work_ends: HashMap<SeqId, u32>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub row_work_ends: HashMap<SeqId, u32>,
    /// Active follower reference counts for dynamically registered coalescing
    /// boundaries (`leader_seq -> (boundary -> follower_count)`), kept separate
    /// from each leader's own static structural `prefix_breakpoints`.
    #[cfg(not(feature = "test-hooks"))]
    shared_coalesce_breaks: HashMap<SeqId, BTreeMap<u32, u32>>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub shared_coalesce_breaks: HashMap<SeqId, BTreeMap<u32, u32>>,
    /// Splash `Engine::admissions_`.
    admissions: u64,
    /// The lanes the latest step ran (Splash's command in flight), read by
    /// the next wait tick.
    worked_lanes: Vec<LaneWork>,
    /// The requests the published wanted chains were built from.
    wanted_signature: Vec<(SeqId, usize)>,
    /// What a step's GPU command that exhausted Metal memory reported.
    gpu_oom: Option<String>,
    /// The next lane admission or resume's prefix preparation fails with
    /// this text.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub prefix_failure: Option<&'static str>,
    /// Runs right after each lane admission's prefix preparation, while the
    /// turn is still preparing.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub after_prefix_prepare: Option<Box<dyn FnMut() + Send>>,
    /// Runs right after each parked restore's landing.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub after_restore_landing: Option<Box<dyn FnMut() + Send>>,
    /// Runs right after each poll of a parked restore that reads.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub after_restore_poll: Option<Box<dyn FnMut() + Send>>,
    /// Runs right after each pass's state tier tick.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub after_state_tick: Option<Box<dyn FnMut() + Send>>,
    /// The next step that plans rows fails in its executor with this text.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub step_failure: Option<&'static str>,
    /// Why the last pass stopped the scheduler.
    stopped: Option<Error>,
    /// The current drive pass: its start on the governor's clock and what
    /// it ran.
    #[cfg(not(feature = "test-hooks"))]
    pass_start: f64,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub pass_start: f64,
    pass_work: PassWork,
    /// The current pass's prefix work beside a running lane, in ms on the
    /// governor's clock, and the restore uploads it may still
    /// make.
    #[cfg(not(feature = "test-hooks"))]
    prefix_spent_ms: f64,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub prefix_spent_ms: f64,
    restore_uploads: RestoreUploadBudget,
    /// Starts that took the contended prefix path.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub contended_prepares: u32,
    /// Total queued-image SHA-256 digest computations performed by barrier routing.
    #[cfg(any(test, feature = "test-hooks"))]
    image_digest_computes: std::cell::Cell<usize>,
    /// Synthetic ms added to `prefix_spent_ms` whenever `admit_pending` computes
    /// queued image digests alongside a running lane.
    #[cfg(any(test, feature = "test-hooks"))]
    prefix_digest_charge_override_ms: Option<f64>,
    /// What held the requests that have no claim and no row yet.
    timeline: Timeline,
    /// When the model's accounts are next published.
    accounts_due: f64,
    #[cfg(not(feature = "test-hooks"))]
    next_seq_id: SeqId,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub next_seq_id: SeqId,
    /// A load's warm-up scheduler: its turns feed no governor statistic,
    /// end by cancel only and record the rows each step ran.
    #[cfg(not(feature = "test-hooks"))]
    scratch: bool,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub scratch: bool,
    scratch_steps: Vec<ScratchStep>,
    /// Lock-free paged-pool block telemetry published during `drive_pass`.
    live_pool: Arc<LivePoolSnapshot>,
}

mod scratch_vis {
    use super::*;

    /// The granted rows of one step of a scratch scheduler.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct ScratchStep {
        /// Each prefill row's sequence and rows.
        pub prefill: Vec<(SeqId, u32)>,
        /// The sequences of its decode rows.
        pub decode: Vec<SeqId>,
    }

    /// A scratch turn's tokens and how they run.
    pub struct ScratchRequest {
        pub tokens: Vec<u32>,
        /// Prefill ends pinned inside the prompt.
        pub breaks: Vec<u32>,
        /// Draft depth of a speculative turn; `None` decodes autoregressively.
        pub mtp_depth: Option<u32>,
        pub owner_id: String,
        pub cache_salt: String,
    }

    /// An admitted scratch turn: its sequence, its result and its cancel.
    pub struct ScratchTurn {
        pub seq_id: SeqId,
        pub reply: tokio::sync::oneshot::Receiver<Result<ChatResult>>,
        pub cancel: Arc<AtomicBool>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use scratch_vis::{ScratchRequest, ScratchStep, ScratchTurn};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use scratch_vis::{ScratchRequest, ScratchStep, ScratchTurn};

/// The tokens a planned row's step writes up to (Splash
/// `Engine::workEndOf`): a prefill row's own end, wherever it was cut, or
/// a decode row's pending token (already in `num_tokens`) and its draft
/// rows.
#[cfg(not(feature = "test-hooks"))]
fn row_work_end<P>(row: &engine::scheduler::StepRow, turn: &TurnState<P>) -> u32 {
    row_work_end_impl(row, turn)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn row_work_end<P>(row: &engine::scheduler::StepRow, turn: &TurnState<P>) -> u32 {
    row_work_end_impl(row, turn)
}

fn row_work_end_impl<P>(row: &engine::scheduler::StepRow, turn: &TurnState<P>) -> u32 {
    match row.kind {
        StepKind::Prefill => row.token_start.saturating_add(row.num_tokens),
        StepKind::Decode => turn.num_tokens.saturating_add(turn.decode_draft_allowance),
    }
}

/// Splash `Engine::copyDemandBytes`'s pages: the KV pages the running
/// lanes' next commands add beyond what they hold, a prefilling lane's next
/// slice of its prompt and a decoding lane's pending token with its draft
/// rows.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn next_command_pages<P>(
    running: &[TurnState<P>],
    slice_tokens: u32,
    block_size: u32,
    held_blocks: impl Fn(SeqId) -> u32,
) -> u64 {
    next_command_pages_impl(running, slice_tokens, block_size, held_blocks)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn next_command_pages<P>(
    running: &[TurnState<P>],
    slice_tokens: u32,
    block_size: u32,
    held_blocks: impl Fn(SeqId) -> u32,
) -> u64 {
    next_command_pages_impl(running, slice_tokens, block_size, held_blocks)
}

fn next_command_pages_impl<P>(
    running: &[TurnState<P>],
    slice_tokens: u32,
    block_size: u32,
    held_blocks: impl Fn(SeqId) -> u32,
) -> u64 {
    if block_size == 0 {
        return 0;
    }
    running
        .iter()
        .filter(|turn| turn.status == TurnStatus::Running)
        .map(|turn| {
            let end = if turn.num_computed_tokens < turn.prompt_tokens {
                turn.num_computed_tokens
                    .saturating_add(slice_tokens)
                    .min(turn.prompt_tokens)
            } else {
                turn.num_tokens.saturating_add(turn.decode_draft_allowance)
            };
            let needed = end.div_ceil(block_size);
            u64::from(needed.saturating_sub(held_blocks(turn.seq_id)))
        })
        .sum()
}

mod prefill_break_plan_vis {
    pub struct PrefillBreakPlan {
        pub breaks: Vec<u32>,
        pub whole: bool,
        pub exact: bool,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use prefill_break_plan_vis::PrefillBreakPlan;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use prefill_break_plan_vis::PrefillBreakPlan;

#[cfg(not(feature = "test-hooks"))]
fn plan_prefill_breaks<B: HybridSchedulerBackend>(
    inner: &B,
    seq_id: SeqId,
    cached_prefix: u32,
    prompt_tokens: u32,
    extra_breaks: Vec<u32>,
) -> PrefillBreakPlan {
    plan_prefill_breaks_impl(inner, seq_id, cached_prefix, prompt_tokens, extra_breaks)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn plan_prefill_breaks<B: HybridSchedulerBackend>(
    inner: &B,
    seq_id: SeqId,
    cached_prefix: u32,
    prompt_tokens: u32,
    extra_breaks: Vec<u32>,
) -> PrefillBreakPlan {
    plan_prefill_breaks_impl(inner, seq_id, cached_prefix, prompt_tokens, extra_breaks)
}

fn plan_prefill_breaks_impl<B: HybridSchedulerBackend>(
    inner: &B,
    seq_id: SeqId,
    cached_prefix: u32,
    prompt_tokens: u32,
    extra_breaks: Vec<u32>,
) -> PrefillBreakPlan {
    let whole = inner.scheduler_whole_prompt_prefill_for(seq_id, prompt_tokens, cached_prefix);
    if let Some(ends) = inner.scheduler_prefill_ends(seq_id, prompt_tokens, cached_prefix)
        && ends.last() == Some(&prompt_tokens)
        && ends.first().is_some_and(|&end| end > cached_prefix)
        && ends.windows(2).all(|pair| pair[0] < pair[1])
    {
        return PrefillBreakPlan {
            breaks: ends,
            whole,
            exact: true,
        };
    }
    let slice = if whole {
        u32::MAX
    } else {
        inner.scheduler_prefill_slice_tokens()
    };
    PrefillBreakPlan {
        breaks: prefill_slice_ends(cached_prefix, prompt_tokens, slice, extra_breaks),
        whole,
        exact: false,
    }
}

/// The pinned prefill ends of one prompt and whether the family runs each
/// slice as one step outside the budget: the family's own ends when it fixes
/// them, else the slice grid (for a whole prompt the one end `prompt`).
#[cfg(any(test, feature = "test-hooks"))]
pub fn prefill_breaks<B: HybridSchedulerBackend>(
    inner: &B,
    seq_id: SeqId,
    cached_prefix: u32,
    prompt_tokens: u32,
    extra_breaks: Vec<u32>,
) -> (Vec<u32>, bool) {
    let plan = plan_prefill_breaks(inner, seq_id, cached_prefix, prompt_tokens, extra_breaks);
    (plan.breaks, plan.whole)
}

/// Synchronize the turn's generation stream plus the active default stream and
/// conditionally clear the allocator cache, gating `clear_cache()` on
/// `cuda_cache_clear_threshold_bytes()` on CUDA and
/// `metal_cache_clear_threshold_bytes()` on Metal so prefill-slice and
/// first-token boundaries keep warm transient buffer pools instead of paying
/// multi-ms `mlx_clear_cache()` stalls when the freelist is well below cap.
/// Always clears on synchronize failure (e.g. GPU OOM).
#[cfg(not(feature = "test-hooks"))]
fn synchronize_and_maybe_clear_cache_checked(
    generation_stream: Stream,
    context: &str,
) -> Result<()> {
    synchronize_and_maybe_clear_cache_checked_impl(generation_stream, context)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn synchronize_and_maybe_clear_cache_checked(
    generation_stream: Stream,
    context: &str,
) -> Result<()> {
    synchronize_and_maybe_clear_cache_checked_impl(generation_stream, context)
}

fn synchronize_and_maybe_clear_cache_checked_impl(
    generation_stream: Stream,
    context: &str,
) -> Result<()> {
    let active_default = Stream::default(crate::accelerator::default_stream_device());
    if generation_stream.inner.index != active_default.inner.index {
        crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
            generation_stream,
            context,
        )?;
    }
    let thread_gen = Stream::generation();
    if thread_gen.inner.index != active_default.inner.index
        && thread_gen.inner.index != generation_stream.inner.index
    {
        crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
            thread_gen, context,
        )?;
    }
    synchronize_default_and_maybe_clear_cache_checked(context)
}

#[cfg(not(feature = "test-hooks"))]
fn synchronize_default_and_maybe_clear_cache_checked(context: &str) -> Result<()> {
    synchronize_default_and_maybe_clear_cache_checked_impl(context)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn synchronize_default_and_maybe_clear_cache_checked(context: &str) -> Result<()> {
    synchronize_default_and_maybe_clear_cache_checked_impl(context)
}

fn synchronize_default_and_maybe_clear_cache_checked_impl(context: &str) -> Result<()> {
    let res = crate::array::memory::synchronize_checked(context);
    if res.is_err() {
        crate::array::clear_cache();
    } else {
        crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
    }
    res
}

/// Zero-sort single-row device sampling on Metal via `mlx_dflash2_sampled_rows`
/// (`dflash2_rows_mass_bf16` + `dflash2_rows_select_bf16` for `top_k in 1..=256`,
/// or the zero-sort full-vocabulary kernels for `top_k == 0`). Avoids casting
/// BF16 logits to F32 and running a full-vocabulary `argsort` on the first
/// token of a speculative turn while preserving mlx-node's filter law and
/// per-lane `StdRng` isolation. Returns `Ok(None)` without touching `rng` when
/// the input or config falls outside the kernel's contract.
#[cfg(not(feature = "test-hooks"))]
fn try_sample_first_token_device_rows<R: rand::Rng + ?Sized>(
    logits: &MxArray,
    config: Option<crate::sampling::SamplingConfig>,
    rng: &mut R,
) -> Result<Option<MxArray>> {
    try_sample_first_token_device_rows_impl(logits, config, rng)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn try_sample_first_token_device_rows<R: rand::Rng + ?Sized>(
    logits: &MxArray,
    config: Option<crate::sampling::SamplingConfig>,
    rng: &mut R,
) -> Result<Option<MxArray>> {
    try_sample_first_token_device_rows_impl(logits, config, rng)
}

fn try_sample_first_token_device_rows_impl<R: rand::Rng + ?Sized>(
    logits: &MxArray,
    config: Option<crate::sampling::SamplingConfig>,
    rng: &mut R,
) -> Result<Option<MxArray>> {
    use rand::RngExt;
    if !crate::accelerator::metal_ops_available()
        || !crate::sampling::default_filter_order()
        || !unsafe { mlx_sys::mlx_dflash2_sampled_rows_supported() }
    {
        return Ok(None);
    }
    let cfg = config.unwrap_or_default();
    let temperature = cfg.temperature.unwrap_or(1.0);
    let top_k = cfg.top_k.unwrap_or(0);
    let top_p = cfg.top_p.unwrap_or(1.0);
    let min_p = cfg.min_p.unwrap_or(0.0);
    if !temperature.is_finite()
        || crate::sampling::is_greedy_temperature(temperature)
        || !(0..=256).contains(&top_k)
        || !top_p.is_finite()
        || top_p <= 0.0
        || top_p > 1.0
        || !min_p.is_finite()
        || !(0.0..1.0).contains(&min_p)
    {
        return Ok(None);
    }
    let dtype = logits.dtype()?;
    if !matches!(
        dtype,
        crate::array::DType::BFloat16 | crate::array::DType::Float32
    ) {
        return Ok(None);
    }
    let shape = logits.shape()?;
    let Some((&vocab, leading)) = shape.split_last() else {
        return Ok(None);
    };
    // `mlx_dflash2_sampled_rows` encodes token IDs in float32 records (exact up
    // to 1 << 24) and requires a single row `[1, V]`.
    if vocab <= 0 || vocab > (1 << 24) || !leading.iter().all(|&dim| dim == 1) {
        return Ok(None);
    }
    let logits_2d = logits.reshape(&[1, vocab])?;
    let u = rng.random::<f32>();
    let uniforms = MxArray::from_float32(&[u], &[1])?;
    let null = std::ptr::null_mut();
    let mut output = std::ptr::null_mut();
    let taken = unsafe {
        mlx_sys::mlx_dflash2_sampled_rows(
            logits_2d.handle.0,
            uniforms.handle.0,
            null,
            null,
            null,
            temperature as f32,
            top_k,
            top_p as f32,
            min_p as f32,
            &mut output,
        )
    };
    if taken == 0 {
        return Ok(None);
    }
    if taken != 1 {
        return Err(Error::from_reason(
            "prefill sampling: mlx_dflash2_sampled_rows failed",
        ));
    }
    let records = MxArray::from_handle(output, "scheduled_prefill_sampled_row")?;
    let token = records
        .slice(&[0, 2], &[1, 3])?
        .reshape(&[1])?
        .astype(crate::array::DType::Int32)?;
    Ok(Some(token))
}

/// A final prefill slice's sampling distribution as the one row the dense
/// draw takes: `[1, .., 1, vocab]` becomes `[vocab]`. Any other shape stays,
/// so the draw refuses it instead of drawing an id past the vocabulary.
#[cfg(not(feature = "test-hooks"))]
fn one_sampling_row(distribution: MxArray) -> Result<MxArray> {
    one_sampling_row_impl(distribution)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn one_sampling_row(distribution: MxArray) -> Result<MxArray> {
    one_sampling_row_impl(distribution)
}

fn one_sampling_row_impl(distribution: MxArray) -> Result<MxArray> {
    let shape = distribution.shape()?.as_ref().to_vec();
    match shape.split_last() {
        Some((&vocab, leading)) if !leading.is_empty() && leading.iter().all(|&dim| dim == 1) => {
            distribution.reshape(&[vocab])
        }
        _ => Ok(distribution),
    }
}

/// Pins again the rest of every queued or running prefill flagged whole,
/// from where it stands: the family reads the turns open now, so a turn
/// pinned to whole slices while it was the only one gives them up once
/// another opens, and the newcomer's prefill rows wait for the slice in
/// flight, not for the whole prompt.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn repin_whole_prefills<'a, B: HybridSchedulerBackend, P: 'a>(
    inner: &B,
    turns: impl Iterator<Item = &'a mut TurnState<P>>,
) {
    repin_whole_prefills_impl(inner, turns);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn repin_whole_prefills<'a, B: HybridSchedulerBackend, P: 'a>(
    inner: &B,
    turns: impl Iterator<Item = &'a mut TurnState<P>>,
) {
    repin_whole_prefills_impl(inner, turns);
}

fn repin_whole_prefills_impl<'a, B: HybridSchedulerBackend, P: 'a>(
    inner: &B,
    turns: impl Iterator<Item = &'a mut TurnState<P>>,
) {
    for turn in turns {
        if !turn.whole_prompt_prefill
            || turn.num_computed_tokens >= turn.prompt_tokens
            || !matches!(turn.status, TurnStatus::Waiting | TurnStatus::Running)
        {
            continue;
        }
        let extra_breaks = std::mem::take(&mut turn.pinned_prefill_breaks);
        let plan = plan_prefill_breaks(
            inner,
            turn.seq_id,
            turn.num_computed_tokens,
            turn.prompt_tokens,
            extra_breaks,
        );
        turn.pinned_prefill_breaks = plan.breaks;
        turn.whole_prompt_prefill = plan.whole;
        turn.exact_prefill_breaks = plan.exact;
    }
}

fn promote_lone_whole_prefill<'a, B: HybridSchedulerBackend, P: 'a>(
    inner: &B,
    coalesce_breaks: &HashMap<SeqId, BTreeMap<u32, u32>>,
    turns: impl Iterator<Item = &'a mut TurnState<P>>,
) {
    for turn in turns {
        if turn.whole_prompt_prefill
            || turn.exact_prefill_breaks
            || turn.num_computed_tokens != 0
            || turn.prompt_tokens == 0
            || !matches!(turn.status, TurnStatus::Waiting | TurnStatus::Running)
            || coalesce_breaks.contains_key(&turn.seq_id)
        {
            continue;
        }
        if !inner.scheduler_whole_prompt_prefill_for(turn.seq_id, turn.prompt_tokens, 0) {
            continue;
        }
        let plan = plan_prefill_breaks(inner, turn.seq_id, 0, turn.prompt_tokens, Vec::new());
        turn.pinned_prefill_breaks = plan.breaks;
        turn.whole_prompt_prefill = plan.whole;
        turn.exact_prefill_breaks = plan.exact;
    }
}

impl<B: HybridSchedulerBackend> HybridSchedulerState<B> {
    pub fn new(inner: B) -> Result<Self> {
        Self::resume(inner, 1)
    }

    /// The serving scheduler of a load whose warm-up handed out sequences
    /// below `next_seq_id`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn resume(inner: B, next_seq_id: SeqId) -> Result<Self> {
        Self::resume_impl(inner, next_seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn resume(inner: B, next_seq_id: SeqId) -> Result<Self> {
        Self::resume_impl(inner, next_seq_id)
    }

    fn resume_impl(inner: B, next_seq_id: SeqId) -> Result<Self> {
        let mut state = Self::build(inner, false)?;
        state.next_seq_id = next_seq_id.max(1);
        Ok(state)
    }

    /// [`Self::scratch_from`] at the first sequence.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn scratch(inner: B) -> Result<Self> {
        Self::scratch_from(inner, 1)
    }

    /// A throwaway scheduler for a load's warm-up whose sequences start at
    /// `next_seq_id` (an attempt after a refused one continues them). It
    /// plans prefill on the fixed unit, the one that cuts at pinned ends.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn scratch_from(inner: B, next_seq_id: SeqId) -> Result<Self> {
        Self::scratch_from_impl(inner, next_seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scratch_from(inner: B, next_seq_id: SeqId) -> Result<Self> {
        Self::scratch_from_impl(inner, next_seq_id)
    }

    fn scratch_from_impl(inner: B, next_seq_id: SeqId) -> Result<Self> {
        let mut state = Self::build(inner, true)?;
        state.next_seq_id = next_seq_id.max(1);
        Ok(state)
    }

    /// The model and the next sequence id, for [`Self::resume`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn into_parts(self) -> (B, SeqId) {
        (self.inner, self.next_seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn into_parts(self) -> (B, SeqId) {
        (self.inner, self.next_seq_id)
    }

    /// Shared handle to this scheduler's lock-free live paged-pool snapshot.
    pub fn live_pool_snapshot(&self) -> Arc<LivePoolSnapshot> {
        Arc::clone(&self.live_pool)
    }

    /// Attach an externally created [`LivePoolSnapshot`] to this scheduler,
    /// seeding it immediately when a paged pool is available.
    pub fn with_live_pool_snapshot(mut self, snapshot: Arc<LivePoolSnapshot>) -> Self {
        if !self.scratch
            && let Ok(Some(cache)) = self.inner.scheduler_cache_snapshot()
        {
            snapshot.update(cache.blocks);
        }
        self.live_pool = snapshot;
        self
    }

    fn build(inner: B, scratch: bool) -> Result<Self> {
        let enabled = inner.scheduler_cache_available();
        let max_num_seqs = configured_scheduler_capacity(inner.scheduler_capacity());
        let mut scheduler =
            Scheduler::new(max_num_seqs, PREFILL_CHUNK_ROWS).map_err(Error::from_reason)?;
        let live_pool = Arc::new(LivePoolSnapshot::new());
        if !scratch {
            crate::model_thread::register_current_thread_prerenderer_with(|| {
                inner.prompt_prerenderer()
            });
            if let Some(config) = inner.measured_prefill_cut() {
                scheduler = scheduler
                    .with_measured_prefill_cut(config)
                    .with_measured_chunk_rows(inner.scheduler_prefill_slice_tokens())
                    .with_prefill_pass_ms(inner.measured_prefill_pass_ms())
                    .with_decode_share_per_extra_lane(inner.measured_decode_share_per_extra_lane())
                    .with_measured_max_prefill_lanes(inner.measured_max_prefill_lanes());
            }
            if let Some(governor) = inner.memory_governor() {
                governor.register_scheduler(inner.memory_model(), scheduler.counters());
            }
            if let Ok(Some(snapshot)) = inner.scheduler_cache_snapshot() {
                live_pool.update(snapshot.blocks);
            }
        }
        Ok(Self {
            inner,
            enabled,
            scheduler,
            pending: VecDeque::new(),
            prepared_waiting: None,
            held: VecDeque::new(),
            pending_restores: HashMap::new(),
            owner_sequences: HashMap::new(),
            owner_states: HashMap::new(),
            owner_last_used: HashMap::new(),
            row_work_ends: HashMap::new(),
            shared_coalesce_breaks: HashMap::new(),
            admissions: 0,
            worked_lanes: Vec::new(),
            wanted_signature: Vec::new(),
            gpu_oom: None,
            #[cfg(any(test, feature = "test-hooks"))]
            prefix_failure: None,
            #[cfg(any(test, feature = "test-hooks"))]
            after_prefix_prepare: None,
            #[cfg(any(test, feature = "test-hooks"))]
            after_restore_landing: None,
            #[cfg(any(test, feature = "test-hooks"))]
            after_restore_poll: None,
            #[cfg(any(test, feature = "test-hooks"))]
            after_state_tick: None,
            #[cfg(any(test, feature = "test-hooks"))]
            step_failure: None,
            stopped: None,
            pass_start: 0.0,
            pass_work: PassWork::default(),
            prefix_spent_ms: 0.0,
            restore_uploads: RestoreUploadBudget::per_pass(),
            #[cfg(any(test, feature = "test-hooks"))]
            contended_prepares: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            image_digest_computes: std::cell::Cell::new(0),
            #[cfg(any(test, feature = "test-hooks"))]
            prefix_digest_charge_override_ms: None,
            timeline: Timeline::default(),
            accounts_due: 0.0,
            next_seq_id: 1,
            scratch,
            scratch_steps: Vec::new(),
            live_pool,
        })
    }

    pub fn force_serial() -> bool {
        std::env::var("MLX_SERVE_FORCE_SERIAL").is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    }

    fn chat_config(command: &ChatCmd) -> Option<&ChatConfig> {
        match command {
            ChatCmd::SessionStart { config, .. }
            | ChatCmd::SessionContinue { config, .. }
            | ChatCmd::SessionContinueTool { config, .. }
            | ChatCmd::StreamSessionStart { config, .. }
            | ChatCmd::StreamSessionContinue { config, .. }
            | ChatCmd::StreamSessionContinueTool { config, .. } => Some(config),
            ChatCmd::ResetCaches { .. } | ChatCmd::ReleaseCacheOwner { .. } => None,
        }
    }

    fn chat_owner_id(command: &ChatCmd) -> Option<&str> {
        Self::chat_config(command).map(|config| config.cache_owner_id.as_deref().unwrap_or(""))
    }

    fn chat_has_explicit_owner(command: &ChatCmd) -> bool {
        Self::chat_config(command)
            .and_then(|config| config.cache_owner_id.as_deref())
            .is_some_and(|owner| !owner.is_empty())
    }

    /// An ownerless speculative request takes the scheduled lane as the empty
    /// owner when the family keeps its ownerless session in the owner tables.
    /// The legacy-owner drain still admits it only into an idle scheduler, so
    /// the empty owner never has two turns in flight.
    fn ownerless_speculation_is_scheduled(&self, command: &ChatCmd) -> bool {
        self.inner.ownerless_session_in_owner_tables()
            && self.inner.supports_scheduled_speculation()
            && Self::chat_config(command).is_some_and(|config| config.enable_mtp == Some(true))
    }

    fn chat_requires_legacy_owner_drain(command: &ChatCmd) -> bool {
        !matches!(command, ChatCmd::ReleaseCacheOwner { .. })
            && !Self::chat_has_explicit_owner(command)
    }

    const fn chat_is_streaming(command: &ChatCmd) -> bool {
        matches!(
            command,
            ChatCmd::StreamSessionStart { .. }
                | ChatCmd::StreamSessionContinue { .. }
                | ChatCmd::StreamSessionContinueTool { .. }
        )
    }

    /// Whether a speculative decoder this model would actually admit for a
    /// turn of this shape needs the exclusive lane. Both the barrier routing
    /// gate and the scheduled-lane admission reject consult this; neither
    /// derives the answer from `enable_mtp` alone, so a request the planner
    /// will resolve autoregressive — no decoder loaded, or no streaming arm —
    /// keeps the scheduled lane instead of stalling the whole model.
    ///
    /// Media and live-context narrowing stay in `TurnPlan::resolve`, which
    /// runs after prompt rendering: this gate only ever admits MORE turns to
    /// the barrier than the planner will speculate on, which costs a lane and
    /// never correctness.
    fn speculation_requires_exclusive_lane(&self, streaming: bool) -> bool {
        self.inner
            .execution_plan()
            .speculative
            .is_some_and(|speculative| {
                speculative.admits_streaming(streaming)
                    && speculative.lane(self.inner.supports_scheduled_speculation())
                        != engine::plan::SpeculativeLane::Scheduled
            })
    }

    #[cfg(not(feature = "test-hooks"))]
    fn adaptive_requires_exclusive_lane(
        &self,
        params: &engine::params::ChatParams,
        streaming: bool,
    ) -> bool {
        self.adaptive_requires_exclusive_lane_impl(params, streaming)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn adaptive_requires_exclusive_lane(
        &self,
        params: &engine::params::ChatParams,
        streaming: bool,
    ) -> bool {
        self.adaptive_requires_exclusive_lane_impl(params, streaming)
    }

    fn adaptive_requires_exclusive_lane_impl(
        &self,
        params: &engine::params::ChatParams,
        streaming: bool,
    ) -> bool {
        self.inner
            .execution_plan()
            .speculative
            .is_some_and(|speculative| speculative.admits_streaming(streaming))
            && params.mtp_adaptive_depth
            && (!self.inner.supports_adaptive_scheduled_speculation()
                || (!self.inner.supports_sampled_adaptive_scheduled_speculation()
                    && !crate::sampling::is_greedy_temperature(
                        params
                            .sampling_config
                            .and_then(|config| config.temperature)
                            .unwrap_or(1.0),
                    )))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn speculative_turn_requires_exclusive_lane(
        &self,
        params: &engine::params::ChatParams,
        streaming: bool,
    ) -> bool {
        self.speculative_turn_requires_exclusive_lane_with_concurrency(params, streaming, false)
    }

    fn speculative_turn_requires_exclusive_lane_with_concurrency(
        &self,
        params: &engine::params::ChatParams,
        streaming: bool,
        concurrent_demand: bool,
    ) -> bool {
        self.inner
            .execution_plan()
            .speculative
            .is_some_and(|speculative| speculative.admits_streaming(streaming))
            && self.inner.speculative_turn_requires_exclusive_lane(params)
            && !(concurrent_demand
                && self
                    .inner
                    .speculative_turn_exclusive_allows_concurrent_fallback(params))
    }

    fn chat_has_images(command: &ChatCmd) -> bool {
        match command {
            ChatCmd::SessionStart { messages, .. }
            | ChatCmd::StreamSessionStart { messages, .. }
            | ChatCmd::SessionContinue { messages, .. }
            | ChatCmd::SessionContinueTool { messages, .. }
            | ChatCmd::StreamSessionContinue { messages, .. }
            | ChatCmd::StreamSessionContinueTool { messages, .. } => messages
                .iter()
                .any(|msg| msg.images.as_ref().is_some_and(|images| !images.is_empty())),
            ChatCmd::ResetCaches { .. } | ChatCmd::ReleaseCacheOwner { .. } => false,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn chat_requires_barrier_with_concurrency(
        &self,
        command: &ChatCmd,
        concurrent_demand: bool,
    ) -> bool {
        self.chat_requires_barrier_inner(command, concurrent_demand, None)
    }

    fn queued_requires_barrier_with_concurrency(
        &self,
        queued: &Queued<B::FamilyCommand>,
        concurrent_demand: bool,
    ) -> bool {
        let Some(chat) = queued.as_chat() else {
            return true;
        };
        self.chat_requires_barrier_inner(chat, concurrent_demand, Some(queued))
    }

    fn chat_requires_barrier_inner(
        &self,
        command: &ChatCmd,
        concurrent_demand: bool,
        cached_queued: Option<&Queued<B::FamilyCommand>>,
    ) -> bool {
        if self.inner.has_active_ssd_kv() && !self.inner.supports_scheduled_ssd_kv() {
            return true;
        }
        if Self::chat_config(command).is_some_and(|config| {
            let streaming = Self::chat_is_streaming(command);
            config.enable_mtp == Some(true)
                && (self.speculation_requires_exclusive_lane(streaming) || {
                    let params = self.inner.resolve_params(config);
                    self.adaptive_requires_exclusive_lane(&params, streaming)
                        || self.speculative_turn_requires_exclusive_lane_with_concurrency(
                            &params,
                            streaming,
                            concurrent_demand,
                        )
                })
        }) {
            return true;
        }
        let (messages, is_continue) = match command {
            ChatCmd::SessionStart { messages, .. }
            | ChatCmd::StreamSessionStart { messages, .. } => (messages, false),
            ChatCmd::SessionContinue { messages, .. }
            | ChatCmd::SessionContinueTool { messages, .. }
            | ChatCmd::StreamSessionContinue { messages, .. }
            | ChatCmd::StreamSessionContinueTool { messages, .. } => (messages, true),
            ChatCmd::ResetCaches { .. } | ChatCmd::ReleaseCacheOwner { .. } => return true,
        };
        let has_images = messages.iter().any(|message| {
            message
                .images
                .as_ref()
                .is_some_and(|images| !images.is_empty())
        });
        let has_audio = messages.iter().any(|message| {
            message
                .audio
                .as_ref()
                .is_some_and(|audio| !audio.is_empty())
        });
        let owner_seq = Self::chat_config(command)
            .and_then(|config| config.cache_owner_id.as_deref())
            .or_else(|| self.inner.ownerless_session_in_owner_tables().then_some(""))
            .and_then(|owner| self.owner_sequences.get(owner).copied());
        let owner_known = owner_seq.is_some();
        let reuse_cache = is_continue
            || Self::chat_config(command)
                .and_then(|config| config.reuse_cache)
                .unwrap_or(true);
        let cache_salt = engine::params::cache_salt(
            Self::chat_config(command).and_then(|config| config.cache_salt.as_deref()),
        );
        let media_requires_barrier = if has_audio {
            true
        } else if has_images {
            let last_message_has_images = messages
                .last()
                .and_then(|msg| msg.images.as_ref())
                .is_some_and(|images| !images.is_empty());
            !(reuse_cache
                && self.inner.supports_scheduled_cached_media()
                && self
                    .inner
                    .cached_media_digest_limit(
                        owner_seq,
                        is_continue,
                        last_message_has_images,
                        cache_salt,
                    )
                    .is_some_and(|limits| {
                        let owned;
                        let digests = match cached_queued {
                            Some(queued) => queued.cached_image_digests(
                                messages,
                                limits,
                                #[cfg(any(test, feature = "test-hooks"))]
                                &self.image_digest_computes,
                            ),
                            None => {
                                owned = compute_chat_image_digests(messages, limits);
                                owned.as_deref()
                            }
                        };
                        digests.is_some_and(|digests| {
                            self.inner.may_admit_cached_media(
                                owner_seq,
                                is_continue,
                                cache_salt,
                                digests,
                            )
                        })
                    }))
        } else {
            false
        };
        media_requires_barrier || (is_continue && !owner_known)
    }

    fn pending_control_uses_owner(&self, owner_id: &str) -> bool {
        self.scheduler
            .pending_exclusives()
            .map(|queued| &queued.command)
            .chain(self.scheduler.pending_barriers())
            .any(|command| {
                command
                    .as_chat()
                    .and_then(Self::chat_owner_id)
                    .is_some_and(|control_owner| control_owner == owner_id)
            })
    }

    /// Whether a global fence (`ResetCaches` or any non-chat barrier) is
    /// already waiting in `self.scheduler`'s control queues. Owner-specific
    /// exclusive chat turns (e.g. image barriers) are NOT global fences, so
    /// unrelated idle `ReleaseCacheOwner` commands may still drain ahead of
    /// them.
    #[cfg(not(feature = "test-hooks"))]
    fn has_global_control_fence(&self) -> bool {
        self.has_global_control_fence_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_global_control_fence(&self) -> bool {
        self.has_global_control_fence_impl()
    }

    fn has_global_control_fence_impl(&self) -> bool {
        self.scheduler.pending_barriers().next().is_some()
            || self.scheduler.pending_exclusives().any(|queued| {
                matches!(
                    queued.command.as_chat(),
                    None | Some(ChatCmd::ResetCaches { .. })
                )
            })
    }

    #[cfg(not(feature = "test-hooks"))]
    fn cache_owner_release_blocked(&self, owner_id: &str) -> bool {
        self.cache_owner_release_blocked_impl(owner_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn cache_owner_release_blocked(&self, owner_id: &str) -> bool {
        self.cache_owner_release_blocked_impl(owner_id)
    }

    fn cache_owner_release_blocked_impl(&self, owner_id: &str) -> bool {
        self.pending_control_uses_owner(owner_id) || self.owner_has_in_flight_turn(owner_id)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn release_cache_owner_with<F>(&mut self, owner_id: &str, release: F) -> Result<()>
    where
        F: FnOnce(&mut B, Option<SeqId>, Option<&B::OwnerState>) -> Result<()>,
    {
        self.release_cache_owner_with_impl(owner_id, release)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn release_cache_owner_with<F>(&mut self, owner_id: &str, release: F) -> Result<()>
    where
        F: FnOnce(&mut B, Option<SeqId>, Option<&B::OwnerState>) -> Result<()>,
    {
        self.release_cache_owner_with_impl(owner_id, release)
    }

    fn release_cache_owner_with_impl<F>(&mut self, owner_id: &str, release: F) -> Result<()>
    where
        F: FnOnce(&mut B, Option<SeqId>, Option<&B::OwnerState>) -> Result<()>,
    {
        let seq_id = self.owner_sequences.get(owner_id).copied();
        release(&mut self.inner, seq_id, self.owner_states.get(owner_id))?;
        if let Some(seq_id) = seq_id {
            self.pending_restores.remove(&seq_id);
            self.shared_coalesce_breaks.remove(&seq_id);
        }
        self.owner_sequences.remove(owner_id);
        self.owner_states.remove(owner_id);
        self.reconcile_ssd_kv_recovery();
        Ok(())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn release_cache_owner_now(&mut self, owner_id: &str) -> Result<()> {
        self.release_cache_owner_with(owner_id, B::release_owner_resources)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn release_cache_owner_now(&mut self, owner_id: &str) -> Result<()> {
        self.release_cache_owner_with(owner_id, B::release_owner_resources)
    }

    /// Run only owner cleanup that can make a memory-blocked prepared
    /// turn admissible. Ordinary requests remain FIFO in `pending`; an idle
    /// owner's release is independent of them. Global resets stay in FIFO:
    /// overtaking the prepared request would change which turns the reset
    /// orders after.
    #[cfg(not(feature = "test-hooks"))]
    fn process_deferred_cleanup(&mut self, blocked_owner_id: &str) -> DeferredCleanupProgress {
        self.process_deferred_cleanup_impl(blocked_owner_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn process_deferred_cleanup(&mut self, blocked_owner_id: &str) -> DeferredCleanupProgress {
        self.process_deferred_cleanup_impl(blocked_owner_id)
    }

    fn process_deferred_cleanup_impl(&mut self, blocked_owner_id: &str) -> DeferredCleanupProgress {
        let mut release_index = None;
        let mut owners_with_earlier_turns = HashSet::new();
        for (index, command) in self.pending.iter().enumerate() {
            match command.as_chat() {
                Some(ChatCmd::ReleaseCacheOwner { owner_id, .. })
                    if owner_id != blocked_owner_id
                        && !owners_with_earlier_turns.contains(owner_id)
                        && !self.cache_owner_release_blocked(owner_id) =>
                {
                    release_index = Some(index);
                    break;
                }
                // A reset or family-specific barrier orders every later
                // command after itself, so cleanup must not cross it.
                Some(ChatCmd::ResetCaches { .. }) | None => break,
                Some(chat) => {
                    if let Some(owner_id) = Self::chat_config(chat)
                        .and_then(|config| config.cache_owner_id.as_deref())
                        .filter(|owner_id| !owner_id.is_empty())
                    {
                        owners_with_earlier_turns.insert(owner_id.to_owned());
                    }
                }
            }
        }
        let Some(index) = release_index else {
            return DeferredCleanupProgress::None;
        };
        let Some(Queued {
            command,
            arrival,
            forced_exclusive,
            ..
        }) = self.pending.remove(index)
        else {
            return DeferredCleanupProgress::None;
        };
        match command.into_chat() {
            Ok(ChatCmd::ReleaseCacheOwner { owner_id, reply }) => {
                let _ = reply.send(self.release_cache_owner_now(&owner_id));
                DeferredCleanupProgress::OwnerReleaseProcessed
            }
            Ok(chat) => {
                self.pending.insert(
                    index,
                    Queued::new(ModelCommand::from_chat(chat), arrival, forced_exclusive),
                );
                DeferredCleanupProgress::None
            }
            Err(command) => {
                self.pending
                    .insert(index, Queued::new(command, arrival, forced_exclusive));
                DeferredCleanupProgress::None
            }
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prepare_chat(
        &mut self,
        command: ChatCmd,
        arrival: Arrival,
        allow_concurrent_speculative: bool,
    ) -> PrepareOutcome {
        self.prepare_chat_with_prerendered(command, None, arrival, allow_concurrent_speculative)
    }

    fn prepare_chat_with_prerendered(
        &mut self,
        command: ChatCmd,
        prerendered: Option<Box<engine::prerender::PrerenderedPrompt>>,
        arrival: Arrival,
        allow_concurrent_speculative: bool,
    ) -> PrepareOutcome {
        let (variant, messages, config, response, cancelled, kind, guard) = match command {
            ChatCmd::SessionStart {
                messages,
                config,
                reply,
                cancelled,
            } => (
                ChatCmdVariant::SessionStart,
                messages,
                config,
                ScheduledReply::Sync(reply),
                cancelled,
                engine::session::TurnKind::Start,
                "chat_session_start",
            ),
            ChatCmd::SessionContinue {
                messages,
                config,
                reply,
                cancelled,
            } => (
                ChatCmdVariant::SessionContinue,
                messages,
                config,
                ScheduledReply::Sync(reply),
                cancelled,
                engine::session::TurnKind::Continue,
                "chat_session_continue",
            ),
            ChatCmd::SessionContinueTool {
                messages,
                config,
                reply,
                cancelled,
            } => (
                ChatCmdVariant::SessionContinueTool,
                messages,
                config,
                ScheduledReply::Sync(reply),
                cancelled,
                engine::session::TurnKind::Continue,
                "chat_session_continue",
            ),
            ChatCmd::StreamSessionStart {
                messages,
                config,
                stream_tx,
                cancelled,
            } => (
                ChatCmdVariant::StreamSessionStart,
                messages,
                config,
                ScheduledReply::Stream(stream_tx),
                cancelled,
                engine::session::TurnKind::Start,
                "chat_stream_session_start",
            ),
            ChatCmd::StreamSessionContinue {
                messages,
                config,
                stream_tx,
                cancelled,
            } => (
                ChatCmdVariant::StreamSessionContinue,
                messages,
                config,
                ScheduledReply::Stream(stream_tx),
                cancelled,
                engine::session::TurnKind::Continue,
                "chat_stream_session_continue",
            ),
            ChatCmd::StreamSessionContinueTool {
                messages,
                config,
                stream_tx,
                cancelled,
            } => (
                ChatCmdVariant::StreamSessionContinueTool,
                messages,
                config,
                ScheduledReply::Stream(stream_tx),
                cancelled,
                engine::session::TurnKind::Continue,
                "chat_stream_session_continue",
            ),
            ChatCmd::ResetCaches { reply } => {
                self.scheduler
                    .enqueue_barrier(ModelCommand::from_chat(ChatCmd::ResetCaches { reply }));
                return PrepareOutcome::Consumed;
            }
            ChatCmd::ReleaseCacheOwner { .. } => {
                return PrepareOutcome::Consumed;
            }
        };
        if cancelled.load(Ordering::Relaxed) {
            response.send_error(
                Error::from_reason(engine::session::CHAT_SESSION_CANCELLED),
                cancelled.as_ref(),
            );
            return PrepareOutcome::Consumed;
        }
        mark(reply_progress(&response), Waiting::Prepare);
        if config.reuse_cache == Some(false) {
            response.send_error(
                Error::from_reason(format!(
                    "{guard} requires reuse_cache=true (leave as None or set to true). The session API only makes sense with cache reuse enabled."
                )),
                cancelled.as_ref(),
            );
            return PrepareOutcome::Consumed;
        }
        let owner_id = config.cache_owner_id.clone().unwrap_or_default();
        if kind == engine::session::TurnKind::Start && self.inner.reset_owner_on_session_start() {
            if self.cache_owner_release_blocked(&owner_id) {
                response.send_error(
                    Error::from_reason("chat session already has an in-flight scheduled turn"),
                    cancelled.as_ref(),
                );
                return PrepareOutcome::Consumed;
            }
            if let Err(error) = self.release_cache_owner_now(&owner_id) {
                response.send_error(error, cancelled.as_ref());
                return PrepareOutcome::Consumed;
            }
        }
        if kind == engine::session::TurnKind::Continue && !self.owner_states.contains_key(&owner_id)
        {
            response.send_error(
                Error::from_reason(format!(
                    "{guard} requires an initialized session (call chatSessionStart first)"
                )),
                cancelled.as_ref(),
            );
            return PrepareOutcome::Consumed;
        }
        let (seq_id, newly_assigned) = if let Some(&seq_id) = self.owner_sequences.get(&owner_id) {
            (seq_id, false)
        } else {
            let seq_id = self.next_seq_id;
            self.next_seq_id = self.next_seq_id.saturating_add(1);
            self.owner_sequences.insert(owner_id.clone(), seq_id);
            (seq_id, true)
        };
        if self.scheduler.contains_seq(seq_id) {
            if newly_assigned {
                self.owner_sequences.remove(&owner_id);
            }
            response.send_error(
                Error::from_reason("chat session already has an in-flight scheduled turn"),
                cancelled.as_ref(),
            );
            return PrepareOutcome::Consumed;
        }
        let explicit_max_new = config.explicit_max_new_tokens();
        let has_images = messages.iter().any(|message| {
            message
                .images
                .as_ref()
                .is_some_and(|images| !images.is_empty())
        });
        let cached_media_fallback = has_images && self.inner.supports_scheduled_cached_media();
        let seq_is_media =
            kind == engine::session::TurnKind::Continue && !self.inner.seq_preemptible(seq_id);
        let keep_fallback = cached_media_fallback
            || (self.inner.supports_exclusive_ssd_kv()
                && (!self.inner.supports_scheduled_ssd_kv() || has_images || seq_is_media));
        let fallback_config = keep_fallback.then(|| config.clone());
        let owner_state = self.owner_states.entry(owner_id.clone()).or_default();
        self.inner.install_owner_state(seq_id, owner_state);
        let streaming = matches!(response, ScheduledReply::Stream(_));
        let mut admitted = match engine::session::admit_paged_turn_ref_with_prerendered(
            &mut self.inner,
            &messages,
            config,
            kind,
            streaming,
            prerendered,
        ) {
            Ok(admitted) => admitted,
            Err(error) => {
                self.inner.clear_scheduled_media_spec(seq_id);
                if newly_assigned {
                    self.owner_sequences.remove(&owner_id);
                    self.owner_states.remove(&owner_id);
                    self.inner.release_scheduled_recurrent_for(seq_id);
                }
                response.send_error(error, cancelled.as_ref());
                return PrepareOutcome::Consumed;
            }
        };
        let fallback_cmd = fallback_config.map(|config| FallbackChatCmd {
            variant,
            messages,
            config,
            arrival,
        });
        let media_turn_needs_exclusive_ssd = self.inner.supports_exclusive_ssd_kv()
            && (!admitted.plan.context_media.is_empty()
                || !admitted.images.is_empty()
                || !admitted.audio.is_empty()
                || (admitted.plan.is_delta && !self.inner.seq_preemptible(seq_id)));
        if (!self.inner.supports_scheduled_ssd_kv() || media_turn_needs_exclusive_ssd)
            && self.inner.turn_requires_exclusive_ssd_kv(
                seq_id,
                admitted.tokens.len() as u32,
                explicit_max_new,
            )
        {
            self.inner.clear_scheduled_media_spec(seq_id);
            if newly_assigned {
                self.owner_sequences.remove(&owner_id);
                self.owner_states.remove(&owner_id);
                self.inner.release_scheduled_recurrent_for(seq_id);
            }
            if let Some(fallback) = fallback_cmd {
                return PrepareOutcome::FallbackExclusive(Box::new(
                    fallback.into_chat_cmd(response, cancelled),
                ));
            }
        }
        let fallback_cmd = if cached_media_fallback {
            fallback_cmd
        } else {
            None
        };
        if !admitted.images.is_empty()
            && admitted.audio.is_empty()
            && self.inner.supports_scheduled_cached_media()
        {
            match self
                .inner
                .try_prepare_cached_media_turn(seq_id, &mut admitted, streaming)
            {
                Ok(true) => {}
                Ok(false) => {
                    self.inner.clear_scheduled_media_spec(seq_id);
                    if newly_assigned {
                        self.owner_sequences.remove(&owner_id);
                        self.owner_states.remove(&owner_id);
                        self.inner.release_scheduled_recurrent_for(seq_id);
                    }
                    if let Some(fallback) = fallback_cmd {
                        return PrepareOutcome::FallbackExclusive(Box::new(
                            fallback.into_chat_cmd(response, cancelled),
                        ));
                    }
                    response.send_error(
                        Error::from_reason(format!(
                            "{} cached-media turn missed prefix without fallback payload",
                            B::SCHEDULER_NAME
                        )),
                        cancelled.as_ref(),
                    );
                    return PrepareOutcome::Consumed;
                }
                Err(error) => {
                    self.inner.clear_scheduled_media_spec(seq_id);
                    if newly_assigned {
                        self.owner_sequences.remove(&owner_id);
                        self.owner_states.remove(&owner_id);
                        self.inner.release_scheduled_recurrent_for(seq_id);
                    }
                    response.send_error(error, cancelled.as_ref());
                    return PrepareOutcome::Consumed;
                }
            }
        }
        match self.prepare_admitted(
            admitted,
            TurnRoute {
                response,
                cancelled,
                owner_id,
                seq_id,
                newly_assigned,
                arrival,
                extra_breaks: Vec::new(),
                allow_concurrent_speculative,
            },
        ) {
            Some(mut prepared) => {
                prepared.fallback_cmd = fallback_cmd;
                PrepareOutcome::Prepared(prepared)
            }
            None => PrepareOutcome::Consumed,
        }
    }

    /// The scheduled half of a turn's preparation, after its prompt: the
    /// lane check, the output budget and the booking.
    #[cfg(not(feature = "test-hooks"))]
    fn prepare_admitted(
        &mut self,
        admitted: engine::session::AdmittedPagedTurn,
        route: TurnRoute,
    ) -> Option<Box<PreparedTurn>> {
        self.prepare_admitted_impl(admitted, route)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prepare_admitted(
        &mut self,
        admitted: engine::session::AdmittedPagedTurn,
        route: TurnRoute,
    ) -> Option<Box<PreparedTurn>> {
        self.prepare_admitted_impl(admitted, route)
    }

    fn prepare_admitted_impl(
        &mut self,
        mut admitted: engine::session::AdmittedPagedTurn,
        route: TurnRoute,
    ) -> Option<Box<PreparedTurn>> {
        let TurnRoute {
            response,
            cancelled,
            owner_id,
            seq_id,
            newly_assigned,
            arrival,
            extra_breaks,
            allow_concurrent_speculative,
        } = route;
        let streaming = matches!(response, ScheduledReply::Stream(_));
        // `chat_requires_barrier` already routes Barrier-lane speculation to
        // the exclusive lane; admission re-consults the SAME lane decision
        // against the decoder the planner actually resolved, so a routing gap
        // can never execute speculation on the scheduled lane.
        if !(admitted.plan.path() == engine::plan::TurnPath::Paged
            || (admitted.plan.path() == engine::plan::TurnPath::Speculative
                && self.inner.supports_scheduled_speculation()))
            || !admitted.images.is_empty()
            || !admitted.audio.is_empty()
            || (matches!(
                admitted.plan.decoder,
                engine::plan::DecoderPlan::Speculative(_)
            ) && (self.speculation_requires_exclusive_lane(streaming)
                || self.adaptive_requires_exclusive_lane(&admitted.params, streaming)
                || self.speculative_turn_requires_exclusive_lane_with_concurrency(
                    &admitted.params,
                    streaming,
                    allow_concurrent_speculative,
                )))
        {
            self.inner.clear_scheduled_media_spec(seq_id);
            if newly_assigned {
                self.owner_sequences.remove(&owner_id);
                self.owner_states.remove(&owner_id);
            }
            response.send_error(
                Error::from_reason(format!(
                    "{} scheduler only admits plain text paged autoregressive turns",
                    B::SCHEDULER_NAME
                )),
                cancelled.as_ref(),
            );
            return None;
        }
        let prompt_tokens = admitted.tokens.len() as u32;
        let requested_max_new_tokens = admitted.params.max_new_tokens.max(0) as u32;
        if !self.inner.scheduler_cache_available() {
            self.inner.clear_scheduled_media_spec(seq_id);
            if newly_assigned {
                self.owner_sequences.remove(&owner_id);
                self.owner_states.remove(&owner_id);
            }
            response.send_error(
                Error::from_reason(format!(
                    "{} cache manager disappeared during admission",
                    B::SCHEDULER_NAME
                )),
                cancelled.as_ref(),
            );
            return None;
        }
        let block_size = match self.inner.scheduler_block_size() {
            Ok(block_size) => block_size,
            Err(error) => {
                self.inner.clear_scheduled_media_spec(seq_id);
                if newly_assigned {
                    self.owner_sequences.remove(&owner_id);
                    self.owner_states.remove(&owner_id);
                }
                response.send_error(error, cancelled.as_ref());
                return None;
            }
        };
        let speculative = matches!(
            admitted.plan.decoder,
            engine::plan::DecoderPlan::Speculative(_)
        );
        let max_new_tokens = match self.scheduled_output_budget(
            prompt_tokens,
            requested_max_new_tokens,
            block_size,
            speculative,
        ) {
            Ok(max_new_tokens) => max_new_tokens,
            Err(error) => {
                self.inner.clear_scheduled_media_spec(seq_id);
                if newly_assigned {
                    self.owner_sequences.remove(&owner_id);
                    self.owner_states.remove(&owner_id);
                }
                response.send_error(Error::from_reason(error), cancelled.as_ref());
                return None;
            }
        };
        admitted.params.max_new_tokens = max_new_tokens as i32;
        let requested_tokens =
            engine::scheduler::scheduled_materialized_tokens(prompt_tokens, max_new_tokens);
        let on_demand = self.inner.scheduler_books_on_demand();
        let (reservation_blocks, booked_tokens) =
            scheduled_booking(on_demand, prompt_tokens, max_new_tokens, block_size);
        let reservation_state_bytes =
            self.inner
                .recurrent_state_bytes()
                .saturating_add(if speculative {
                    self.inner.scheduled_draft_state_bytes(if on_demand {
                        booked_tokens
                    } else {
                        requested_tokens
                    })
                } else {
                    0
                });
        if !self.scratch {
            admitted.params.extra_eos_ids = self.inner.extra_eos_ids();
        }
        Some(Box::new(PreparedTurn {
            reservation_state_bytes,
            extra_breaks,
            admitted,
            response,
            cancelled,
            owner_id,
            seq_id,
            newly_assigned,
            reservation_blocks,
            block_size,
            requested_tokens,
            claim: None,
            resource_wait: ResourceWait::default(),
            enqueued_at: arrival.at,
            ttft: TtftClock::queued(self.timeline.since(&arrival.mark)),
            held: false,
            order: None,
            overtaken: 0,
            stored_prefix: std::cell::Cell::new(None),
            coalesce: None,
            coalesce_exhausted: false,
            fallback_cmd: None,
            pool_grow_baseline: None,
        }))
    }

    /// Tokens one scheduled turn can use: the family's planned window, else
    /// the max pool after recurrent state. An on-demand speculative turn's
    /// draft state grows outside the pool with every row, so its planned
    /// window also pays the draft state it holds at its last row.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn scheduled_turn_window(&self, block_size: u32, speculative: bool) -> u32 {
        self.inner
            .planned_turn_window(speculative && self.inner.scheduler_books_on_demand())
            .unwrap_or_else(|| self.pool_turn_window(block_size))
    }

    /// Tokens one scheduled turn can use in the max pool after recurrent
    /// state.
    fn pool_turn_window(&self, block_size: u32) -> u32 {
        let trained_context = u32::try_from(self.inner.max_position_embeddings())
            .unwrap_or(1)
            .max(1);
        let adapter = self.inner.paged_adapter();
        let pool_tokens = adapter
            .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::max_capacity_tokens)
            .unwrap_or(trained_context);
        let bytes_per_block = adapter
            .map(|adapter| adapter.bytes_per_block().unwrap_or(0))
            .unwrap_or(0);
        pool_tokens_after_recurrent(
            pool_tokens,
            block_size,
            bytes_per_block,
            self.inner.recurrent_state_bytes(),
        )
    }

    /// A scheduled turn's output budget: the request clamped to the turn's
    /// window by the family's rule
    /// ([`HybridSchedulerBackend::scheduler_output_budget_is_rest_of_window`]).
    #[cfg(not(feature = "test-hooks"))]
    fn scheduled_output_budget(
        &self,
        prompt_tokens: u32,
        requested_max_new_tokens: u32,
        block_size: u32,
        speculative: bool,
    ) -> std::result::Result<u32, String> {
        self.scheduled_output_budget_impl(
            prompt_tokens,
            requested_max_new_tokens,
            block_size,
            speculative,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn scheduled_output_budget(
        &self,
        prompt_tokens: u32,
        requested_max_new_tokens: u32,
        block_size: u32,
        speculative: bool,
    ) -> std::result::Result<u32, String> {
        self.scheduled_output_budget_impl(
            prompt_tokens,
            requested_max_new_tokens,
            block_size,
            speculative,
        )
    }

    fn scheduled_output_budget_impl(
        &self,
        prompt_tokens: u32,
        requested_max_new_tokens: u32,
        block_size: u32,
        speculative: bool,
    ) -> std::result::Result<u32, String> {
        let trained_context = u32::try_from(self.inner.max_position_embeddings())
            .unwrap_or(1)
            .max(1);
        let planned = self
            .inner
            .planned_turn_window(speculative && self.inner.scheduler_books_on_demand());
        let context = scheduled_window(
            trained_context,
            planned,
            planned.unwrap_or_else(|| self.pool_turn_window(block_size)),
            scheduler_per_seq_context_override(),
        );
        engine::scheduler::clamp_scheduled_output_tokens(
            prompt_tokens,
            requested_max_new_tokens,
            context,
            self.inner.scheduler_output_budget_is_rest_of_window(),
        )
    }

    fn cleanup_rejected_prepared(&mut self, prepared: &mut PreparedTurn) {
        self.release_coalesce_pin(prepared);
        self.inner.clear_scheduled_media_spec(prepared.seq_id);
        if prepared.newly_assigned {
            self.owner_states.remove(&prepared.owner_id);
            self.owner_sequences.remove(&prepared.owner_id);
            self.inner.release_scheduled_recurrent_for(prepared.seq_id);
            self.inner.release_scheduled_speculation(prepared.seq_id);
        }
    }

    fn fallback_prepared_exclusive(
        &mut self,
        mut prepared: Box<PreparedTurn>,
    ) -> AdmitPreparedOutcome<B> {
        self.cleanup_rejected_prepared(&mut prepared);
        let PreparedTurn {
            response,
            cancelled,
            fallback_cmd,
            ..
        } = *prepared;
        if let Some(fallback) = fallback_cmd {
            let arrival = fallback.arrival;
            let orig_cmd = fallback.into_chat_cmd(response, cancelled);
            return AdmitPreparedOutcome::FallbackExclusive(Queued::new(
                ModelCommand::from_chat(orig_cmd),
                arrival,
                true,
            ));
        }
        response.send_error(
            Error::from_reason(format!(
                "{} cached-media prefix vanished without fallback command",
                B::SCHEDULER_NAME
            )),
            cancelled.as_ref(),
        );
        AdmitPreparedOutcome::Finished
    }

    /// Idle parked recurrent row that is not the candidate and is not in the
    /// scheduler's running/waiting set. Unit-cap eviction only. A family on
    /// the ledger evicts the oldest by its owner's stamp.
    #[cfg(not(feature = "test-hooks"))]
    fn idle_recurrent_victim(&self, seq_id: SeqId) -> Option<SeqId> {
        self.idle_recurrent_victim_impl(seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn idle_recurrent_victim(&self, seq_id: SeqId) -> Option<SeqId> {
        self.idle_recurrent_victim_impl(seq_id)
    }

    fn idle_recurrent_victim_impl(&self, seq_id: SeqId) -> Option<SeqId> {
        let idle = self.owner_sequences.values().copied().filter(|&candidate| {
            candidate != seq_id
                && self.inner.has_scheduled_recurrent(candidate)
                && !self.scheduler.contains_seq(candidate)
        });
        if self.inner.reclaims_in_order() {
            idle.min_by_key(|&candidate| (self.owner_stamp(candidate), candidate))
        } else {
            idle.min()
        }
    }

    /// The turn-end stamp of an idle owner's kept table, on the model's
    /// cache clock.
    fn owner_stamp(&self, seq_id: SeqId) -> u64 {
        self.owner_last_used
            .get(&seq_id)
            .copied()
            .or_else(|| {
                self.inner
                    .paged_adapter()
                    .and_then(|adapter| adapter.turn_end_stamp(seq_id))
            })
            .unwrap_or(0)
    }

    /// Idle owner that holds a recurrent row or a keep-live/cache table.
    /// Used by memory-denial reclaim only; unit-cap stays rec-only.
    #[cfg(not(feature = "test-hooks"))]
    fn idle_memory_victim(&self, seq_id: SeqId) -> Option<SeqId> {
        self.idle_owners(seq_id).first().copied()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn idle_memory_victim(&self, seq_id: SeqId) -> Option<SeqId> {
        self.idle_owners(seq_id).first().copied()
    }

    /// Every owner [`Self::idle_memory_victim`] may pick, ordered least
    /// recently used first (by [`Self::owner_stamp`], with `SeqId` ascending
    /// as tie-breaker).
    fn idle_owners(&self, seq_id: SeqId) -> Vec<SeqId> {
        let mut candidates: Vec<SeqId> = self.owner_sequences.values().copied().collect();
        if let Some(adapter) = self.inner.paged_adapter() {
            candidates.extend(adapter.live_seq_ids());
        }
        candidates.extend(self.inner.extra_live_kv_seq_ids());
        candidates.sort_unstable();
        candidates.dedup();
        candidates.retain(|&candidate| {
            candidate != seq_id
                && !self.scheduler.contains_seq(candidate)
                && (self.inner.has_scheduled_recurrent(candidate)
                    || self.inner.scheduler_materialized_blocks(candidate) > 0
                    || self
                        .inner
                        .paged_adapter()
                        .is_some_and(|adapter| adapter.block_table_for(candidate).is_some()))
        });
        candidates.sort_unstable_by_key(|&candidate| (self.owner_stamp(candidate), candidate));
        candidates
    }

    /// Releases an idle owner's row, draft state and table.
    fn release_owner(&mut self, seq_id: SeqId) -> bool {
        self.inner.release_scheduled_recurrent_for(seq_id);
        self.inner.release_scheduled_speculation(seq_id);
        if let Err(error) = self.inner.release_scheduled_cache(seq_id) {
            tracing::warn!(
                "{} could not release idle owner {seq_id} for a blocked step: {error:?}",
                B::SCHEDULER_NAME
            );
            return false;
        }
        self.owner_last_used.remove(&seq_id);
        true
    }

    /// Keep the live-unit residency cap as a queueing boundary. An idle warm
    /// row may be discarded because its owner history can rebuild the exact
    /// GDN state through the ordinary prefix-prime path; a scheduler-owned row
    /// is never evicted here.
    #[cfg(not(feature = "test-hooks"))]
    fn ensure_recurrent_slot(&mut self, seq_id: SeqId) -> bool {
        self.ensure_recurrent_slot_impl(seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn ensure_recurrent_slot(&mut self, seq_id: SeqId) -> bool {
        self.ensure_recurrent_slot_impl(seq_id)
    }

    fn ensure_recurrent_slot_impl(&mut self, seq_id: SeqId) -> bool {
        if self.inner.can_activate_scheduled_recurrent(seq_id) {
            return true;
        }
        let Some(victim) = self.idle_recurrent_victim(seq_id) else {
            return false;
        };
        self.inner.release_scheduled_recurrent_for(victim);
        self.inner.release_scheduled_speculation(victim);
        self.inner.can_activate_scheduled_recurrent(seq_id)
    }

    /// Drop one idle parked recurrent row and/or unpin its keep-live KV so
    /// published full blocks drop to prefix-cache `ref_count == 1` (evictable).
    /// `Ok(false)` means no victim or the same victim is still eligible.
    /// Production admit uses [`Self::reclaim_one_idle_scheduled_with`] so tests
    /// can inject a failing unpin; this wrapper is test-only.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn reclaim_one_idle_scheduled(&mut self, seq_id: SeqId) -> Result<bool> {
        self.reclaim_one_idle_scheduled_with(seq_id, B::release_scheduled_cache)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn enable_continuous_batching(&mut self) {
        self.enabled = true;
    }

    /// Every turn runs whole in the exclusive lane, as under
    /// `MLX_SERVE_FORCE_SERIAL=1`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn serve_whole_turns(&mut self) {
        self.enabled = false;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn scheduler_stats(&self) -> &crate::engine::scheduler::SchedulerStats {
        self.scheduler.stats()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn live_turns(&self) -> usize {
        self.scheduler.waiting_len() + self.scheduler.running_len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn has_prepared_waiting(&self) -> bool {
        self.prepared_waiting.is_some()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn turn_mut(
        &mut self,
        seq_id: SeqId,
    ) -> Option<&mut TurnState<ScheduledTurn<B::PrefixState>>> {
        self.scheduler.turn_mut(seq_id)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn preempt_running(&mut self, seq_id: SeqId) -> bool {
        let Some(turn) = self.scheduler.preempt_running(seq_id) else {
            return false;
        };
        self.handle_preempted(PreemptedTurn {
            turn,
            blocked: false,
        });
        true
    }

    /// The next lane admission's prefix preparation fails with `reason`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_next_prefix(&mut self, reason: &'static str) {
        self.prefix_failure = Some(reason);
    }

    /// The next step that plans rows fails in its executor with `reason`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_next_step(&mut self, reason: &'static str) {
        self.step_failure = Some(reason);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn resume_preempted(&mut self) {
        self.try_resume_preempted();
    }

    /// Runs one scheduler step whose rows execute after `before_execute`,
    /// i.e. after the step's cancel snapshot, and settles it.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn step_after_snapshot(&mut self, before_execute: impl FnMut()) -> bool {
        struct Hooked<'a, B: HybridSchedulerBackend, F> {
            executor: HybridStepExecutor<'a, B>,
            before_execute: F,
        }
        impl<B: HybridSchedulerBackend, F: FnMut()> StepExecutor<ScheduledTurn<B::PrefixState>>
            for Hooked<'_, B, F>
        {
            type Error = Error;

            fn execute(
                &mut self,
                plan: &StepPlan,
                running: &mut [TurnState<ScheduledTurn<B::PrefixState>>],
            ) -> std::result::Result<StepResult, Self::Error> {
                (self.before_execute)();
                self.executor.execute(plan, running)
            }
        }
        self.begin_scheduled_step();
        let Ok(Ok((plan, claims))) = self.plan_and_claim() else {
            return false;
        };
        let policy = self.judge_policy();
        let mut hooked = Hooked {
            executor: HybridStepExecutor::new(&mut self.inner),
            before_execute,
        };
        let Ok(action) = self
            .scheduler
            .finish_step(plan, &claims.grants, &mut hooked, policy)
        else {
            return false;
        };
        if !matches!(action, SchedulerAction::Stepped { .. }) {
            return false;
        }
        self.settle_step(action);
        true
    }

    #[cfg(not(feature = "test-hooks"))]
    fn reclaim_one_idle_scheduled_with<F>(
        &mut self,
        seq_id: SeqId,
        release_cache: F,
    ) -> Result<bool>
    where
        F: FnOnce(&mut B, SeqId) -> Result<()>,
    {
        self.reclaim_one_idle_scheduled_with_impl(seq_id, release_cache)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reclaim_one_idle_scheduled_with<F>(
        &mut self,
        seq_id: SeqId,
        release_cache: F,
    ) -> Result<bool>
    where
        F: FnOnce(&mut B, SeqId) -> Result<()>,
    {
        self.reclaim_one_idle_scheduled_with_impl(seq_id, release_cache)
    }

    fn reclaim_one_idle_scheduled_with_impl<F>(
        &mut self,
        seq_id: SeqId,
        release_cache: F,
    ) -> Result<bool>
    where
        F: FnOnce(&mut B, SeqId) -> Result<()>,
    {
        let Some(victim) = self.idle_memory_victim(seq_id) else {
            return Ok(false);
        };
        self.inner.release_scheduled_recurrent_for(victim);
        self.inner.release_scheduled_speculation(victim);
        release_cache(&mut self.inner, victim)?;
        Ok(self.idle_reclaim_made_progress(seq_id, victim))
    }

    /// Synchronizes all active scheduled sequence IDs (`Waiting`, `Running`, `WaitingForSsd`)
    /// into the backend so auxiliary KV reclaim (e.g. Group 1 SWA) never evicts a live lane.
    fn sync_active_scheduled_seqs(&mut self) {
        let mut active = self.scheduler.live_seq_ids();
        active.extend(self.pending_restores.keys().copied());
        active.sort_unstable();
        active.dedup();
        self.inner.set_active_scheduled_seqs(&active);
    }

    /// Idle owners, one at a time, until one gives back pool blocks or a
    /// parked row (a speculative step's fit counts idle rows). True only
    /// when free plus reclaimable blocks grew or the parked rows shrank, so
    /// the blocked rows retry and the loop is bounded by what is idle.
    fn reclaim_idle_owners(&mut self, victim: SeqId) -> bool {
        let snapshot = |state: &Self| state.inner.scheduler_cache_snapshot().ok().flatten();
        let available = |snapshot: &SchedulerCacheSnapshot| {
            u64::from(snapshot.blocks.free_blocks) + u64::from(snapshot.blocks.reclaimable_blocks)
        };
        let Some(current) = snapshot(self) else {
            return false;
        };
        let before = available(&current);
        let rows_before = self.inner.scheduled_recurrent_bytes();
        while let Some(owner) = self.idle_memory_victim(victim) {
            if !self.release_owner(owner) {
                return false;
            }
            if snapshot(self).is_some_and(|after| available(&after) > before)
                || self.inner.scheduled_recurrent_bytes() < rows_before
            {
                return true;
            }
            if self.idle_memory_victim(victim) == Some(owner) {
                return false;
            }
        }
        false
    }

    /// Ends the step's completed turns and settles its blocked rows. False
    /// when a row blocked: no victim resumes in the same round.
    #[cfg(not(feature = "test-hooks"))]
    fn settle_step(&mut self, step: Action<B>) -> bool {
        self.settle_step_impl(step)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn settle_step(&mut self, step: Action<B>) -> bool {
        self.settle_step_impl(step)
    }

    fn settle_step_impl(&mut self, step: Action<B>) -> bool {
        let SchedulerAction::Stepped {
            completed,
            preempted,
            blocked_alone,
            blocked,
            progressed,
            planned,
            ..
        } = step
        else {
            return true;
        };
        let ledger = self.judge_policy() == JudgePolicy::Ledger;
        let mut completed = completed;
        if ledger {
            for turn in &mut completed {
                self.note_gpu_oom(&mut turn.payload.failure);
            }
            // Splash restarts on `metal_out_of_memory` however the step's
            // requests ended: MLX may raise one row's failed command in a
            // peer's, so no row of the step completes.
            if let Some(detail) = self.gpu_oom.clone() {
                let error = if detail.starts_with("metal_out_of_memory:") {
                    detail
                } else {
                    crate::engine::governor::metal_out_of_memory(&detail)
                };
                for turn in &mut completed {
                    if turn.payload.failure.is_none() {
                        turn.payload.failure = Some(Error::from_reason(error.clone()));
                    }
                }
            }
        }
        let had_active_ssd_kv = self.inner.has_active_ssd_kv();
        let preempted_seq = preempted.as_ref().map(|p| p.turn.seq_id);
        let preempted_had_kv = preempted_seq
            .is_some_and(|seq_id| self.inner.scheduler_materialized_blocks(seq_id) > 0);
        let preempted_had_recurrent =
            preempted_seq.is_some_and(|seq_id| self.inner.has_scheduled_recurrent(seq_id));
        let free_blocks_before_completed = had_active_ssd_kv
            .then(|| {
                self.inner
                    .scheduler_cache_snapshot()
                    .ok()
                    .flatten()
                    .map(|snapshot| snapshot.blocks.free_blocks)
            })
            .flatten();
        let mut invalidated_during_settle = HashSet::new();
        for turn in completed {
            invalidated_during_settle.extend(self.finish_completed_impl(turn));
        }
        if ledger {
            return self.settle_blocked(blocked, progressed, &planned);
        }
        if let Some(seq_id) = blocked_alone {
            self.handle_blocked_alone(seq_id);
            return false;
        }
        let Some(mut preempted) = preempted else {
            return true;
        };
        let seq_id = preempted.turn.seq_id;
        let preempted_state_lost = |state: &Self, invalidated: &HashSet<SeqId>| {
            invalidated.contains(&seq_id)
                || (had_active_ssd_kv && !state.inner.has_active_ssd_kv())
                || (preempted_had_kv && state.inner.scheduler_materialized_blocks(seq_id) == 0)
                || (preempted_had_recurrent && !state.inner.has_scheduled_recurrent(seq_id))
        };
        // Never reinstate a detached turn in place if completing a sibling or
        // tearing down a poisoned `SsdKvPool` destroyed its live KV/recurrent
        // state: rewind it through preemption replay so it rebuilds from prompt
        // context on the recovered pool.
        if preempted_state_lost(self, &invalidated_during_settle) {
            self.rewind_invalidated_turn(preempted.turn);
            return false;
        }
        if self.inner.scheduler_books_on_demand() {
            // Its caches stay resident until handle_preempted releases them.
            preempted.turn.block_reservation_active = true;
            preempted.turn.recurrent_state_reservation_active = true;
            let completed_freed_ssd_slabs = free_blocks_before_completed.is_some_and(|before| {
                self.inner.has_active_ssd_kv()
                    && self
                        .inner
                        .scheduler_cache_snapshot()
                        .ok()
                        .flatten()
                        .is_some_and(|after| after.blocks.free_blocks > before)
            });
            if completed_freed_ssd_slabs {
                self.scheduler.reinstate_running(preempted.turn);
                return false;
            }
            let reclaimed = self.reclaim_idle_owners(seq_id);
            invalidated_during_settle.extend(self.take_and_reconcile_ssd_kv_recovery());
            if preempted_state_lost(self, &invalidated_during_settle) {
                self.rewind_invalidated_turn(preempted.turn);
                return false;
            }
            if reclaimed {
                self.scheduler.reinstate_running(preempted.turn);
                return false;
            }
            if self.inner.supports_scheduled_ssd_kv()
                && !self.inner.has_active_ssd_kv()
                && !self.scheduler.has_non_preemptible_live_turn()
            {
                let promo = self
                    .inner
                    .prepare_scheduled_ssd_kv_for_turn(seq_id, 0, None, true);
                invalidated_during_settle.extend(self.take_and_reconcile_ssd_kv_recovery());
                if preempted_state_lost(self, &invalidated_during_settle) {
                    self.rewind_invalidated_turn(preempted.turn);
                    return false;
                }
                if matches!(promo, Ok(ScheduledSsdKvPromotion::Active)) {
                    self.scheduler.reinstate_running(preempted.turn);
                    return false;
                }
            }
        }
        self.handle_preempted(*preempted);
        false
    }

    /// A family whose rows claim their memory is judged as Splash's;
    /// every other family keeps the preempt-the-newest policy.
    #[cfg(not(feature = "test-hooks"))]
    fn judge_policy(&self) -> JudgePolicy {
        self.judge_policy_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn judge_policy(&self) -> JudgePolicy {
        self.judge_policy_impl()
    }

    fn judge_policy_impl(&self) -> JudgePolicy {
        if self.inner.reclaims_in_order() {
            JudgePolicy::Ledger
        } else {
            JudgePolicy::Legacy
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn memory_governor(&self) -> &'static Governor {
        self.inner
            .memory_governor()
            .unwrap_or_else(crate::engine::governor::governor)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn memory_governor(&self) -> &'static Governor {
        self.inner
            .memory_governor()
            .unwrap_or_else(crate::engine::governor::governor)
    }

    /// A request failed `capacity_exhausted` for `failure`. A scratch turn
    /// is not a request: the governor's counters are process-wide, and its
    /// failure is left for the start's retry.
    fn count_capacity_exhausted(&self, failure: Option<Failure>) {
        if self.scratch {
            crate::engine::governor::governor::start_refused(failure);
        } else {
            self.memory_governor().capacity_exhausted();
        }
    }

    /// A request's resource wait timed out; not counted for a scratch turn.
    fn count_resource_timeout(&self) {
        if !self.scratch {
            self.memory_governor().resource_timed_out();
        }
    }

    /// The KV a lane holds now, in tokens (Splash `Engine::kvCapacity`).
    fn kv_capacity(&self, seq_id: SeqId) -> u32 {
        self.inner
            .scheduler_materialized_blocks(seq_id)
            .saturating_mul(
                self.inner
                    .paged_adapter()
                    .map_or(0, |adapter| adapter.block_size()),
            )
    }

    fn yields_before(&self, a: SeqId, b: SeqId) -> bool {
        let running = self.scheduler.running();
        let turn = |seq_id: SeqId| running.iter().find(|turn| turn.seq_id == seq_id);
        match (turn(a), turn(b)) {
            (Some(a), Some(b)) => a.yields_before(b),
            _ => false,
        }
    }

    /// Splash `Engine::prepare` after its claims, and `Engine::refuse`. A
    /// refusal no transfer returns and that is not KV yields the lane to
    /// yield first when it holds its memory outside the step and yields
    /// before the refused row. Otherwise a step that ran some rows replans
    /// the refused ones at the next step, and a step that ran none waits
    /// for memory on its way back, or judges the row that yields first. A
    /// settled row, and every row of a scratch scheduler, fails at once.
    #[cfg(not(feature = "test-hooks"))]
    fn settle_blocked(
        &mut self,
        blocked: Vec<(SeqId, Denial)>,
        progressed: bool,
        planned: &[SeqId],
    ) -> bool {
        self.settle_blocked_impl(blocked, progressed, planned)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn settle_blocked(
        &mut self,
        blocked: Vec<(SeqId, Denial)>,
        progressed: bool,
        planned: &[SeqId],
    ) -> bool {
        self.settle_blocked_impl(blocked, progressed, planned)
    }

    fn settle_blocked_impl(
        &mut self,
        blocked: Vec<(SeqId, Denial)>,
        progressed: bool,
        planned: &[SeqId],
    ) -> bool {
        let (failed, blocked): (Vec<_>, Vec<_>) = blocked
            .into_iter()
            .partition(|(_, denial)| denial.settled || self.scratch);
        for &(seq_id, denial) in &failed {
            self.fail_refused(seq_id, &denial);
        }
        if blocked.is_empty() {
            return failed.is_empty();
        }
        let yielding = self.scheduler.lane_to_yield();
        if let Some(yielding) = yielding
            && !planned.contains(&yielding)
            && let Some((_, denial)) = blocked.iter().find(|(seq_id, denial)| {
                denial.blocks.is_none() && !denial.pending && self.yields_before(yielding, *seq_id)
            })
        {
            let failure = denial.failure;
            let target = self.kv_capacity(yielding);
            self.yield_lane(yielding, target, failure);
            return false;
        }
        // An executor-reported BlockRefusal (e.g. Inkling2 Group 1 SWA shortfall after
        // Group 0's ledger claim passed) must reclaim idle owners even when active peer
        // lanes progressed in this step, otherwise decoding peers starve the blocked prefill.
        if let Some(&(seq_id, _)) = blocked.iter().find(|(_, denial)| {
            denial.blocks == Some(BlockRefusal::default()) && denial.failure.is_none()
        }) && self.reclaim_idle_owners(seq_id)
        {
            return false;
        }
        if progressed {
            return false;
        }
        if blocked.iter().any(|(_, denial)| denial.pending) {
            self.defer_blocked(&blocked);
            return false;
        }
        let Some(&(victim, denial)) = blocked.iter().reduce(|left, right| {
            if self.yields_before(right.0, left.0) {
                right
            } else {
                left
            }
        }) else {
            return false;
        };
        let yielding = yielding.filter(|&seq_id| self.inner.seq_preemptible(seq_id));
        let judged_seq = yielding.unwrap_or(victim);
        match judge(&denial, self.scheduler.another_resident(judged_seq)) {
            Verdict::Wait => self.defer_blocked(&blocked),
            Verdict::Yield => {
                if let Some(yielding) = yielding {
                    let target = if blocked.iter().any(|(seq_id, _)| *seq_id == yielding) {
                        self.row_work_ends
                            .get(&yielding)
                            .copied()
                            .unwrap_or_else(|| self.kv_capacity(yielding))
                    } else {
                        self.kv_capacity(yielding)
                    };
                    self.yield_lane(yielding, target, denial.failure);
                } else if self
                    .scheduler
                    .running()
                    .iter()
                    .any(|turn| !blocked.iter().any(|(seq_id, _)| *seq_id == turn.seq_id))
                {
                    self.defer_blocked(&blocked);
                } else {
                    self.fail_refused(victim, &denial);
                }
            }
            Verdict::Fail => {
                // An executor-reported BlockRefusal (e.g. Inkling2 Group 1 SWA shortfall after
                // Group 0's ledger claim passed) may be satisfied by reclaiming an idle owner
                // before failing `capacity_exhausted`.
                if denial.blocks == Some(BlockRefusal::default())
                    && denial.failure.is_none()
                    && self.reclaim_idle_owners(victim)
                {
                    return false;
                }
                self.fail_refused(victim, &denial);
            }
        }
        false
    }

    /// The running row `seq_id`, refused `denial`, fails
    /// `capacity_exhausted`.
    fn fail_refused(&mut self, seq_id: SeqId, denial: &Denial) {
        let what = if denial.blocks.is_some() {
            "KV target"
        } else {
            "draft state"
        };
        let error = capacity_exhausted(what, denial.failure, &page_shortfall(denial.blocks));
        self.count_capacity_exhausted(denial.failure);
        if let Some(turn) = self.scheduler.take_running(seq_id) {
            self.fail_preempted(turn, error);
        }
    }

    /// Splash `refuse`'s wait: every refused lane takes a retry deadline.
    fn defer_blocked(&mut self, blocked: &[(SeqId, Denial)]) {
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        let (now, epoch) = (governor.now(), governor.epoch(model));
        let admissions = self.admissions;
        for (seq_id, denial) in blocked {
            if let Some(turn) = self.scheduler.running_turn_mut(*seq_id) {
                defer_resource_retry(
                    &mut turn.resource_wait,
                    now,
                    denial,
                    WaitReason::Memory,
                    true,
                    admissions,
                    epoch,
                );
            }
        }
    }

    /// Splash `Engine::admit`'s KV refusal for a scheduled prepare (the
    /// chain it restores, the pool grown for it): the scheduler judges what
    /// the prepare's claim left beside the resident lanes. `None`: the
    /// prepare failed for anything but memory. `Some(Err)`: the request
    /// fails `capacity_exhausted`. `Some(Ok)`: it waits, deferred.
    fn prefix_refused(
        &mut self,
        seq_id: SeqId,
        wait: &mut ResourceWait,
        has_lane: bool,
    ) -> Option<std::result::Result<(), Error>> {
        let denial = crate::engine::governor::governor::take_lane_denial()?;
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        if judge(&denial, self.scheduler.another_resident(seq_id)) == Verdict::Fail {
            self.count_capacity_exhausted(denial.failure);
            return Some(Err(Error::from_reason(capacity_exhausted(
                "KV target",
                denial.failure,
                &page_shortfall(denial.blocks),
            ))));
        }
        defer_resource_retry(
            wait,
            governor.now(),
            &denial,
            WaitReason::Memory,
            has_lane,
            self.admissions,
            governor.epoch(model),
        );
        Some(Ok(()))
    }

    /// Splash `Engine::suspendForGrowth` → `suspendLane`: the lane is
    /// vacated (its KV released, its history to replay), takes `target`
    /// tokens of KV at once when it resumes, and waits as a memory
    /// refusal; the resident lanes drain first.
    fn yield_lane(&mut self, seq_id: SeqId, target: u32, failure: Option<Failure>) {
        let Some(mut turn) = self.scheduler.preempt_running(seq_id) else {
            return;
        };
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        let (now, epoch) = (governor.now(), governor.epoch(model));
        // A lane vacated before its first step drops its admission's cell
        // bytes: its resume reserves them again.
        turn.payload.cell = None;
        turn.payload.draft_lane = None;
        turn.resume_target = target;
        defer_resource_retry(
            &mut turn.resource_wait,
            now,
            &Denial {
                failure,
                ..Denial::default()
            },
            WaitReason::Memory,
            true,
            self.admissions,
            epoch,
        );
        governor.lane_suspended(model, now, failure);
        let blocked = self.row_work_ends.contains_key(&seq_id);
        self.handle_preempted(PreemptedTurn { turn, blocked });
    }

    /// Splash `Engine::growthClass`: the lane that yields first reaches
    /// only ordinary units while another lane is resident.
    fn growth_class(&self, seq_id: SeqId) -> ReachClass {
        if self.scheduler.lane_to_yield() == Some(seq_id) && self.scheduler.another_resident(seq_id)
        {
            ReachClass::Ordinary
        } else {
            ReachClass::InUse
        }
    }

    /// Splash `Engine::commit` ends a lane at its stop or length token, so
    /// a decode row whose un-emitted pending token ends the turn writes
    /// nothing: its step finishes it without a forward. The observer stop
    /// is left out (observing mutates it).
    fn pending_ends_turn(turn: &mut Turn<B>) -> bool {
        if turn.payload.pending_token_emitted {
            return false;
        }
        let Some(&token) = turn.token_history.last() else {
            return false;
        };
        if token == turn.payload.eos_id
            || turn.payload.extra_eos_ids.contains(&token)
            || turn.payload.generated_tokens.len() + 1
                >= turn.payload.params.max_new_tokens.max(0) as usize
        {
            return true;
        }
        turn.payload.generated_tokens.push(token);
        let repetition = check_repetition_cutoff(
            &turn.payload.generated_tokens,
            turn.payload.params.max_consecutive_tokens,
            turn.payload.params.max_ngram_repeats,
            turn.payload.params.ngram_size,
        );
        turn.payload.generated_tokens.pop();
        repetition.is_some()
    }

    /// Read-only view of a currently running scheduled turn, for family-specific
    /// `claim_step_rows` headroom checks.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn running_turn(
        &self,
        seq_id: SeqId,
    ) -> Option<&TurnState<ScheduledTurn<B::PrefixState>>> {
        self.running_turn_inner(seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn running_turn(&self, seq_id: SeqId) -> Option<&TurnState<ScheduledTurn<B::PrefixState>>> {
        self.running_turn_inner(seq_id)
    }

    fn running_turn_inner(
        &self,
        seq_id: SeqId,
    ) -> Option<&TurnState<ScheduledTurn<B::PrefixState>>> {
        self.scheduler
            .running()
            .iter()
            .find(|turn| turn.seq_id == seq_id)
    }

    /// Whether `seq_id` is a running decode turn whose un-emitted pending seed
    /// token already ends the turn (so this step writes 0 KV rows).
    pub(crate) fn decode_row_pending_ends_turn(&mut self, seq_id: SeqId) -> bool {
        self.scheduler
            .running_turn_mut(seq_id)
            .is_some_and(Self::pending_ends_turn)
    }

    /// Splash `Engine::prepare`'s claims: in plan order each row grows its
    /// lane to its work end under its request's InService claim
    /// (`growLane`), a speculative row's draft-state growth (a prefill
    /// slice's draft K/V too) a bytes claim under the same one. A granted
    /// row's wait ends; a denied row notes its refusal. A row refused for
    /// anything but memory runs and fails in its step. A row whose pending
    /// token ends its turn claims nothing.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn claim_rows_in_order(&mut self, plan: &StepPlan) -> StepClaims {
        self.claim_rows_in_order_impl(plan)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn claim_rows_in_order(&mut self, plan: &StepPlan) -> StepClaims {
        self.claim_rows_in_order_impl(plan)
    }

    fn claim_rows_in_order_impl(&mut self, plan: &StepPlan) -> StepClaims {
        self.inner.sync_state_marks();
        self.row_work_ends.clear();
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        let mut claims = StepClaims {
            grants: Vec::with_capacity(plan.rows.len()),
            reservations: Vec::new(),
        };
        for row in &plan.rows {
            // A cancelled or stopped row ends in its step and grows nothing.
            if row.cancel_snapshot {
                claims.grants.push(None);
                continue;
            }
            let reach = self.growth_class(row.seq_id);
            let Some(turn) = self.scheduler.running_turn_mut(row.seq_id) else {
                claims.grants.push(None);
                continue;
            };
            if row.kind == StepKind::Decode && Self::pending_ends_turn(turn) {
                claims.grants.push(None);
                continue;
            }
            let work_end = row_work_end(row, turn);
            let hold_ended = turn.resource_wait.hold_ended;
            let draft_from = match row.kind {
                StepKind::Prefill => row.token_start,
                StepKind::Decode => turn.num_computed_tokens,
            };
            let speculative = turn.payload.scheduled_speculation.is_some();
            let mut spec = ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 0,
                rank: turn.claim_rank(),
                reach,
                timing: NeedTiming::CanWait,
            };
            let claim = match &turn.payload.claim {
                Some(handle) => handle.claim(),
                None => {
                    spec.request_id = crate::engine::governor::governor::next_request_id();
                    let handle = governor.open(spec, model);
                    let claim = handle.claim();
                    turn.payload.claim = Some(handle);
                    claim
                }
            };
            spec.request_id = governor.spec(claim.id).map_or(0, |open| open.request_id);
            let draft_bytes = if speculative {
                self.inner
                    .scheduled_draft_state_held_bytes(work_end)
                    .saturating_sub(self.inner.scheduled_draft_state_held_bytes(draft_from))
            } else {
                0
            };
            let lane_bytes = if speculative {
                self.inner.scheduled_lane_state_bytes()
            } else {
                0
            };
            let seq_id = row.seq_id;
            let mut units = SchedUnits {
                state: &mut *self,
                claimant: seq_id,
                kept: &[],
            };
            let allocation = allocate(
                claim,
                spec,
                Refusal::Waits,
                hold_ended,
                &mut units,
                |units| {
                    let kv = ensure_tokens(
                        units.state.inner.paged_adapter_mut(),
                        seq_id,
                        work_end,
                        claim,
                    );
                    let state = (kv.granted() && draft_bytes > 0)
                        .then(|| StateAdmission(governor.try_reserve(draft_bytes)));
                    RowAdmission { kv, state }
                },
            );
            let admission = allocation.admission;
            let denied = !admission.granted() && admission.memory_denied();
            let (now, epoch) = (governor.now(), governor.epoch(model));
            let Some(turn) = self.scheduler.running_turn_mut(row.seq_id) else {
                claims.grants.push(None);
                continue;
            };
            if denied {
                note_refusal(&mut turn.resource_wait, now, &allocation.denial, epoch);
                self.row_work_ends.insert(row.seq_id, work_end);
                claims.grants.push(Some(allocation.denial));
            } else {
                turn.resource_wait = Default::default();
                governor.ledger(|ledger| ledger.set_waiting(claim.id, false));
                if let Some(Ok(reservation)) = admission.state.map(|state| state.0) {
                    claims.reservations.push(reservation);
                }
                if let Some(mut cell) = turn.payload.cell.take() {
                    if lane_bytes > 0 {
                        turn.payload.draft_lane = Some(cell.split_off(lane_bytes));
                    }
                    claims.reservations.push(cell);
                }
                if row.kind == StepKind::Decode {
                    claims.reservations.extend(turn.payload.draft_lane.take());
                }
                claims.grants.push(None);
            }
        }
        claims
    }

    /// Splash `Engine::admit`'s claim class: a request starts beside a
    /// resident lane (`Start`, which reaches no state a turn uses) or alone
    /// in service.
    fn admission_spec(&self, seq_id: SeqId, request_id: u64, rank: ClaimRank) -> ClaimSpec {
        let start = self.scheduler.another_resident(seq_id);
        ClaimSpec {
            cls: if start {
                ClaimClass::Start
            } else {
                ClaimClass::InService
            },
            request_id,
            rank,
            reach: if start {
                ReachClass::Ordinary
            } else {
                ReachClass::InUse
            },
            timing: NeedTiming::CanWait,
        }
    }

    /// The request's claim, opened at its first admission attempt.
    fn request_claim(
        governor: &'static Governor,
        model: u64,
        slot: &mut Option<ClaimHandle<'static>>,
        spec: ClaimSpec,
    ) -> ClaimRef<'static> {
        slot.get_or_insert_with(|| governor.open(spec, model))
            .claim()
    }

    /// Splash `Engine::admit`'s state claim: the GDN cell `seq_id`
    /// activates and, for a speculative lane, its draft state's fixed part
    /// (Splash `CompositeStateLayout::laneBytes`), a bytes reservation (the
    /// arrays are allocated lazily). A live row reserves only the lane state
    /// its lane allocates again
    /// ([`HybridSchedulerBackend::scheduled_lane_state_bytes`]); `None`
    /// when it needs none.
    fn claim_cell(
        &mut self,
        seq_id: SeqId,
        kept: &[u32],
        claim: ClaimRef<'static>,
        spec: ClaimSpec,
        hold_ended: bool,
        speculative: bool,
    ) -> Option<crate::engine::governor::allocate::Allocation<StateAdmission<'static>>> {
        let lane = if speculative {
            self.inner.scheduled_lane_state_bytes()
        } else {
            0
        };
        let bytes = if self.inner.has_scheduled_recurrent(seq_id) {
            if lane == 0 {
                return None;
            }
            lane
        } else {
            let draft = if lane > 0 {
                lane
            } else if speculative {
                self.inner.scheduled_draft_state_held_bytes(0)
            } else {
                0
            };
            self.inner.recurrent_state_bytes().saturating_add(draft)
        };
        let governor = claim.governor;
        let mut units = SchedUnits {
            state: &mut *self,
            claimant: seq_id,
            kept,
        };
        Some(allocate(
            claim,
            spec,
            Refusal::Waits,
            hold_ended,
            &mut units,
            |_| StateAdmission(governor.try_reserve(bytes)),
        ))
    }

    /// Splash `Engine::admitQueued` + `Engine::admit` for a new request on
    /// the ledger. Nothing new starts while a lane is suspended or the
    /// resident lanes drain; the unit cap waits for a lane without a
    /// deadline. A refusal the judge fails gives up the request's own kept
    /// table first (`droppedLease`): the prepare looks its chain up again.
    fn admit_claimed(&mut self, prepared: &mut PreparedTurn) -> Admitted {
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        let seq_id = prepared.seq_id;
        let now = governor.now();
        if self.scheduler.has_preempted()
            || governor.draining_for_recovery(model, now, self.scheduler.has_resident())
            || !retry_ready(&prepared.resource_wait, now, governor.epoch(model))
        {
            return Admitted::Wait;
        }
        if !self.ensure_recurrent_slot(seq_id) {
            defer_resource_retry(
                &mut prepared.resource_wait,
                now,
                &Denial::default(),
                WaitReason::Concurrency,
                false,
                self.admissions,
                governor.epoch(model),
            );
            return Admitted::Wait;
        }
        let request_id = prepared
            .claim
            .as_ref()
            .and_then(|claim| governor.spec(claim.id()))
            .map_or_else(next_request_id, |spec| spec.request_id);
        let rank = ClaimRank {
            priority: 1,
            decoding: false,
            completed_tokens: 0,
            earliness: u64::MAX - request_id,
        };
        let spec = self.admission_spec(seq_id, request_id, rank);
        let claim = Self::request_claim(governor, model, &mut prepared.claim, spec);
        let hold_ended = prepared.resource_wait.hold_ended;
        let speculative = matches!(
            prepared.admitted.plan.decoder,
            engine::plan::DecoderPlan::Speculative(_)
        );
        let mut dropped_lease = false;
        loop {
            let Some(allocation) = self.claim_cell(
                seq_id,
                &prepared.admitted.tokens,
                claim,
                spec,
                hold_ended,
                speculative,
            ) else {
                return Admitted::Granted(None);
            };
            if let Ok(reservation) = allocation.admission.0 {
                prepared.resource_wait = ResourceWait::default();
                governor.ledger(|ledger| ledger.set_waiting(claim.id, false));
                return Admitted::Granted(Some(reservation));
            }
            let denial = allocation.denial;
            let verdict = judge(&denial, self.scheduler.another_resident(seq_id));
            if verdict == Verdict::Fail
                && !denial.settled
                && !dropped_lease
                && self.inner.scheduler_materialized_blocks(seq_id) > 0
            {
                dropped_lease = true;
                if self.inner.release_scheduled_cache(seq_id).is_ok() {
                    continue;
                }
            }
            if verdict == Verdict::Fail {
                self.count_capacity_exhausted(denial.failure);
                return Admitted::Fail(Error::from_reason(capacity_exhausted(
                    "request state",
                    denial.failure,
                    "",
                )));
            }
            defer_resource_retry(
                &mut prepared.resource_wait,
                governor.now(),
                &denial,
                WaitReason::Memory,
                false,
                self.admissions,
                governor.epoch(model),
            );
            return Admitted::Wait;
        }
    }

    /// Splash `Engine::admitQueued` + `Engine::admit` for a suspended
    /// request on the ledger: retried once its retry time came or the
    /// epoch moved, never while the resident lanes drain; its state claim
    /// covers its GDN cell.
    fn resume_cell(&mut self, turn: &mut Turn<B>) -> Admitted {
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        let seq_id = turn.seq_id;
        let (now, epoch) = (governor.now(), governor.epoch(model));
        if !retry_ready(&turn.resource_wait, now, epoch)
            || governor.draining_for_recovery(model, now, self.scheduler.has_resident())
        {
            return Admitted::Wait;
        }
        if !self.ensure_recurrent_slot(seq_id) {
            defer_resource_retry(
                &mut turn.resource_wait,
                now,
                &Denial::default(),
                WaitReason::Concurrency,
                false,
                self.admissions,
                epoch,
            );
            return Admitted::Wait;
        }
        let kept = turn.payload.preemption_replay.as_ref().map_or_else(
            || turn.payload.prompt_tokens.clone(),
            |replay| replay.tokens.clone(),
        );
        let (claim, spec) = self.resume_claim(turn);
        let hold_ended = turn.resource_wait.hold_ended;
        let speculative = turn.payload.scheduled_speculation.is_some();
        let Some(allocation) = self.claim_cell(seq_id, &kept, claim, spec, hold_ended, speculative)
        else {
            return Admitted::Granted(None);
        };
        if let Ok(reservation) = allocation.admission.0 {
            turn.resource_wait = ResourceWait::default();
            governor.ledger(|ledger| ledger.set_waiting(claim.id, false));
            return Admitted::Granted(Some(reservation));
        }
        let denial = allocation.denial;
        if judge(&denial, self.scheduler.another_resident(seq_id)) == Verdict::Fail {
            self.count_capacity_exhausted(denial.failure);
            return Admitted::Fail(Error::from_reason(capacity_exhausted(
                "request state",
                denial.failure,
                "",
            )));
        }
        defer_resource_retry(
            &mut turn.resource_wait,
            governor.now(),
            &denial,
            WaitReason::Memory,
            false,
            self.admissions,
            governor.epoch(model),
        );
        Admitted::Wait
    }

    /// A suspended request's claim, Start beside a resident lane.
    fn resume_claim(&self, turn: &mut Turn<B>) -> (ClaimRef<'static>, ClaimSpec) {
        let governor = self.memory_governor();
        let request_id = turn
            .payload
            .claim
            .as_ref()
            .and_then(|claim| governor.spec(claim.id()))
            .map_or_else(next_request_id, |spec| spec.request_id);
        let spec = self.admission_spec(turn.seq_id, request_id, turn.claim_rank());
        let claim = Self::request_claim(
            governor,
            self.inner.memory_model(),
            &mut turn.payload.claim,
            spec,
        );
        (claim, spec)
    }

    /// Splash `Engine::admit`: a lane that resumes takes the KV target it
    /// was suspended with at once, after the chain it restored.
    fn claim_resume_target(&mut self, turn: &mut Turn<B>, kept: &[u32]) -> Admitted {
        let target = turn.resume_target;
        if target == 0 {
            return Admitted::Granted(None);
        }
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        let seq_id = turn.seq_id;
        let (claim, spec) = self.resume_claim(turn);
        let hold_ended = turn.resource_wait.hold_ended;
        let mut units = SchedUnits {
            state: &mut *self,
            claimant: seq_id,
            kept,
        };
        let allocation = allocate(
            claim,
            spec,
            Refusal::Waits,
            hold_ended,
            &mut units,
            |units| ensure_tokens(units.state.inner.paged_adapter_mut(), seq_id, target, claim),
        );
        if allocation.admission.granted() {
            turn.resource_wait = ResourceWait::default();
            governor.ledger(|ledger| ledger.set_waiting(claim.id, false));
            return Admitted::Granted(None);
        }
        let denial = allocation.denial;
        if !allocation.admission.memory_denied() {
            return Admitted::Fail(
                allocation
                    .admission
                    .result
                    .err()
                    .unwrap_or_else(|| Error::from_reason("resume target refused")),
            );
        }
        if judge(&denial, self.scheduler.another_resident(seq_id)) == Verdict::Fail {
            self.count_capacity_exhausted(denial.failure);
            return Admitted::Fail(Error::from_reason(capacity_exhausted(
                "KV target",
                denial.failure,
                &page_shortfall(denial.blocks),
            )));
        }
        defer_resource_retry(
            &mut turn.resource_wait,
            governor.now(),
            &denial,
            WaitReason::Memory,
            false,
            self.admissions,
            governor.epoch(model),
        );
        Admitted::Wait
    }

    /// Compute per-row SSD KV target token lengths for `plan`:
    /// - `row_min_targets[i]`: `Some(target_tokens)` for row `i` if that row
    ///   will write to `SsdKvPool` (minimum 1 token for non-terminal decode,
    ///   full slice for prefill), or `None` if already denied, cancelled, or
    ///   ending before forward (EOS / max-length / repetition cutoff).
    /// - `full_growths`: `(seq_id, full_target)` pairs including speculative
    ///   draft allowance for proactive idle-owner reclamation.
    /// - `min_growths`: `(seq_id, min_target)` pairs for minimal forward
    ///   progress.
    #[allow(clippy::type_complexity)]
    fn planned_ssd_kv_growths(
        &mut self,
        plan: &StepPlan,
        claims: &StepClaims,
    ) -> (Vec<Option<usize>>, Vec<(SeqId, usize)>, Vec<(SeqId, usize)>) {
        let mut row_min_targets = vec![None; plan.rows.len()];
        let mut full_growths = Vec::with_capacity(plan.rows.len());
        let mut min_growths = Vec::with_capacity(plan.rows.len());
        for (idx, (row, grant)) in plan.rows.iter().zip(&claims.grants).enumerate() {
            if grant.is_some() || row.cancel_snapshot {
                continue;
            }
            match row.kind {
                StepKind::Prefill => {
                    let target = row.token_start.saturating_add(row.num_tokens) as usize;
                    row_min_targets[idx] = Some(target);
                    full_growths.push((row.seq_id, target));
                    min_growths.push((row.seq_id, target));
                }
                StepKind::Decode => {
                    let Some(turn) = self.scheduler.running_turn_mut(row.seq_id) else {
                        continue;
                    };
                    // Match `prepare_decode_rows` / `execute_speculative_rows`:
                    // a decode row whose un-emitted anchor triggers EOS,
                    // max-length, or repetition cutoff terminates before
                    // forwarding and allocates zero KV.
                    if Self::pending_ends_turn(turn) {
                        continue;
                    }
                    let min_target = row.token_start.saturating_add(1) as usize;
                    let full_target = row.token_start.saturating_add(row.num_tokens) as usize;
                    row_min_targets[idx] = Some(min_target);
                    full_growths.push((row.seq_id, full_target));
                    min_growths.push((row.seq_id, min_target));
                }
            }
        }
        (row_min_targets, full_growths, min_growths)
    }

    /// Rewind a live `Running` or `Waiting` turn whose backing KV/recurrent
    /// state was invalidated by a poisoned `SsdKvPool` teardown or failed
    /// post-drop SSD promotion, cleanly installing preemption replay so it
    /// re-prefills on the recovered `LayerKVPool` instead of hitting an empty
    /// block table.
    fn rewind_invalidated_turn(&mut self, mut turn: TurnState<ScheduledTurn<B::PrefixState>>) {
        let seq_id = turn.seq_id;
        let held_blocks = turn.block_materialized_blocks;
        self.inner.release_scheduled_recurrent_for(seq_id);
        self.inner.release_scheduled_speculation(seq_id);
        if !turn.preemptible {
            self.fail_preempted(
                turn,
                format!(
                    "{} live KV cache was invalidated during pool recovery for non-preemptible turn",
                    B::SCHEDULER_NAME
                ),
            );
            return;
        }
        let prompt_tokens = turn.payload.prompt_tokens.clone();
        let replay = match install_preemption_replay(
            &mut turn,
            &prompt_tokens,
            self.inner.scheduler_prefill_slice_tokens(),
        ) {
            Ok(replay) => {
                let plan =
                    plan_prefill_breaks(&self.inner, seq_id, 0, turn.prompt_tokens, Vec::new());
                turn.pinned_prefill_breaks = plan.breaks;
                turn.whole_prompt_prefill = plan.whole;
                turn.exact_prefill_breaks = plan.exact;
                replay
            }
            Err(error) => {
                self.fail_preempted(turn, error);
                return;
            }
        };
        if self.judge_policy() == JudgePolicy::Ledger {
            turn.payload.cell = None;
            turn.payload.draft_lane = None;
            turn.resume_target = 0;
        } else if self.inner.scheduler_books_on_demand() && !self.inner.reclaims_in_order() {
            self.book_resume(
                &mut turn,
                replay.tokens.len() as u32,
                false,
                held_blocks,
                !replay.suppress_sample,
            );
        }
        turn.payload.preemption_replay = Some(replay);
        self.scheduler
            .record_preemption_mode(PreemptionMode::Recompute);
        self.scheduler.prepend_preempted(turn);
    }

    /// Recover any poisoned `SsdKvPool` and reconcile every invalidated `SeqId`
    /// (rewinding live peers into preemption replay and dropping parked idle
    /// owners' live-table timestamps back to history-only). Returns the
    /// deduplicated list of invalidated sequence IDs.
    fn take_and_reconcile_ssd_kv_recovery(&mut self) -> Vec<SeqId> {
        self.inner.recover_poisoned_ssd_kv_if_needed();
        let invalidated = self.inner.take_invalidated_ssd_kv_seqs();
        self.reconcile_invalidated_ssd_kv_seqs(invalidated)
    }

    fn reconcile_invalidated_ssd_kv_seqs(&mut self, invalidated: Vec<SeqId>) -> Vec<SeqId> {
        if invalidated.is_empty() {
            return Vec::new();
        }
        let mut seen = HashSet::with_capacity(invalidated.len());
        let mut deduped = Vec::with_capacity(invalidated.len());
        for seq_id in invalidated {
            if !seen.insert(seq_id) {
                continue;
            }
            deduped.push(seq_id);
            self.owner_last_used.remove(&seq_id);
            if let Some(turn) = self.scheduler.preempt_running(seq_id) {
                self.rewind_invalidated_turn(turn);
                continue;
            }
            let is_waiting_non_preempted = self
                .scheduler
                .turns()
                .any(|turn| turn.seq_id == seq_id && turn.status != TurnStatus::Preempted);
            if is_waiting_non_preempted && let Some(turn) = self.scheduler.take_waiting(seq_id) {
                if self.pending_restores.remove(&seq_id).is_some() {
                    self.restore_landed();
                }
                self.rewind_invalidated_turn(turn);
            }
        }
        deduped
    }

    fn reconcile_ssd_kv_recovery(&mut self) {
        let _ = self.take_and_reconcile_ssd_kv_recovery();
    }

    /// One scheduler step: the plan, its rows' claims, then the granted
    /// rows run.
    fn step(&mut self) -> std::result::Result<Action<B>, SchedulerError<Error>> {
        let had_active_ssd_kv = self.inner.has_active_ssd_kv();
        let (plan, claims) = match self.plan_and_claim()? {
            Ok(planned) => planned,
            Err(action) => return Ok(action),
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(reason) = self.step_failure.take() {
            return Err(SchedulerError::Executor(Error::from_reason(reason)));
        }
        let policy = self.judge_policy();
        let mut invalidated_during_step_prep = self.inner.take_invalidated_ssd_kv_seqs();
        let mut ssd_slab_plan: Option<(Vec<Option<usize>>, Vec<(SeqId, usize)>)> = None;
        if self.inner.has_active_ssd_kv() {
            let (row_min_targets, full_growths, min_growths) =
                self.planned_ssd_kv_growths(&plan, &claims);
            while self.inner.ensure_scheduled_ssd_slab_room(&full_growths) > 0 {
                if !self.reclaim_idle_owners(SeqId::MAX) {
                    break;
                }
                invalidated_during_step_prep.extend(self.inner.take_invalidated_ssd_kv_seqs());
                if !self.inner.has_active_ssd_kv() {
                    break;
                }
            }
            invalidated_during_step_prep.extend(self.inner.take_invalidated_ssd_kv_seqs());
            ssd_slab_plan = Some((row_min_targets, min_growths));
        }
        let ssd_pool_lost = had_active_ssd_kv && !self.inner.has_active_ssd_kv();
        let affects_plan_or_pool = ssd_pool_lost
            || invalidated_during_step_prep.iter().any(|seq| {
                plan.rows.iter().any(|row| row.seq_id == *seq) || self.scheduler.contains_seq(*seq)
            });
        if affects_plan_or_pool {
            // Releasing an idle owner (during `claim_step_rows` or the SSD slab
            // reclaim loop) detected a poisoned `SsdKvPool` and tore it down to
            // an empty replacement `LayerKVPool`. Abort this stale claimed plan
            // WITHOUT executing any forward pass, drop its claims, rewind every
            // affected peer, and let the next tick plan fresh on the recovered
            // pool.
            drop(claims);
            if self.scratch {
                self.scratch_steps.pop();
            }
            self.pass_work = PassWork::default();
            self.worked_lanes.clear();
            if ssd_pool_lost {
                invalidated_during_step_prep.extend(plan.rows.iter().map(|row| row.seq_id));
            }
            self.reconcile_invalidated_ssd_kv_seqs(invalidated_during_step_prep);
            return Ok(SchedulerAction::Idle);
        }
        if !invalidated_during_step_prep.is_empty() {
            self.reconcile_invalidated_ssd_kv_seqs(invalidated_during_step_prep);
        }
        let effective_grants = if self.inner.has_active_ssd_kv()
            && let Some((row_min_targets, min_growths)) = ssd_slab_plan
            && self.inner.ensure_scheduled_ssd_slab_room(&min_growths) > 0
        {
            // Keep terminal, cancelled, and zero-slab-growth rows granted so
            // they settle cleanly (potentially freeing slabs!) while denying
            // only rows whose minimal growth exceeds available free slabs.
            let slab_denial = Denial {
                blocks: Some(BlockRefusal::default()),
                ..Denial::default()
            };
            let mut grants = claims.grants.clone();
            let mut accepted: Vec<(SeqId, usize)> = Vec::with_capacity(plan.rows.len());
            for (idx, (row, min_target)) in plan.rows.iter().zip(&row_min_targets).enumerate() {
                if grants[idx].is_some() {
                    continue;
                }
                let Some(target) = *min_target else {
                    continue;
                };
                accepted.push((row.seq_id, target));
                if self.inner.ensure_scheduled_ssd_slab_room(&accepted) > 0 {
                    accepted.pop();
                    grants[idx] = Some(slab_denial);
                }
            }
            Some(grants)
        } else {
            None
        };
        // The step's batched forward is the engine's own (Splash's engine
        // claim); each row's work is its request's (`HybridStepExecutor`).
        let model = self.inner.memory_model();
        let engine = (model != 0).then(|| {
            self.memory_governor()
                .open(crate::engine::governor::governor::whole_turn_spec(0), model)
        });
        let _engine_scope = engine.as_ref().map(|claim| Scope::enter(claim.claim()));
        let mut executor = self.inner.step_executor();
        let grants = effective_grants.as_deref().unwrap_or(&claims.grants);
        self.scheduler
            .finish_step(plan, grants, &mut executor, policy)
    }

    /// The step's plan without the rows whose wait has not reached its
    /// retry (Splash `Engine::prepare` plans no deferred lane), and their
    /// claims. The granted rows are the lanes this step works.
    #[allow(clippy::type_complexity)]
    fn plan_and_claim(
        &mut self,
    ) -> std::result::Result<
        std::result::Result<(StepPlan, StepClaims), Action<B>>,
        SchedulerError<Error>,
    > {
        let clock = (self.judge_policy() == JudgePolicy::Ledger).then(|| {
            let governor = self.memory_governor();
            RetryClock {
                now: governor.now(),
                epoch: governor.epoch(self.inner.memory_model()),
            }
        });
        let mut plan = match self
            .scheduler
            .prepare_step(clock)
            .map_err(SchedulerError::InvalidResult)?
        {
            Prepared::Action(action) => return Ok(Err(action)),
            Prepared::Plan(plan) => plan,
        };
        if let Some(RetryClock { now, epoch }) = clock {
            let scheduler = &mut self.scheduler;
            plan.rows.retain(|row| {
                row.cancel_snapshot
                    || scheduler
                        .running_turn_mut(row.seq_id)
                        .is_none_or(|turn| retry_ready(&turn.resource_wait, now, epoch))
            });
            if plan.rows.is_empty() {
                return Ok(Err(SchedulerAction::Idle));
            }
        }
        let claims = B::claim_step_rows(self, &plan);
        if self.scratch {
            let mut step = ScratchStep::default();
            for (row, _) in plan
                .rows
                .iter()
                .zip(&claims.grants)
                .filter(|(row, grant)| grant.is_none() && !row.cancel_snapshot)
            {
                match row.kind {
                    StepKind::Prefill => step.prefill.push((row.seq_id, row.num_tokens)),
                    StepKind::Decode => step.decode.push(row.seq_id),
                }
            }
            self.scratch_steps.push(step);
        }
        for (row, grant) in plan.rows.iter().zip(&claims.grants) {
            if grant.is_none() {
                match row.kind {
                    StepKind::Prefill => self.pass_work.prefill.push(row.seq_id),
                    StepKind::Decode => self.pass_work.decode = true,
                }
            }
        }
        self.worked_lanes = plan
            .rows
            .iter()
            .zip(&claims.grants)
            .filter(|(_, grant)| grant.is_none())
            .filter_map(|(row, _)| {
                self.scheduler
                    .running()
                    .iter()
                    .find(|turn| turn.seq_id == row.seq_id)
                    .map(|turn| LaneWork {
                        submitted: turn.arrival_order(),
                        admission: turn.admission,
                    })
            })
            .collect();
        Ok(Ok((plan, claims)))
    }

    /// Splash `Engine::collectLandings` → `Cache::setWantedChains`: the
    /// prompts of the requests without a lane, the one admission waits on
    /// and the suspended or queued turns' replays.
    fn refresh_wanted_chains(&mut self) {
        if self.judge_policy() != JudgePolicy::Ledger {
            return;
        }
        fn tokens<B: PagedBackend>(turn: &Turn<B>) -> &[u32] {
            turn.payload
                .preemption_replay
                .as_ref()
                .map_or(turn.payload.prompt_tokens.as_slice(), |replay| {
                    replay.tokens.as_slice()
                })
        }
        let unchanged = self
            .prepared_waiting
            .iter()
            .chain(&self.held)
            .map(|prepared| (prepared.seq_id, prepared.admitted.tokens.len()))
            .chain(
                self.scheduler
                    .turns()
                    .filter(|turn| turn.status != TurnStatus::Running)
                    .map(|turn| (turn.seq_id, tokens::<B>(turn).len())),
            )
            .eq(self.wanted_signature.iter().copied());
        if unchanged {
            return;
        }
        let signature: Vec<(SeqId, usize)> = self
            .prepared_waiting
            .iter()
            .chain(&self.held)
            .map(|prepared| (prepared.seq_id, prepared.admitted.tokens.len()))
            .chain(
                self.scheduler
                    .turns()
                    .filter(|turn| turn.status != TurnStatus::Running)
                    .map(|turn| (turn.seq_id, tokens::<B>(turn).len())),
            )
            .collect();
        let prompts = self
            .prepared_waiting
            .iter()
            .chain(&self.held)
            .map(|prepared| prepared.admitted.tokens.clone())
            .chain(
                self.scheduler
                    .turns()
                    .filter(|turn| turn.status != TurnStatus::Running)
                    .map(|turn| tokens::<B>(turn).to_vec()),
            )
            .collect();
        self.wanted_signature = signature;
        self.memory_governor()
            .set_wanted_chains(self.inner.memory_model(), WantedChains::new(prompts));
    }

    /// Synchronize per-lane streaming backpressure before planning the next
    /// step:
    /// - closed receivers flip the lane's cancel flag immediately,
    /// - backpressured lanes pause (`stream_paused = true`) so sibling lanes
    ///   keep decoding and prefilling at full speed,
    /// - lanes stalled beyond [`stream_stall_timeout`] are cancelled and their
    ///   KV/recurrent/governor resources are reclaimed without disturbing any
    ///   sibling lane.
    #[cfg(not(feature = "test-hooks"))]
    fn sync_stream_backpressure(&mut self) {
        self.sync_stream_backpressure_impl();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn sync_stream_backpressure(&mut self) {
        self.sync_stream_backpressure_impl();
    }

    fn sync_stream_backpressure_impl(&mut self) {
        let now = Instant::now();
        let timeout = stream_stall_timeout();
        let mut timed_out: Vec<SeqId> = Vec::new();

        for turn in self.scheduler.turns_mut() {
            let Some(tx) = turn.payload.response.stream_tx() else {
                turn.stream_paused = false;
                turn.payload.stream_stalled_since = None;
                continue;
            };
            if tx.is_closed() {
                if let Some(flag) = turn.cancelled.as_ref() {
                    flag.store(true, Ordering::Release);
                }
                turn.stream_paused = false;
                turn.payload.stream_stalled_since = None;
                continue;
            }
            if is_cancelled(turn) {
                // Honour hard cancel or graceful stop immediately so the turn
                // finalizes instead of lingering in paused state.
                turn.stream_paused = false;
                turn.payload.stream_stalled_since = None;
                continue;
            }
            if tx.is_backpressured() {
                turn.stream_paused = true;
                let started = *turn.payload.stream_stalled_since.get_or_insert(now);
                if now.saturating_duration_since(started) >= timeout {
                    timed_out.push(turn.seq_id);
                }
            } else {
                turn.stream_paused = false;
                turn.payload.stream_stalled_since = None;
            }
        }

        for seq_id in timed_out {
            let turn = match self.scheduler.take_running(seq_id) {
                Some(turn) => Some(turn),
                None => {
                    if self.pending_restores.remove(&seq_id).is_some() {
                        self.restore_landed();
                    }
                    self.scheduler.take_waiting(seq_id)
                }
            };
            if let Some(turn) = turn {
                let stalled_tx = turn.payload.response.stream_tx().cloned();
                tracing::warn!(
                    "{} cancelling stalled streaming lane seq_id={} after {}ms backpressure timeout",
                    B::SCHEDULER_NAME,
                    seq_id,
                    timeout.as_millis()
                );
                self.fail_preempted(
                    turn,
                    format!(
                        "stream_backpressure_timeout: consumer stalled for {}ms",
                        timeout.as_millis()
                    ),
                );
                if let Some(tx) = stalled_tx {
                    tx.abort_stalled();
                }
            }
        }
    }

    /// Splash `Engine::syncClaims` and `Engine::tick`'s waits, once per
    /// drive pass on the ledger: a claim holds what it waits for only while
    /// its request is retried; a wait ends `resource_timeout` at its
    /// deadline, which a lane submitted or admitted before it restarts
    /// while it works; nothing times out while the resident lanes drain.
    #[cfg(not(feature = "test-hooks"))]
    fn tick_waits(&mut self) {
        self.tick_waits_impl();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn tick_waits(&mut self) {
        self.tick_waits_impl();
    }

    fn tick_waits_impl(&mut self) {
        if self.judge_policy() != JudgePolicy::Ledger {
            return;
        }
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        let (now, epoch) = (governor.now(), governor.epoch(model));
        let draining = governor.draining_for_recovery(model, now, self.scheduler.has_resident());
        let worked = std::mem::take(&mut self.worked_lanes);
        let has_preempted = self.scheduler.has_preempted();
        let first_preempted = self.scheduler.first_preempted();
        let mut keys: Vec<Option<SeqId>> = Vec::new();
        let mut waiters: Vec<Waiter<'_>> = Vec::new();
        if let Some(prepared) = self.prepared_waiting.as_mut() {
            keys.push(None);
            waiters.push(Waiter {
                claim: prepared.claim.as_ref().map(ClaimHandle::id),
                wait: &mut prepared.resource_wait,
                // Every turn the scheduler holds was submitted before it.
                submitted: u64::MAX,
                finalized: false,
                retried: !has_preempted && !draining,
            });
        }
        for turn in self.scheduler.turns_mut() {
            let retried = match turn.status {
                TurnStatus::Preempted => !draining && first_preempted == Some(turn.seq_id),
                _ => true,
            };
            // A cancel or stop is the turn's end (Splash `Engine::deferEnd`
            // keeps the first): its wait no longer times out.
            let finalized = is_cancelled(turn);
            keys.push(Some(turn.seq_id));
            waiters.push(Waiter {
                claim: turn.payload.claim.as_ref().map(ClaimHandle::id),
                submitted: turn.arrival_order(),
                wait: &mut turn.resource_wait,
                finalized,
                retried,
            });
        }
        sync_claims(governor, &mut waiters, now, epoch);
        let timed_out: Vec<(Option<SeqId>, Option<Failure>)> =
            tick(&mut waiters, &worked, now, draining, epoch)
                .into_iter()
                .map(|at| (keys[at], waiters[at].wait.failure))
                .collect();
        drop(waiters);
        for (key, failure) in timed_out {
            let error = resource_timeout(failure);
            self.count_resource_timeout();
            match key {
                None => {
                    if let Some(mut prepared) = self.prepared_waiting.take() {
                        self.cleanup_rejected_prepared(&mut prepared);
                        prepared
                            .response
                            .send_error(Error::from_reason(error), prepared.cancelled.as_ref());
                    }
                }
                Some(seq_id) => {
                    let turn = match self.scheduler.take_running(seq_id) {
                        Some(turn) => Some(turn),
                        None => {
                            self.pending_restores.remove(&seq_id);
                            self.scheduler.take_waiting(seq_id)
                        }
                    };
                    if let Some(turn) = turn {
                        self.fail_preempted(turn, error);
                    }
                }
            }
        }
    }

    /// A command off the channel: the memory monitor's wake is taken here,
    /// before anything waits behind it.
    #[cfg(not(feature = "test-hooks"))]
    fn receive(&mut self, command: ModelCommand<B::FamilyCommand>) -> bool {
        self.receive_impl(command)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn receive(&mut self, command: ModelCommand<B::FamilyCommand>) -> bool {
        self.receive_impl(command)
    }

    fn receive_impl(&mut self, command: ModelCommand<B::FamilyCommand>) -> bool {
        match command {
            ModelCommand::MemoryControl => {
                crate::engine::governor::monitor::wake_taken(self.inner.memory_model());
                true
            }
            command => {
                if let Some(progress) = command_progress(&command) {
                    progress.picked_up();
                }
                self.pending.push_back(Queued::new(
                    command,
                    Arrival {
                        at: Instant::now(),
                        mark: self.timeline,
                    },
                    false,
                ));
                false
            }
        }
    }

    /// Splash `MemoryControl::run` on the model thread: the governor's
    /// control pass over the model's units and idle owners, once per
    /// monitor period, at once on the monitor's wake, and again while the
    /// pass waits for what lands. A scratch scheduler runs none: the pass
    /// writes process-wide books other models read.
    fn run_control_pass(&mut self, woke: bool) {
        if self.scratch || self.judge_policy() != JudgePolicy::Ledger {
            return;
        }
        let model = self.inner.memory_model();
        let governor = self.memory_governor();
        if model == 0 || !governor.control_due(model, woke) {
            return;
        }
        let mut units = SchedUnits {
            state: &mut *self,
            claimant: SeqId::MAX,
            kept: &[],
        };
        if governor.control_pass(model, &mut [&mut units]).again() {
            governor.control_again(model);
        }
    }

    /// Runs a command whole on the model thread: a barrier, or a turn the
    /// exclusive lane holds. `Some` ends the pass.
    fn run_command(
        &mut self,
        command: ModelCommand<B::FamilyCommand>,
        arrival: Option<Arrival>,
        wired: Option<&mut crate::stream::WiredUse>,
    ) -> Option<LoopControl> {
        let reset = command
            .as_chat()
            .is_some_and(|chat| matches!(chat, ChatCmd::ResetCaches { .. }));
        let command = match command.into_scheduler_stats() {
            Ok(reply) => {
                let _ = reply.send(Ok(self.scheduler.stats().to_js()));
                self.close_pass(&mut [], None);
                return Some(LoopControl::Continue);
            }
            Err(command) => command,
        };
        if let Some(wired) = wired {
            wired.mark();
        }
        let model = self.inner.memory_model();
        // A whole turn is its request's one claim, alone on the
        // model, and a wait for memory ends at its cancel.
        let cancel = command.as_chat().and_then(ChatCmd::cancel_flag);
        let exclusive_chat = cancel.is_some();
        let whole_turn = model != 0 && exclusive_chat;
        let turn = whole_turn.then(|| {
            let governor = crate::engine::governor::governor();
            governor.open(
                crate::engine::governor::governor::whole_turn_spec(
                    crate::engine::governor::governor::next_request_id(),
                ),
                model,
            )
        });
        let _turn_scope = turn
            .as_ref()
            .map(|claim| crate::engine::governor::governor::Scope::enter(claim.claim()));
        let _cancel_scope = cancel.map(crate::engine::governor::governor::CancelScope::enter);
        // An exclusive chat turn holds the model even on legacy backends
        // (`model == 0`) that have no governor claim, so queued perf-enabled
        // turns waiting behind it attribute that wait to `decode`. Governor
        // claims and `WholeTurnScope` still require a registered `model != 0`.
        self.pass_work.decode |= exclusive_chat;
        let timed = arrival.filter(|_| whole_turn).map(|arrival| {
            (
                self.timeline.since(&arrival.mark),
                Instant::now(),
                WholeTurnScope::enter(arrival.at),
            )
        });
        self.inner.execute_barrier(
            command,
            SchedulerOwnerContext {
                owner_sequences: &mut self.owner_sequences,
                owner_states: &mut self.owner_states,
                next_seq_id: &mut self.next_seq_id,
            },
        );
        if let Some((queued, started, scope)) = timed
            && let Some((first, claim_wait)) = scope.finish()
        {
            let mut clock = crate::engine::governor::metrics::whole_turn_ttft(
                queued,
                first.saturating_duration_since(started).as_secs_f64(),
                claim_wait,
            );
            if let Some(parts) = clock.first_tokens() {
                self.memory_governor().first_tokens(&parts);
            }
        }
        if reset {
            self.owner_sequences.clear();
            self.owner_states.clear();
            self.owner_last_used.clear();
            self.shared_coalesce_breaks.clear();
        } else {
            let live: HashSet<SeqId> = self.owner_sequences.values().copied().collect();
            self.owner_last_used
                .retain(|seq_id, _| live.contains(seq_id));
            if let Some(adapter) = self.inner.paged_adapter() {
                for &seq_id in &live {
                    if let Some(stamp) = adapter.turn_end_stamp(seq_id) {
                        self.owner_last_used.insert(seq_id, stamp);
                    } else if adapter.block_table_for(seq_id).is_none() {
                        self.owner_last_used.remove(&seq_id);
                    }
                }
            }
        }
        self.close_pass(&mut [], None);
        None
    }

    /// Whether this pass has a turn requesting performance telemetry
    /// (`report_performance || perf_metrics`): one queued, waiting, held,
    /// running, preempted or just finished. Legacy turns only pay for
    /// `close_pass`'s TurnClock accounting while one does; ledger turns always
    /// account for the governor's counters.
    fn has_perf_capture(&self, finished: &[Turn<B>], preempted: Option<&Turn<B>>) -> bool {
        self.pending.iter().any(|queued| {
            queued
                .as_chat()
                .is_some_and(ChatCmd::requests_perf_reporting)
        }) || self.prepared_waiting.as_ref().is_some_and(|prepared| {
            prepared.admitted.params.report_performance || prepared.admitted.params.perf_metrics
        }) || self.held.iter().any(|prepared| {
            prepared.admitted.params.report_performance || prepared.admitted.params.perf_metrics
        }) || self
            .scheduler
            .turns()
            .any(|turn| turn.payload.clock.is_perf_enabled())
            || finished
                .iter()
                .any(|turn| turn.payload.clock.is_perf_enabled())
            || preempted.is_some_and(|turn| turn.payload.clock.is_perf_enabled())
    }

    /// Splash `Engine::holds` at the end of a drive pass: the pass's time
    /// goes to what held each request without its first tokens (`holderOf`
    /// over the pass's work); a lane's token events are timed for decode
    /// gaps (`decodeGap`). The TurnClock accounting runs for ledger and
    /// legacy turns; ledger turns also publish the governor's process-wide
    /// counters and the model's waits, replans and accounts for its status.
    fn close_pass(&mut self, finished: &mut [Turn<B>], preempted: Option<&mut Turn<B>>) {
        let ledger = self.judge_policy() == JudgePolicy::Ledger;
        if !ledger && !self.has_perf_capture(finished, preempted.as_deref()) {
            return;
        }
        let governor = self.memory_governor();
        let model = self.inner.memory_model();
        let now = governor.now();
        let seconds = (now - self.pass_start).max(0.0);
        let work = std::mem::take(&mut self.pass_work);
        let replans = self.scheduler.stats().replans;
        let scratch = self.scratch;
        // Ledger-only inputs: a legacy turn has no claim, and the ledger's
        // pool and replan books move only for ledger turns. Leave them
        // unavailable so a legacy gap falls to `Other` instead of reading
        // another model's ledger.
        let releases = if ledger { governor.pool_releases() } else { 0 };
        let waits = |claim: Option<&ClaimHandle<'static>>| {
            ledger
                && claim.is_some_and(|claim| {
                    governor.ledger(|books| {
                        books
                            .claim(claim.id())
                            .is_some_and(|state| state.waiting || state.host_refused_waiting)
                    })
                })
        };
        for (hold_seconds, part) in work.split_holds(seconds, None, false) {
            self.timeline.hold(hold_seconds, part);
        }
        for prepared in self.prepared_waiting.iter_mut().chain(&mut self.held) {
            let claim_waits = waits(prepared.claim.as_ref());
            for (hold_seconds, part) in
                work.split_holds(seconds, Some(prepared.seq_id), claim_waits)
            {
                prepared.ttft.hold(hold_seconds, part);
            }
        }
        for turn in self
            .scheduler
            .turns_mut()
            .chain(finished.iter_mut())
            .chain(preempted)
        {
            let claim_waits = waits(turn.payload.claim.as_ref());
            let holds = work.split_holds(seconds, Some(turn.seq_id), claim_waits);
            let emitted_before_prefill =
                work.decode && !work.prefill.is_empty() && !work.prefill.contains(&turn.seq_id);
            let (parts, gap) = turn.payload.clock.account_pass_holds(
                now,
                holds,
                work.prefill_beside(turn.seq_id),
                claim_waits,
                emitted_before_prefill,
                releases,
                replans,
            );
            if ledger && !scratch {
                if let Some(parts) = parts {
                    governor.first_tokens(&parts);
                }
                if let Some(gap) = gap {
                    governor.decode_gap(&gap);
                }
            }
        }
        if !ledger || model == 0 {
            return;
        }
        let draining = governor.draining_for_recovery(model, now, self.scheduler.has_resident());
        let mut status = ResourceWaitStatus {
            draining,
            ..ResourceWaitStatus::default()
        };
        let mut count = |wait: &ResourceWait, suspended: bool| {
            let Some(started) = wait.started else {
                return false;
            };
            match wait.reason {
                WaitReason::Memory => status.memory += 1,
                WaitReason::Concurrency => status.concurrency += 1,
                WaitReason::None => return false,
            }
            status.suspended += u32::from(suspended);
            status.oldest_ms = status.oldest_ms.max((now - started).max(0.0) * 1000.0);
            wait.reason == WaitReason::Memory
        };
        let refused = self
            .prepared_waiting
            .as_ref()
            .is_some_and(|prepared| count(&prepared.resource_wait, false));
        for turn in self.scheduler.turns() {
            if turn.status == TurnStatus::Preempted {
                count(&turn.resource_wait, true);
            }
        }
        // The chats behind a start refused memory wait without being tried
        // (Splash `heldBehindRefusal`).
        if refused {
            status.held_behind_refusal = self
                .pending
                .iter()
                .filter(|queued| {
                    queued
                        .as_chat()
                        .is_some_and(|chat| !matches!(chat, ChatCmd::ReleaseCacheOwner { .. }))
                })
                .count() as u32;
        }
        governor.publish_waits(model, status, replans);
        if now >= self.accounts_due
            && let Some(accounts) = self.inner.memory_accounts()
        {
            governor.publish_accounts(model, accounts);
            if let Some(states) = self.inner.dflash2_state_status() {
                governor.publish_dflash2_states(model, states);
            }
            self.accounts_due = now + crate::engine::governor::monitor::MONITOR_PERIOD_SECONDS;
        }
    }

    /// A finished row's failure that a GPU command exhausting Metal memory
    /// caused becomes `metal_out_of_memory:`, and the model's caches reset
    /// after the step.
    fn note_gpu_oom(&mut self, failure: &mut Option<Error>) {
        let Some(error) = failure.as_mut() else {
            return;
        };
        if error.reason.starts_with("metal_out_of_memory:") {
            self.gpu_oom.get_or_insert_with(|| error.reason.clone());
        } else if crate::engine::governor::is_gpu_out_of_memory(&error.reason) {
            self.gpu_oom = Some(error.reason.clone());
            *error =
                Error::from_reason(crate::engine::governor::metal_out_of_memory(&error.reason));
        }
    }

    /// Splash `NativeRuntime::executionFailed` around `Engine::tick`'s
    /// admission: a lane's prefix preparation that a GPU command exhausting
    /// Metal memory failed restarts the model like a failed step. The
    /// request's error, or `None` for any other failure.
    fn prefix_gpu_oom(&mut self, error: &Error) -> Option<String> {
        if self.judge_policy() != JudgePolicy::Ledger
            || !crate::engine::governor::is_gpu_out_of_memory(&error.reason)
        {
            return None;
        }
        let _ = crate::engine::governor::governor::take_lane_denial();
        self.gpu_oom = Some(error.reason.clone());
        Some(if error.reason.starts_with("metal_out_of_memory:") {
            error.reason.clone()
        } else {
            crate::engine::governor::metal_out_of_memory(&error.reason)
        })
    }

    /// The step failed as a whole. On the ledger a GPU command that
    /// exhausted Metal memory fails the model's requests and resets its
    /// caches, and the thread lives; any other failure ends the thread.
    #[cfg(not(feature = "test-hooks"))]
    fn executor_failed(&mut self, error: Error) -> LoopControl {
        self.executor_failed_impl(error)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn executor_failed(&mut self, error: Error) -> LoopControl {
        self.executor_failed_impl(error)
    }

    fn executor_failed_impl(&mut self, error: Error) -> LoopControl {
        if self.judge_policy() == JudgePolicy::Ledger
            && crate::engine::governor::is_gpu_out_of_memory(&error.reason)
        {
            self.gpu_oom = Some(error.reason);
            self.recover_if_gpu_oom();
            return LoopControl::Continue;
        }
        tracing::error!(
            "{} scheduler execution failed: {error:?}",
            B::SCHEDULER_NAME
        );
        self.fail_all_turns(&error.reason);
        self.stopped = Some(error);
        LoopControl::Break
    }

    /// Fail every active, waiting, preempted, SSD-restoring, prepared, held,
    /// pending, and control-queued turn/command before a fatal scheduler stop
    /// so no in-flight sync or streaming caller hangs waiting for a terminal
    /// reply.
    fn fail_all_turns(&mut self, reason: &str) {
        let seq_ids: Vec<SeqId> = self.scheduler.turns().map(|turn| turn.seq_id).collect();
        for seq_id in seq_ids {
            let turn = match self.scheduler.take_running(seq_id) {
                Some(turn) => Some(turn),
                None => self.scheduler.take_waiting(seq_id),
            };
            if self.pending_restores.remove(&seq_id).is_some() {
                self.restore_landed();
            }
            if let Some(turn) = turn {
                self.fail_preempted(turn, reason.to_string());
            }
        }
        for (seq_id, _) in std::mem::take(&mut self.pending_restores) {
            self.restore_landed();
            let _ = self.inner.release_scheduled_cache(seq_id);
        }
        let held = std::mem::take(&mut self.held);
        for mut prepared in self.prepared_waiting.take().into_iter().chain(held) {
            self.cleanup_rejected_prepared(&mut prepared);
            prepared.response.send_error(
                Error::from_reason(reason.to_string()),
                prepared.cancelled.as_ref(),
            );
        }
        for queued in std::mem::take(&mut self.pending) {
            fail_model_command(queued.command, reason);
        }
        let (exclusives, barriers) = self.scheduler.drain_controls();
        for queued in exclusives {
            fail_model_command(queued.command, reason);
        }
        for command in barriers {
            fail_model_command(command, reason);
        }
    }

    /// Splash's engine restart after `metal_out_of_memory`, the thread
    /// kept: MLX reports a command's failure at a later command, so what
    /// any running command wrote may be garbage. Every request with a lane
    /// or a prepared admission fails, the idle owners and every cache of
    /// the model go, and the MLX free pool is returned. Commands not yet
    /// started stay queued.
    #[cfg(not(feature = "test-hooks"))]
    fn recover_if_gpu_oom(&mut self) {
        self.recover_if_gpu_oom_impl();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn recover_if_gpu_oom(&mut self) {
        self.recover_if_gpu_oom_impl();
    }

    fn recover_if_gpu_oom_impl(&mut self) {
        let model = self.inner.memory_model();
        if model == 0 && self.gpu_oom.is_none() {
            return;
        }
        let governor = self.memory_governor();
        if self.gpu_oom.is_some() {
            governor.note_gpu_oom(model);
        }
        let noted = governor.take_gpu_oom(model);
        let detail = self.gpu_oom.take();
        if !noted && detail.is_none() {
            return;
        }
        let detail = detail.unwrap_or_else(|| "a whole turn's command".to_string());
        let error = if detail.starts_with("metal_out_of_memory:") {
            detail.clone()
        } else {
            crate::engine::governor::metal_out_of_memory(&detail)
        };
        tracing::error!(
            target: "mlx_core::memory",
            "{} reset after a GPU command exhausted Metal memory: {detail}",
            B::SCHEDULER_NAME
        );
        let seq_ids: Vec<SeqId> = self.scheduler.turns().map(|turn| turn.seq_id).collect();
        for seq_id in seq_ids {
            let turn = match self.scheduler.take_running(seq_id) {
                Some(turn) => Some(turn),
                None => self.scheduler.take_waiting(seq_id),
            };
            if self.pending_restores.remove(&seq_id).is_some() {
                self.restore_landed();
            }
            if let Some(turn) = turn {
                self.fail_preempted(turn, error.clone());
            }
        }
        let held = std::mem::take(&mut self.held);
        for mut prepared in self.prepared_waiting.take().into_iter().chain(held) {
            self.cleanup_rejected_prepared(&mut prepared);
            prepared.response.send_error(
                Error::from_reason(error.clone()),
                prepared.cancelled.as_ref(),
            );
        }
        for seq_id in self.idle_owners(SeqId::MAX) {
            self.release_owner(seq_id);
        }
        self.owner_sequences.clear();
        self.owner_states.clear();
        self.owner_last_used.clear();
        self.shared_coalesce_breaks.clear();
        if let Err(reset) = self.inner.reset_after_gpu_oom() {
            tracing::warn!(
                target: "mlx_core::memory",
                "{} cache reset after a GPU memory failure: {reset}",
                B::SCHEDULER_NAME
            );
        }
        crate::array::memory::clear_cache();
    }

    /// [`Self::step`] with a test executor.
    #[cfg(all(test, not(feature = "test-hooks")))]
    #[allow(dead_code)]
    fn step_with<E>(
        &mut self,
        executor: &mut E,
    ) -> std::result::Result<Action<B>, SchedulerError<Error>>
    where
        E: StepExecutor<ScheduledTurn<B::PrefixState>, Error = Error>,
    {
        self.step_with_impl(executor)
    }

    /// [`Self::step`] with a test executor.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn step_with<E>(
        &mut self,
        executor: &mut E,
    ) -> std::result::Result<Action<B>, SchedulerError<Error>>
    where
        E: StepExecutor<ScheduledTurn<B::PrefixState>, Error = Error>,
    {
        self.step_with_impl(executor)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn step_with_impl<E>(
        &mut self,
        executor: &mut E,
    ) -> std::result::Result<Action<B>, SchedulerError<Error>>
    where
        E: StepExecutor<ScheduledTurn<B::PrefixState>, Error = Error>,
    {
        let (plan, claims) = match self.plan_and_claim()? {
            Ok(planned) => planned,
            Err(action) => return Ok(action),
        };
        let policy = self.judge_policy();
        self.scheduler
            .finish_step(plan, &claims.grants, executor, policy)
    }

    /// The step's only running turn blocked. A family that books on demand
    /// first releases idle owners; with none left the turn cannot fit even
    /// alone, so it fails with `capacity_exhausted` and is released once,
    /// never preempted: a replay would block at the same step (Splash
    /// `Engine::judge` fails a lone lane). Other families book the whole
    /// turn and keep the preempt-and-resume path.
    fn handle_blocked_alone(&mut self, seq_id: SeqId) {
        if !self.scheduler.running().iter().any(|t| t.seq_id == seq_id) {
            return;
        }
        if !self.inner.scheduler_books_on_demand() {
            if self.inner.seq_preemptible(seq_id) {
                if let Some(turn) = self.scheduler.preempt_running(seq_id) {
                    self.handle_preempted(PreemptedTurn {
                        turn,
                        blocked: true,
                    });
                }
                return;
            }
            if self.reclaim_idle_owners(seq_id) {
                self.reconcile_ssd_kv_recovery();
                return;
            }
            self.reconcile_ssd_kv_recovery();
            if !self.scheduler.running().iter().any(|t| t.seq_id == seq_id) {
                return;
            }
            let error = self.capacity_exhausted(seq_id);
            if let Some(turn) = self.scheduler.take_running(seq_id) {
                self.fail_preempted(turn, error.reason.clone());
            }
            return;
        }
        let reclaimed = self.reclaim_idle_owners(seq_id);
        self.reconcile_ssd_kv_recovery();
        if reclaimed || !self.scheduler.running().iter().any(|t| t.seq_id == seq_id) {
            return;
        }
        if self.inner.supports_scheduled_ssd_kv()
            && !self.inner.has_active_ssd_kv()
            && !self.scheduler.has_non_preemptible_live_turn()
        {
            let promo = self
                .inner
                .prepare_scheduled_ssd_kv_for_turn(seq_id, 0, None, true);
            self.reconcile_ssd_kv_recovery();
            if matches!(promo, Ok(ScheduledSsdKvPromotion::Active)) {
                return;
            }
            if let Err(error) = promo {
                if let Some(turn) = self
                    .scheduler
                    .take_running(seq_id)
                    .or_else(|| self.scheduler.take_waiting(seq_id))
                {
                    self.fail_preempted(turn, error.reason);
                }
                return;
            }
        }
        let error = self.capacity_exhausted(seq_id);
        if let Some(turn) = self
            .scheduler
            .take_running(seq_id)
            .or_else(|| self.scheduler.take_waiting(seq_id))
        {
            self.fail_preempted(turn, error.reason.clone());
        }
    }

    fn capacity_exhausted(&self, seq_id: SeqId) -> Error {
        let held = self.inner.scheduler_materialized_blocks(seq_id);
        let pool = match self.inner.scheduler_cache_snapshot() {
            Ok(Some(snapshot)) => format!(
                "it holds {held} paged blocks; the pool has {} of at most {} blocks, {} free",
                snapshot.blocks.total_blocks,
                snapshot.max_total_blocks,
                u64::from(snapshot.blocks.free_blocks)
                    + u64::from(snapshot.blocks.reclaimable_blocks)
            ),
            _ => format!("it holds {held} paged blocks"),
        };
        Error::from_reason(format!(
            "capacity_exhausted: could not allocate KV or draft state for this turn's next step \
             ({pool}); the request does not fit in the memory the page pool may use, even alone \
             after every idle cache owner was released"
        ))
    }

    #[cfg(not(feature = "test-hooks"))]
    fn idle_reclaim_made_progress(&self, seq_id: SeqId, victim: SeqId) -> bool {
        self.idle_memory_victim(seq_id) != Some(victim)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn idle_reclaim_made_progress(&self, seq_id: SeqId, victim: SeqId) -> bool {
        self.idle_memory_victim(seq_id) != Some(victim)
    }

    #[cfg(all(test, not(feature = "test-hooks")))]
    #[allow(dead_code)]
    fn try_reserve_reclaiming_idle(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
    ) -> Result<MemoryReserveOutcome> {
        self.try_reserve_reclaiming_idle_impl(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_reserve_reclaiming_idle(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
    ) -> Result<MemoryReserveOutcome> {
        self.try_reserve_reclaiming_idle_impl(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
        )
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn try_reserve_reclaiming_idle_impl(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
    ) -> Result<MemoryReserveOutcome> {
        self.try_reserve_reclaiming_idle_with(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            B::release_scheduled_cache,
        )
    }

    /// Admission-path variant of [`Self::try_reserve_reclaiming_idle`] that
    /// counts `seq_id`'s own stale non-continue block table during read-only
    /// planning (never releasing it until the replacement's commit point), and
    /// tracks `stored_credit` so blocks moved into `reclaimable_blocks` by a
    /// reclaim or projection are never double-counted.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_reserve_reclaiming_idle_for_admission(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        can_release_own_stale: bool,
        stored_credit: u32,
        prefix_probe: Option<PrefixCreditProbe<'_>>,
        cached_media_check: Option<CachedMediaReadyCheck<'_>>,
    ) -> Result<AdmissionReservePlan> {
        self.try_reserve_reclaiming_idle_for_admission_impl(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            can_release_own_stale,
            stored_credit,
            prefix_probe,
            cached_media_check,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_reserve_reclaiming_idle_for_admission_impl(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        can_release_own_stale: bool,
        stored_credit: u32,
        prefix_probe: Option<PrefixCreditProbe<'_>>,
        cached_media_check: Option<CachedMediaReadyCheck<'_>>,
        progress: Option<&Arc<TurnProgress>>,
    ) -> Result<AdmissionReservePlan> {
        let may_wait = self.scheduler.has_live_turns();
        self.try_reserve_with_policy_core(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            may_wait,
            can_release_own_stale,
            stored_credit,
            prefix_probe,
            cached_media_check,
            progress,
            B::release_scheduled_cache,
        )
    }

    fn scheduled_state_exceeded(&self, candidate_bytes: u64) -> Error {
        let capacity = self
            .inner
            .scheduled_state_capacity()
            .unwrap_or(ScheduledStateCapacity { budget: 0, held: 0 });
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        Error::from_reason(format!(
            "{} working memory: this turn needs {:.0} MiB of recurrent and draft state beside \
             {:.0} MiB already held, but only {:.0} MiB remain after the page pool and the \
             prefill window; release idle cache owners or retry without enableMtp",
            B::SCHEDULER_NAME,
            mib(candidate_bytes),
            mib(capacity.held),
            mib(capacity.budget)
        ))
    }

    /// Draft state live speculative turns hold past the charge they were
    /// admitted with. An on-demand turn is charged its booked rows' draft
    /// state, and its draft K/V grows with every decoded row outside the
    /// pool, so what it holds now (and the next step's draft rows) is
    /// charged as it grows.
    #[cfg(not(feature = "test-hooks"))]
    fn grown_draft_state_bytes(&self) -> u64 {
        self.grown_draft_state_bytes_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn grown_draft_state_bytes(&self) -> u64 {
        self.grown_draft_state_bytes_impl()
    }

    fn grown_draft_state_bytes_impl(&self) -> u64 {
        self.scheduler.running().iter().fold(0u64, |sum, turn| {
            sum.saturating_add(uncharged_draft_state_bytes(
                &self.inner,
                turn,
                turn.num_tokens.saturating_add(turn.decode_draft_allowance),
            ))
        })
    }

    fn snapshot_memory_telemetry(
        snapshot: &SchedulerCacheSnapshot,
    ) -> engine::scheduler::MemoryTelemetry {
        engine::scheduler::MemoryTelemetry {
            capacity_bytes: u64::from(snapshot.blocks.total_blocks)
                .saturating_mul(snapshot.bytes_per_block),
            free_bytes: u64::from(snapshot.blocks.free_blocks)
                .saturating_mul(snapshot.bytes_per_block),
            reclaimable_bytes: u64::from(snapshot.blocks.reclaimable_blocks)
                .saturating_mul(snapshot.bytes_per_block),
        }
    }

    /// Unified-memory admission decision against one cache snapshot (pure probe;
    /// does not mutate scheduler telemetry or deferral counters).
    fn reserve_memory_decision(
        &self,
        snapshot: &SchedulerCacheSnapshot,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
    ) -> engine::scheduler::MemoryAdmission {
        let candidate_state_bytes =
            candidate_state_bytes.saturating_add(self.grown_draft_state_bytes());
        self.scheduler.check_reserve_memory(
            Self::snapshot_memory_telemetry(snapshot),
            reservation_blocks,
            snapshot.bytes_per_block,
            self.inner.scheduled_recurrent_bytes(),
            candidate_state_bytes,
            scheduler_watermark_fraction(),
        )
    }

    fn record_reserve_telemetry(
        &mut self,
        snapshot: &SchedulerCacheSnapshot,
        decision: engine::scheduler::MemoryAdmission,
    ) {
        self.scheduler.record_memory_telemetry(
            Self::snapshot_memory_telemetry(snapshot),
            snapshot.bytes_per_block,
            decision,
        );
    }

    /// Record telemetry against the real unprojected `snapshot`, recomputing
    /// the admission decision without `own_transfer` when a stale-release
    /// projection added transfer blocks that will not be released.
    fn record_actual_reserve_telemetry(
        &mut self,
        snapshot: &SchedulerCacheSnapshot,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        projected_decision: engine::scheduler::MemoryAdmission,
        has_projection_transfer: bool,
    ) {
        let decision = if has_projection_transfer {
            self.reserve_memory_decision(snapshot, reservation_blocks, candidate_state_bytes)
        } else {
            projected_decision
        };
        self.record_reserve_telemetry(snapshot, decision);
    }

    #[cfg(all(test, not(feature = "test-hooks")))]
    #[allow(dead_code)]
    fn try_reserve_reclaiming_idle_with<F>(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        release_cache: F,
    ) -> Result<MemoryReserveOutcome>
    where
        F: FnMut(&mut B, SeqId) -> Result<()>,
    {
        self.try_reserve_reclaiming_idle_with_impl(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            release_cache,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_reserve_reclaiming_idle_with<F>(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        release_cache: F,
    ) -> Result<MemoryReserveOutcome>
    where
        F: FnMut(&mut B, SeqId) -> Result<()>,
    {
        self.try_reserve_reclaiming_idle_with_impl(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            release_cache,
        )
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn try_reserve_reclaiming_idle_with_impl<F>(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        release_cache: F,
    ) -> Result<MemoryReserveOutcome>
    where
        F: FnMut(&mut B, SeqId) -> Result<()>,
    {
        let may_wait = self.scheduler.has_live_turns();
        self.try_reserve_with_policy(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            may_wait,
            release_cache,
        )
    }

    /// `may_wait`: other turns can still free memory, so a reservation that
    /// does not fit defers instead of rejecting.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    fn try_reserve_with_policy<F>(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        may_wait: bool,
        release_cache: F,
    ) -> Result<MemoryReserveOutcome>
    where
        F: FnMut(&mut B, SeqId) -> Result<()>,
    {
        self.try_reserve_with_policy_impl(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            may_wait,
            release_cache,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_reserve_with_policy<F>(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        may_wait: bool,
        release_cache: F,
    ) -> Result<MemoryReserveOutcome>
    where
        F: FnMut(&mut B, SeqId) -> Result<()>,
    {
        self.try_reserve_with_policy_impl(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            may_wait,
            release_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_reserve_with_policy_impl<F>(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        may_wait: bool,
        release_cache: F,
    ) -> Result<MemoryReserveOutcome>
    where
        F: FnMut(&mut B, SeqId) -> Result<()>,
    {
        self.try_reserve_with_policy_core(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            may_wait,
            false,
            0,
            None,
            None,
            None,
            release_cache,
        )
        .map(|plan| plan.outcome)
    }

    /// Read-only projection of `(snapshot, reservation_blocks)` as if every
    /// table in `seqs` were released together, without mutating the adapter.
    ///
    /// Returns `(projected_snapshot, projected_reservation_blocks, transfer, net_gain)`.
    /// Blocks that releasing `seqs` would move to `reclaimable_blocks` are
    /// reconciled against `stored_credit` via `transfer` so hot shared
    /// prefix blocks are never double-counted.
    fn project_seqs_release(
        &self,
        seqs: &[SeqId],
        snapshot: SchedulerCacheSnapshot,
        reservation_blocks: u32,
        stored_credit: u32,
    ) -> (SchedulerCacheSnapshot, u32, u32, u32) {
        let Some(adapter) = self.inner.paged_adapter() else {
            return (snapshot, reservation_blocks, 0, 0);
        };
        let (newly_free, newly_cache_only) = adapter.releasable_block_counts_of(seqs);
        if newly_free == 0 && newly_cache_only == 0 {
            return (snapshot, reservation_blocks, 0, 0);
        }
        let headroom = snapshot.blocks.total_blocks.saturating_sub(
            snapshot
                .blocks
                .free_blocks
                .saturating_add(snapshot.blocks.reclaimable_blocks),
        );
        let eff_free = newly_free.min(headroom);
        let eff_cache_only = newly_cache_only.min(headroom.saturating_sub(eff_free));
        let transfer = eff_cache_only.min(stored_credit);
        let net_gain = eff_free
            .saturating_add(eff_cache_only)
            .saturating_sub(transfer);
        if net_gain == 0 {
            return (snapshot, reservation_blocks, 0, 0);
        }
        let mut projected = snapshot;
        projected.blocks.free_blocks = projected.blocks.free_blocks.saturating_add(eff_free);
        projected.blocks.reclaimable_blocks = projected
            .blocks
            .reclaimable_blocks
            .saturating_add(eff_cache_only);
        let projected_reservation_blocks = reservation_blocks.saturating_add(transfer);
        (projected, projected_reservation_blocks, transfer, net_gain)
    }

    /// Read-only projection of `(snapshot, reservation_blocks)` as if
    /// `seq_id`'s own idle non-continue KV table were released on commit,
    /// without mutating the adapter.
    ///
    /// Returns `(effective_snapshot, effective_reservation_blocks, used_own_stale, own_transfer)`.
    /// Blocks that releasing `seq_id` would move to `reclaimable_blocks` are
    /// reconciled against `stored_credit` via `own_transfer` so hot shared
    /// prefix blocks are never double-counted.
    fn project_own_stale_release(
        &self,
        seq_id: SeqId,
        snapshot: SchedulerCacheSnapshot,
        reservation_blocks: u32,
        stored_credit: u32,
        candidate_state_bytes: u64,
        can_release_own_stale: bool,
    ) -> (SchedulerCacheSnapshot, u32, bool, u32) {
        if !can_release_own_stale
            || self.scheduler.contains_seq(seq_id)
            || exceeds_max_pool_ceiling(
                &snapshot,
                reservation_blocks.saturating_add(stored_credit),
                candidate_state_bytes,
            )
        {
            return (snapshot, reservation_blocks, false, 0);
        }
        let (effective_snapshot, effective_reservation_blocks, own_transfer, net_gain) =
            self.project_seqs_release(&[seq_id], snapshot, reservation_blocks, stored_credit);
        if net_gain == 0 {
            return (snapshot, reservation_blocks, false, 0);
        }
        (
            effective_snapshot,
            effective_reservation_blocks,
            true,
            own_transfer,
        )
    }

    /// Whether an admitted `decision` evaluated against a projected own-stale
    /// snapshot would also fit against the real unprojected `snapshot`.
    fn fits_without_own_stale(
        snapshot: &SchedulerCacheSnapshot,
        decision: &engine::scheduler::MemoryAdmission,
        own_transfer: u32,
    ) -> bool {
        let raw_available = u64::from(snapshot.blocks.free_blocks)
            .saturating_add(u64::from(snapshot.blocks.reclaimable_blocks))
            .saturating_mul(snapshot.bytes_per_block);
        let raw_reserved_block_bytes = decision
            .reserved_block_bytes
            .saturating_sub(u64::from(own_transfer).saturating_mul(snapshot.bytes_per_block));
        raw_reserved_block_bytes
            .saturating_add(decision.reserved_state_bytes)
            .saturating_add(decision.watermark_bytes)
            <= raw_available
    }

    /// Reconcile `reservation_blocks` and `stored_credit` after an in-loop
    /// reclaim (state eviction or idle-owner release) may have moved prefix
    /// blocks into `reclaimable_blocks` or evicted a matched RAM recurrent
    /// prefix cell while another active turn still pins its KV pages.
    fn reconcile_stored_credit_after_reclaim(
        &self,
        reservation_blocks: &mut u32,
        stored_credit: &mut u32,
        snapshot: &mut SchedulerCacheSnapshot,
        updated: Option<SchedulerCacheSnapshot>,
        prefix_probe: Option<PrefixCreditProbe<'_>>,
    ) {
        if let Some(updated) = updated {
            let delta = updated
                .blocks
                .reclaimable_blocks
                .saturating_sub(snapshot.blocks.reclaimable_blocks);
            let transfer = delta.min(*stored_credit);
            *reservation_blocks = reservation_blocks.saturating_add(transfer);
            *stored_credit -= transfer;
            *snapshot = updated;
        }
        if *stored_credit > 0
            && let Some(probe) = prefix_probe
        {
            let fresh_tokens =
                self.inner
                    .scheduled_prefix_probe_for(probe.seq_id, probe.tokens, probe.cache_salt);
            let block_size = self.admission_block_size();
            let fresh_stored_blocks =
                (fresh_tokens / block_size).saturating_sub(snapshot.blocks.reclaimable_blocks);
            let fresh_credit = fresh_stored_blocks
                .saturating_sub(probe.keep_live)
                .min(*stored_credit);
            let lost = stored_credit.saturating_sub(fresh_credit);
            *reservation_blocks = reservation_blocks.saturating_add(lost);
            *stored_credit = fresh_credit;
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn try_reserve_with_policy_inner<F>(
        &mut self,
        seq_id: SeqId,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        snapshot: SchedulerCacheSnapshot,
        may_wait: bool,
        can_release_own_stale: bool,
        stored_credit: u32,
        prefix_probe: Option<PrefixCreditProbe<'_>>,
        cached_media_check: Option<CachedMediaReadyCheck<'_>>,
        release_cache: F,
    ) -> Result<AdmissionReservePlan>
    where
        F: FnMut(&mut B, SeqId) -> Result<()>,
    {
        self.try_reserve_with_policy_core(
            seq_id,
            reservation_blocks,
            candidate_state_bytes,
            state_candidate_bytes,
            snapshot,
            may_wait,
            can_release_own_stale,
            stored_credit,
            prefix_probe,
            cached_media_check,
            None,
            release_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_reserve_with_policy_core<F>(
        &mut self,
        seq_id: SeqId,
        mut reservation_blocks: u32,
        candidate_state_bytes: u64,
        state_candidate_bytes: u64,
        mut snapshot: SchedulerCacheSnapshot,
        may_wait: bool,
        can_release_own_stale: bool,
        mut stored_credit: u32,
        prefix_probe: Option<PrefixCreditProbe<'_>>,
        cached_media_check: Option<CachedMediaReadyCheck<'_>>,
        progress: Option<&Arc<TurnProgress>>,
        mut release_cache: F,
    ) -> Result<AdmissionReservePlan>
    where
        F: FnMut(&mut B, SeqId) -> Result<()>,
    {
        let mut grown_for_live_turns = false;
        let mut grown_before_reclaim = false;
        let mut pre_evict_grown = false;
        let mut pre_evict_reclaiming_state = false;
        let mut reclaimed_state = false;
        loop {
            // Idle same-owner non-continue planning: count the blocks that
            // releasing `seq_id`'s stale table will yield at commit WITHOUT
            // releasing it yet, so a refused pool grow, state error, defer, or
            // pre-commit cancellation never destroys the owner's live session.
            let (effective_snapshot, effective_reservation_blocks, used_own_stale, own_transfer) =
                self.project_own_stale_release(
                    seq_id,
                    snapshot,
                    reservation_blocks,
                    stored_credit,
                    candidate_state_bytes,
                    can_release_own_stale,
                );
            let mut decision = self.reserve_memory_decision(
                &effective_snapshot,
                effective_reservation_blocks,
                candidate_state_bytes,
            );
            let outstanding_bytes = {
                let inner = &self.inner;
                self.scheduler
                    .outstanding_scheduled_state_bytes(|seq| inner.scheduled_state_held_bytes(seq))
            };
            let capacity = self.inner.scheduled_state_capacity();
            let state = scheduled_state_fit(capacity, outstanding_bytes, state_candidate_bytes);
            if decision.admitted && state == ScheduledStateFit::Fits {
                let release_own_stale = used_own_stale
                    && !Self::fits_without_own_stale(&snapshot, &decision, own_transfer);
                if release_own_stale {
                    self.record_reserve_telemetry(&effective_snapshot, decision);
                } else {
                    self.record_actual_reserve_telemetry(
                        &snapshot,
                        reservation_blocks,
                        candidate_state_bytes,
                        decision,
                        used_own_stale && own_transfer > 0,
                    );
                }
                return Ok(AdmissionReservePlan {
                    outcome: MemoryReserveOutcome::Admitted,
                    release_own_stale,
                    reclaimed_state,
                });
            }
            // Splash `Cache::takeReclaim`: free pool extents first, then idle
            // owners; state is refused only once neither frees anything.
            if state != ScheduledStateFit::Fits
                && let Some(capacity) = capacity
                && self.inner.reclaim_for_scheduled_state(
                    capacity
                        .held
                        .saturating_add(outstanding_bytes)
                        .saturating_add(state_candidate_bytes)
                        .saturating_sub(capacity.budget),
                )
            {
                reclaimed_state = true;
                if let Some(check) = cached_media_check
                    && !self.inner.cached_media_prefix_ready(
                        check.seq_id,
                        check.tokens,
                        check.reuse_cache,
                        check.cache_salt,
                        check.contended,
                    )
                {
                    let latest = self
                        .inner
                        .scheduler_cache_snapshot()
                        .ok()
                        .flatten()
                        .unwrap_or(snapshot);
                    self.record_actual_reserve_telemetry(
                        &latest,
                        reservation_blocks,
                        candidate_state_bytes,
                        decision,
                        true,
                    );
                    return Ok(AdmissionReservePlan {
                        outcome: MemoryReserveOutcome::FallbackExclusive,
                        release_own_stale: false,
                        reclaimed_state,
                    });
                }
                let updated = self.inner.scheduler_cache_snapshot()?;
                self.reconcile_stored_credit_after_reclaim(
                    &mut reservation_blocks,
                    &mut stored_credit,
                    &mut snapshot,
                    updated,
                    prefix_probe,
                );
                continue;
            }
            // An on-demand family's pool starts at a runway: allow growth up to
            // the adapter's pre-evict limit (one linear extent, or one
            // authorized geometric step for geometric-growth pools) before an
            // idle owner's cache is given up. Shortfalls above that limit
            // reclaim unrelated idle owners first so the pool never overshoots
            // while an idle peer holds thousands of blocks. A refused grow
            // frees nothing: the idle owner's in-pool blocks go first, and
            // parked state beside the pool only once none is left.
            if self.inner.scheduler_books_on_demand()
                && !grown_before_reclaim
                && state == ScheduledStateFit::Fits
                && self.idle_memory_victim(seq_id).is_some()
                && let Some(needed) = grow_needed_blocks_for(
                    &effective_snapshot,
                    &decision,
                    scheduler_watermark_fraction(),
                )
                && self.inner.paged_adapter().is_none_or(|adapter| {
                    needed <= adapter.pre_evict_growth_limit_blocks().unwrap_or(needed)
                })
            {
                grown_before_reclaim = true;
                if let Some(grown) = self.try_grow_pool(needed, progress)? {
                    snapshot = grown;
                    continue;
                }
            }
            // Before evicting any idle peer on an unfulfillable no-live-turns
            // scheduled cached-media request (e.g., host headroom caps pool
            // growth below the request's net block need even after reclaiming
            // every idle peer), verify whether reclaiming all idle peers +
            // growing by the remaining minimum shortfall can satisfy the
            // reservation. Mirrors `plan_barrier_kv_step` for scheduled
            // cached-media turns so an unfulfillable turn never wipes healthy
            // idle peers, while keeping text-only turns' idle-reclaim-before-
            // final-grow behavior unchanged (freeing idle owners' off-pool
            // state can open headroom for the final pool grow).
            if !may_wait
                && cached_media_check.is_some()
                && !decision.admitted
                && state == ScheduledStateFit::Fits
                && self.inner.scheduler_books_on_demand()
                && self.inner.paged_adapter().is_some()
            {
                let mut joint_seqs = self.idle_owners(seq_id);
                let idle_count = joint_seqs.len();
                if idle_count > 0 {
                    if can_release_own_stale
                        && !self.scheduler.contains_seq(seq_id)
                        && !exceeds_max_pool_ceiling(
                            &snapshot,
                            reservation_blocks.saturating_add(stored_credit),
                            candidate_state_bytes,
                        )
                    {
                        joint_seqs.push(seq_id);
                    }
                    let (projected, projected_reservation_blocks, _, _) = self
                        .project_seqs_release(
                            &joint_seqs,
                            snapshot,
                            reservation_blocks,
                            stored_credit,
                        );
                    let projected_decision = self.reserve_memory_decision(
                        &projected,
                        projected_reservation_blocks,
                        candidate_state_bytes,
                    );
                    if !projected_decision.admitted {
                        let needed_growth = grow_needed_blocks_for(
                            &projected,
                            &projected_decision,
                            scheduler_watermark_fraction(),
                        );
                        let min_growth = needed_growth.unwrap_or(1).max(1);
                        let grow_room = snapshot
                            .max_total_blocks
                            .saturating_sub(snapshot.blocks.total_blocks);
                        if grow_room < min_growth {
                            self.record_actual_reserve_telemetry(
                                &snapshot,
                                reservation_blocks,
                                candidate_state_bytes,
                                decision,
                                used_own_stale && own_transfer > 0,
                            );
                            return Ok(AdmissionReservePlan {
                                outcome: MemoryReserveOutcome::Reject {
                                    total_blocks: snapshot.blocks.total_blocks,
                                },
                                release_own_stale: false,
                                reclaimed_state,
                            });
                        }
                        if pre_evict_grown {
                            let idle_held_state: u64 = joint_seqs[..idle_count]
                                .iter()
                                .map(|&id| self.inner.scheduled_state_held_bytes(id))
                                .sum();
                            let grown_blocks = self
                                .inner
                                .paged_adapter()
                                .and_then(PagedKVCacheAdapter::extent_growth_blocks)
                                .filter(|&extent| extent > 0)
                                .map_or(min_growth, |extent| {
                                    min_growth.div_ceil(extent).saturating_mul(extent)
                                })
                                .min(grow_room);
                            let proposed_total =
                                snapshot.blocks.total_blocks.saturating_add(grown_blocks);
                            let can_fit_after_idle_state = needed_growth.is_some()
                                && (idle_held_state > 0 || pre_evict_reclaiming_state)
                                && capacity
                                    .zip(
                                        self.inner
                                            .scheduled_state_budget_at_pool_blocks(proposed_total),
                                    )
                                    .is_some_and(|(cap, projected_budget)| {
                                        let projected_held =
                                            cap.held.saturating_sub(idle_held_state);
                                        projected_held
                                            .saturating_add(outstanding_bytes)
                                            .saturating_add(state_candidate_bytes)
                                            <= projected_budget
                                    });
                            if can_fit_after_idle_state {
                                pre_evict_reclaiming_state = true;
                            } else {
                                self.record_actual_reserve_telemetry(
                                    &snapshot,
                                    reservation_blocks,
                                    candidate_state_bytes,
                                    decision,
                                    used_own_stale && own_transfer > 0,
                                );
                                return Ok(AdmissionReservePlan {
                                    outcome: MemoryReserveOutcome::Reject {
                                        total_blocks: snapshot.blocks.total_blocks,
                                    },
                                    release_own_stale: false,
                                    reclaimed_state,
                                });
                            }
                        } else {
                            pre_evict_grown = true;
                            let before_total = snapshot.blocks.total_blocks;
                            if let Some(grown) = self.try_grow_pool(min_growth, progress)? {
                                if grown.blocks.total_blocks
                                    < before_total.saturating_add(min_growth)
                                {
                                    let grown_decision = self.reserve_memory_decision(
                                        &grown,
                                        reservation_blocks,
                                        candidate_state_bytes,
                                    );
                                    self.record_reserve_telemetry(&grown, grown_decision);
                                    return Ok(AdmissionReservePlan {
                                        outcome: MemoryReserveOutcome::Reject {
                                            total_blocks: grown.blocks.total_blocks,
                                        },
                                        release_own_stale: false,
                                        reclaimed_state,
                                    });
                                }
                                snapshot = grown;
                                continue;
                            }
                            self.record_actual_reserve_telemetry(
                                &snapshot,
                                reservation_blocks,
                                candidate_state_bytes,
                                decision,
                                used_own_stale && own_transfer > 0,
                            );
                            return Ok(AdmissionReservePlan {
                                outcome: MemoryReserveOutcome::Reject {
                                    total_blocks: snapshot.blocks.total_blocks,
                                },
                                release_own_stale: false,
                                reclaimed_state,
                            });
                        }
                    }
                }
            }
            if let Some(check) = cached_media_check
                && !self.inner.cached_media_prefix_ready(
                    check.seq_id,
                    check.tokens,
                    check.reuse_cache,
                    check.cache_salt,
                    check.contended,
                )
            {
                self.record_actual_reserve_telemetry(
                    &snapshot,
                    reservation_blocks,
                    candidate_state_bytes,
                    decision,
                    used_own_stale && own_transfer > 0,
                );
                return Ok(AdmissionReservePlan {
                    outcome: MemoryReserveOutcome::FallbackExclusive,
                    release_own_stale: false,
                    reclaimed_state,
                });
            }
            if !self.reclaim_one_idle_scheduled_with(seq_id, &mut release_cache)? {
                if state == ScheduledStateFit::Never {
                    self.record_actual_reserve_telemetry(
                        &snapshot,
                        reservation_blocks,
                        candidate_state_bytes,
                        decision,
                        used_own_stale && own_transfer > 0,
                    );
                    return Err(self.scheduled_state_exceeded(state_candidate_bytes));
                }
                if may_wait {
                    if self.inner.scheduler_books_on_demand()
                        && !grown_for_live_turns
                        && state == ScheduledStateFit::Fits
                        && let Some(needed) = grow_needed_blocks_for(
                            &effective_snapshot,
                            &decision,
                            scheduler_watermark_fraction(),
                        )
                    {
                        grown_for_live_turns = true;
                        if let Some(grown) = self.try_grow_pool(needed, progress)? {
                            snapshot = grown;
                            continue;
                        }
                    }
                    self.record_reserve_telemetry(&effective_snapshot, decision);
                    let effective_telemetry = Self::snapshot_memory_telemetry(&effective_snapshot);
                    let effective_available = effective_telemetry
                        .free_bytes
                        .saturating_add(effective_telemetry.reclaimable_bytes);
                    if state != ScheduledStateFit::Fits
                        || (!decision.admitted
                            && decision
                                .reserved_block_bytes
                                .saturating_add(decision.watermark_bytes)
                                <= effective_available)
                    {
                        self.scheduler.record_admission_deferred_state();
                    } else {
                        self.scheduler.record_admission_deferred_blocks();
                    }
                    return Ok(AdmissionReservePlan {
                        outcome: MemoryReserveOutcome::Defer,
                        release_own_stale: false,
                        reclaimed_state,
                    });
                }
                if state != ScheduledStateFit::Fits {
                    self.record_actual_reserve_telemetry(
                        &snapshot,
                        reservation_blocks,
                        candidate_state_bytes,
                        decision,
                        used_own_stale && own_transfer > 0,
                    );
                    return Err(self.scheduled_state_exceeded(state_candidate_bytes));
                }
                // No live turns: one pool grow may still make the
                // reservation fit, so grow-and-retry once. The fit math
                // itself stays on CURRENT free + reclaimable counts (plus
                // `seq_id`'s projected own-stale blocks, released only at
                // commit) — capacity derived from the max pool would admit
                // against phantom free blocks. A declined or failed grow
                // keeps the existing Reject path byte-identical and leaves
                // `seq_id`'s prior KV table untouched.
                if let Some(grown) = self.try_grow_reservation_pool(
                    &effective_snapshot,
                    effective_reservation_blocks,
                    candidate_state_bytes,
                    progress,
                )? {
                    snapshot = grown;
                    let (
                        mut effective_grown,
                        mut effective_grown_blocks,
                        mut grown_own_stale,
                        mut grown_transfer,
                    ) = self.project_own_stale_release(
                        seq_id,
                        snapshot,
                        reservation_blocks,
                        stored_credit,
                        candidate_state_bytes,
                        can_release_own_stale,
                    );
                    decision = self.reserve_memory_decision(
                        &effective_grown,
                        effective_grown_blocks,
                        candidate_state_bytes,
                    );
                    if decision.admitted {
                        let mut post_grow_cap = self.inner.scheduled_state_capacity();
                        let mut post_grow_state = scheduled_state_fit(
                            post_grow_cap,
                            outstanding_bytes,
                            state_candidate_bytes,
                        );
                        while decision.admitted && post_grow_state != ScheduledStateFit::Fits {
                            let Some(cap) = post_grow_cap else {
                                break;
                            };
                            let shortfall = cap
                                .held
                                .saturating_add(outstanding_bytes)
                                .saturating_add(state_candidate_bytes)
                                .saturating_sub(cap.budget);
                            if !self.inner.reclaim_for_scheduled_state(shortfall) {
                                break;
                            }
                            reclaimed_state = true;
                            if let Some(check) = cached_media_check
                                && !self.inner.cached_media_prefix_ready(
                                    check.seq_id,
                                    check.tokens,
                                    check.reuse_cache,
                                    check.cache_salt,
                                    check.contended,
                                )
                            {
                                let latest = self
                                    .inner
                                    .scheduler_cache_snapshot()
                                    .ok()
                                    .flatten()
                                    .unwrap_or(snapshot);
                                self.record_actual_reserve_telemetry(
                                    &latest,
                                    reservation_blocks,
                                    candidate_state_bytes,
                                    decision,
                                    true,
                                );
                                return Ok(AdmissionReservePlan {
                                    outcome: MemoryReserveOutcome::FallbackExclusive,
                                    release_own_stale: false,
                                    reclaimed_state,
                                });
                            }
                            let updated = match self.inner.scheduler_cache_snapshot() {
                                Ok(updated) => updated,
                                Err(err) => {
                                    self.record_actual_reserve_telemetry(
                                        &snapshot,
                                        reservation_blocks,
                                        candidate_state_bytes,
                                        decision,
                                        grown_own_stale && grown_transfer > 0,
                                    );
                                    return Err(err);
                                }
                            };
                            self.reconcile_stored_credit_after_reclaim(
                                &mut reservation_blocks,
                                &mut stored_credit,
                                &mut snapshot,
                                updated,
                                prefix_probe,
                            );
                            (
                                effective_grown,
                                effective_grown_blocks,
                                grown_own_stale,
                                grown_transfer,
                            ) = self.project_own_stale_release(
                                seq_id,
                                snapshot,
                                reservation_blocks,
                                stored_credit,
                                candidate_state_bytes,
                                can_release_own_stale,
                            );
                            decision = self.reserve_memory_decision(
                                &effective_grown,
                                effective_grown_blocks,
                                candidate_state_bytes,
                            );
                            post_grow_cap = self.inner.scheduled_state_capacity();
                            post_grow_state = scheduled_state_fit(
                                post_grow_cap,
                                outstanding_bytes,
                                state_candidate_bytes,
                            );
                        }
                        if decision.admitted {
                            if post_grow_state != ScheduledStateFit::Fits {
                                self.record_actual_reserve_telemetry(
                                    &snapshot,
                                    reservation_blocks,
                                    candidate_state_bytes,
                                    decision,
                                    grown_own_stale && grown_transfer > 0,
                                );
                                return Err(self.scheduled_state_exceeded(state_candidate_bytes));
                            }
                            let release_own_stale = grown_own_stale
                                && !Self::fits_without_own_stale(
                                    &snapshot,
                                    &decision,
                                    grown_transfer,
                                );
                            if release_own_stale {
                                self.record_reserve_telemetry(&effective_grown, decision);
                            } else {
                                self.record_actual_reserve_telemetry(
                                    &snapshot,
                                    reservation_blocks,
                                    candidate_state_bytes,
                                    decision,
                                    grown_own_stale && grown_transfer > 0,
                                );
                            }
                            return Ok(AdmissionReservePlan {
                                outcome: MemoryReserveOutcome::Admitted,
                                release_own_stale,
                                reclaimed_state,
                            });
                        }
                    }
                    self.record_actual_reserve_telemetry(
                        &snapshot,
                        reservation_blocks,
                        candidate_state_bytes,
                        decision,
                        grown_own_stale && grown_transfer > 0,
                    );
                    return Ok(AdmissionReservePlan {
                        outcome: MemoryReserveOutcome::Reject {
                            total_blocks: snapshot.blocks.total_blocks,
                        },
                        release_own_stale: false,
                        reclaimed_state,
                    });
                }
                self.record_actual_reserve_telemetry(
                    &snapshot,
                    reservation_blocks,
                    candidate_state_bytes,
                    decision,
                    used_own_stale && own_transfer > 0,
                );
                return Ok(AdmissionReservePlan {
                    outcome: MemoryReserveOutcome::Reject {
                        total_blocks: snapshot.blocks.total_blocks,
                    },
                    release_own_stale: false,
                    reclaimed_state,
                });
            }
            let updated = self.inner.scheduler_cache_snapshot()?;
            self.reconcile_stored_credit_after_reclaim(
                &mut reservation_blocks,
                &mut stored_credit,
                &mut snapshot,
                updated,
                prefix_probe,
            );
        }
    }

    /// One-shot pool grow for the no-live-turns Reject edge of
    /// `try_reserve_reclaiming_idle_with`: only when the pool sits below
    /// its max and the reservation still fits the max-pool ceiling does the
    /// pool grow by the byte shortfall (blocks plus recurrent state) over
    /// current free + reclaimable. Returns the fresh snapshot so the caller
    /// can re-run the reserve decision once. `Ok(None)` covers every
    /// keep-the-Reject-path case: no paged adapter, pool already at max,
    /// reservation above the max ceiling, zero shortfall, or a
    /// declined/failed grow. Admission runs on the model thread, so the
    /// adapter grow contract holds.
    fn try_grow_reservation_pool(
        &mut self,
        snapshot: &SchedulerCacheSnapshot,
        reservation_blocks: u32,
        candidate_state_bytes: u64,
        progress: Option<&Arc<TurnProgress>>,
    ) -> Result<Option<SchedulerCacheSnapshot>> {
        let Some(needed) = grow_needed_blocks(
            snapshot,
            reservation_blocks,
            candidate_state_bytes,
            self.inner.scheduled_recurrent_bytes(),
        ) else {
            return Ok(None);
        };
        self.try_grow_pool(needed, progress)
    }

    /// Grows the pool by `needed` blocks; the fresh snapshot, or `None`
    /// when it did not grow.
    fn try_grow_pool(
        &mut self,
        needed: u32,
        progress: Option<&Arc<TurnProgress>>,
    ) -> Result<Option<SchedulerCacheSnapshot>> {
        let grew = if let Some(adapter) = self.inner.paged_adapter_mut() {
            mark(progress, Waiting::Prepare);
            adapter.try_grow_pool(needed)
        } else {
            false
        };
        if grew {
            self.inner.scheduler_cache_snapshot()
        } else {
            Ok(None)
        }
    }

    fn context_length_exceeded(reservation_blocks: u32, total_blocks: u32) -> Error {
        Error::from_reason(format!(
            "context_length_exceeded: request requires {} paged blocks but the pool has {}",
            reservation_blocks, total_blocks
        ))
    }

    #[cfg(not(feature = "test-hooks"))]
    fn context_length_exceeded_max(reservation_blocks: u32, max_total_blocks: u32) -> Error {
        Self::context_length_exceeded_max_impl(reservation_blocks, max_total_blocks)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn context_length_exceeded_max(reservation_blocks: u32, max_total_blocks: u32) -> Error {
        Self::context_length_exceeded_max_impl(reservation_blocks, max_total_blocks)
    }

    fn context_length_exceeded_max_impl(reservation_blocks: u32, max_total_blocks: u32) -> Error {
        Error::from_reason(format!(
            "context_length_exceeded: request requires {} paged blocks but the max pool holds {}",
            reservation_blocks, max_total_blocks
        ))
    }

    fn admission_block_size(&self) -> u32 {
        self.inner
            .paged_adapter()
            .map(PagedKVCacheAdapter::block_size)
            .or_else(|| self.inner.scheduler_block_size().ok())
            .unwrap_or(1)
            .max(1)
    }

    /// Blocks an admission charges: the reservation less kept live blocks
    /// (same-owner continuation) or hot pinned stored-prefix blocks (`reuse`),
    /// avoiding double-counting blocks already present in `reclaimable_blocks`.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn admission_charge(
        &self,
        reservation_blocks: u32,
        seq_id: SeqId,
        tokens: &[u32],
        reuse: bool,
        stored_prefix_tokens: u32,
        reclaimable_blocks: u32,
    ) -> u32 {
        let keep_live =
            reusable_keep_live_blocks(self.inner.paged_adapter(), seq_id, tokens, reuse);
        self.admission_charge_with_keep_live(
            reservation_blocks,
            keep_live,
            reuse,
            stored_prefix_tokens,
            reclaimable_blocks,
        )
    }

    fn admission_charge_with_keep_live(
        &self,
        reservation_blocks: u32,
        keep_live: u32,
        reuse: bool,
        stored_prefix_tokens: u32,
        reclaimable_blocks: u32,
    ) -> u32 {
        let stored_blocks = if reuse {
            let block_size = self.admission_block_size();
            (stored_prefix_tokens / block_size).saturating_sub(reclaimable_blocks)
        } else {
            0
        };
        let credited = keep_live.max(stored_blocks).min(reservation_blocks);
        reservation_blocks.saturating_sub(credited)
    }

    fn live_prefix_compatible_for_prepared(&self, prepared: &PreparedTurn) -> bool {
        let media_turn =
            prepared.fallback_cmd.is_some() || !prepared.admitted.plan.context_media.is_empty();
        !media_turn
            || self.inner.live_media_prefix_compatible(
                prepared.seq_id,
                &prepared.admitted.tokens,
                prepared.admitted.params.cache_salt,
            )
    }

    fn reusable_keep_live_blocks_for_prepared(&self, prepared: &PreparedTurn, reuse: bool) -> u32 {
        if !self.live_prefix_compatible_for_prepared(prepared) {
            return 0;
        }
        reusable_keep_live_blocks(
            self.inner.paged_adapter(),
            prepared.seq_id,
            &prepared.admitted.tokens,
            reuse,
        )
    }

    /// Whether the scheduler holds the prepared start back
    /// (`Scheduler::prefillAdmissionOrder`), which Splash ranks by its
    /// cached tokens: a live continuation's are the ones it keeps, a start
    /// on a stored state's the ones it resumes at.
    #[cfg(not(feature = "test-hooks"))]
    fn admission_waits(&self, prepared: &PreparedTurn) -> bool {
        self.admission_waits_impl(prepared)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn admission_waits(&self, prepared: &PreparedTurn) -> bool {
        self.admission_waits_impl(prepared)
    }

    fn admission_waits_impl(&self, prepared: &PreparedTurn) -> bool {
        let tokens = &prepared.admitted.tokens;
        let reuse = prepared.admitted.plan.is_delta || prepared.admitted.params.reuse_cache;
        let live = if self.live_prefix_compatible_for_prepared(prepared) {
            live_held_prefix(self.inner.paged_adapter(), prepared.seq_id, tokens, reuse)
                .map_or(0, |kept| u32::try_from(kept).unwrap_or(u32::MAX))
        } else {
            0
        };
        let stored = if reuse {
            self.stored_prefix(prepared)
        } else {
            0
        };
        let cached = live.max(stored);
        let prompt_tokens = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        let processed = cached.min(prompt_tokens.saturating_sub(1));
        let remaining = prompt_tokens.saturating_sub(processed);
        let first_slice_rows = if let Some(ends) =
            self.inner
                .scheduler_prefill_ends(prepared.seq_id, prompt_tokens, cached)
            && ends.last() == Some(&prompt_tokens)
            && ends.first().is_some_and(|&end| end > cached)
            && ends.windows(2).all(|pair| pair[0] < pair[1])
        {
            Some(ends[0].saturating_sub(processed).max(1))
        } else if self.scheduler.has_exact_prefill_lane(prepared.seq_id) {
            Some(
                remaining
                    .min(self.inner.scheduler_prefill_slice_tokens().max(1))
                    .max(1),
            )
        } else {
            None
        };
        let passes = self.inner.prefill_runs_in_passes(prepared.seq_id);
        if self.scheduler.serves_candidate_with_first_slice(
            prepared.seq_id,
            cached,
            prompt_tokens,
            prepared.order,
            prepared.overtaken,
            passes,
            first_slice_rows,
        ) {
            return false;
        }
        // When a peer is paused mid-pass (`started_rows.is_some()`), a turn
        // whose stored prefix will park an asynchronous background cold-tier
        // restore (never synchronous disk I/O on the model thread) and whose
        // remaining suffix will be served once the peer's active pass unit
        // finishes can start its background SSD restore immediately; live GPU
        // execution still keeps the paused pass unit first via `leads_before`.
        if stored > live
            && prepared.fallback_cmd.is_none()
            && self.inner.will_park_async_cold_restore(
                prepared.seq_id,
                tokens,
                reuse,
                prepared.admitted.params.cache_salt,
            )
        {
            return !self.scheduler.serves_candidate_after_started_passes(
                prepared.seq_id,
                cached,
                prompt_tokens,
                prepared.order,
                prepared.overtaken,
                passes,
                first_slice_rows,
            );
        }
        true
    }

    /// The backend's stored-state probe of the start's prompt, taken again
    /// only once the backend's probe generation moved.
    #[cfg(not(feature = "test-hooks"))]
    fn stored_prefix(&self, prepared: &PreparedTurn) -> u32 {
        self.stored_prefix_impl(prepared)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn stored_prefix(&self, prepared: &PreparedTurn) -> u32 {
        self.stored_prefix_impl(prepared)
    }

    fn stored_prefix_impl(&self, prepared: &PreparedTurn) -> u32 {
        let generation = self.inner.scheduled_prefix_probe_generation();
        if let Some(probed) = prepared
            .stored_prefix
            .get()
            .filter(|probed| probed.generation == generation)
        {
            return probed.tokens;
        }
        let tokens = self.inner.scheduled_prefix_probe_with_identity(
            prepared.seq_id,
            &prepared.admitted.tokens,
            prepared.admitted.tokens_identity.as_ref(),
            prepared.admitted.params.cache_salt,
        );
        prepared
            .stored_prefix
            .set(Some(ProbedPrefix { generation, tokens }));
        tokens
    }

    /// Splash `Engine::admitQueued`'s `queue` (`deferWait`): a start the
    /// scheduler holds back waits for scheduling, and its claim holds no
    /// room meanwhile. A start backing off from a lane wait is left as it
    /// is.
    fn defer_admission(&self, prepared: &mut PreparedTurn) {
        if self.judge_policy() != JudgePolicy::Ledger {
            return;
        }
        let governor = self.memory_governor();
        let wait = &mut prepared.resource_wait;
        let epoch = governor.epoch(self.inner.memory_model());
        if wait.reason == WaitReason::Concurrency && !retry_ready(wait, governor.now(), epoch) {
            return;
        }
        defer_wait(wait);
        if let Some(claim) = prepared.claim.as_ref() {
            let id = claim.id();
            // `sync_claims` never visits a held start, so its host refusal
            // is cleared here (Splash `Engine::deferWait` resets the
            // allocation failure `Engine::syncClaims` reads).
            governor.ledger(|ledger| {
                if ledger.claim(id).is_some_and(|state| state.waiting) {
                    ledger.set_waiting(id, false);
                }
                ledger.set_host_refused_waiting(id, false);
            });
        }
    }

    /// Attempt to discover, rank, and pin `prepared` onto an eligible active
    /// leader sequence sharing at least `min_tokens` uncached tokens.
    fn try_pin_coalesce_leader(
        &mut self,
        prepared: &mut PreparedTurn,
        cached: u32,
        min_tokens: u32,
        started_at: f64,
        now: f64,
        relinks: u8,
    ) -> bool {
        let block_size = prepared.block_size;
        let salt = prepared.admitted.params.cache_salt;
        let follower_tokens = &prepared.admitted.tokens;
        struct Candidate {
            leader_seq: SeqId,
            shared_break: u32,
            leader_computed: u32,
            leader_prompt: u32,
            arrival_order: u64,
        }
        let mut candidates: Vec<Candidate> = self
            .scheduler
            .turns()
            .filter(|turn| {
                turn.seq_id != prepared.seq_id
                    && matches!(turn.status, TurnStatus::Waiting | TurnStatus::Running)
                    && !is_cancelled(turn)
                    && turn.payload.failure.is_none()
                    && turn.payload.preemption_replay.is_none()
                    && turn.payload.reuse_cache
                    && turn.payload.params.cache_salt == salt
                    && turn.num_computed_tokens < turn.prompt_tokens
                    && self.inner.can_lead_prefix_coalesce(turn.seq_id)
            })
            .filter_map(|turn| {
                let shared_break = block_aligned_shared_prefix(
                    &turn.payload.prompt_tokens,
                    follower_tokens,
                    block_size,
                );
                if shared_break > turn.num_computed_tokens
                    && shared_break.saturating_sub(cached) >= min_tokens
                {
                    Some(Candidate {
                        leader_seq: turn.seq_id,
                        shared_break,
                        leader_computed: turn.num_computed_tokens,
                        leader_prompt: turn.prompt_tokens,
                        arrival_order: turn.arrival_order(),
                    })
                } else {
                    None
                }
            })
            .collect();
        if candidates.is_empty() {
            return false;
        }
        candidates.sort_by(|a, b| {
            (
                b.shared_break,
                b.leader_computed,
                std::cmp::Reverse(b.arrival_order),
            )
                .cmp(&(
                    a.shared_break,
                    a.leader_computed,
                    std::cmp::Reverse(a.arrival_order),
                ))
        });

        let is_measured = !self.scratch && self.inner.measured_prefill_cut().is_some();
        for candidate in candidates {
            let mut target_break = None;
            if self
                .inner
                .register_shared_prefill_break(candidate.leader_seq, candidate.shared_break)
            {
                target_break = Some(candidate.shared_break);
            } else {
                let mut breaks = self.inner.extra_prefill_breaks_for(
                    candidate.leader_seq,
                    candidate.leader_prompt,
                    candidate.leader_computed,
                );
                breaks.sort_unstable();
                breaks.dedup();
                for b in breaks.into_iter().rev() {
                    if b <= candidate.shared_break
                        && b > candidate.leader_computed
                        && b.saturating_sub(cached) >= min_tokens
                        && self
                            .inner
                            .register_shared_prefill_break(candidate.leader_seq, b)
                    {
                        target_break = Some(b);
                        break;
                    }
                }
            }
            let Some(target_break) = target_break else {
                continue;
            };
            let Some(leader) = self
                .scheduler
                .turns_mut()
                .find(|turn| turn.seq_id == candidate.leader_seq)
            else {
                continue;
            };
            *self
                .shared_coalesce_breaks
                .entry(candidate.leader_seq)
                .or_default()
                .entry(target_break)
                .or_insert(0) += 1;
            if !is_measured
                && target_break > leader.num_computed_tokens
                && target_break <= leader.prompt_tokens
                && let Err(idx) = leader.pinned_prefill_breaks.binary_search(&target_break)
            {
                leader.pinned_prefill_breaks.insert(idx, target_break);
            }
            let rows_done = self
                .inner
                .prefill_rows_done(candidate.leader_seq)
                .unwrap_or(0);
            prepared.coalesce = Some(PrefixCoalesce {
                leader_seq: candidate.leader_seq,
                target_break,
                started_at,
                last_progress_at: now,
                last_leader_progress: (candidate.leader_computed, rows_done),
                relinks,
            });
            return true;
        }
        false
    }

    /// Release a follower's active coalescing pin from its leader, decrementing
    /// the dynamic boundary refcount and unregistering the boundary from the
    /// backend (and recomputing non-Measured `pinned_prefill_breaks`) once no
    /// follower remains pinned to it. Static structural breakpoints on the
    /// leader are preserved.
    fn release_coalesce_pin(&mut self, prepared: &mut PreparedTurn) {
        let Some(state) = prepared.coalesce.take() else {
            return;
        };
        let Self {
            scheduler,
            inner,
            scratch,
            shared_coalesce_breaks,
            ..
        } = self;
        let is_measured = !*scratch && inner.measured_prefill_cut().is_some();
        let (removed_last, remove_seq_map) = match shared_coalesce_breaks.get_mut(&state.leader_seq)
        {
            Some(breaks) => {
                let removed_last = match breaks.get_mut(&state.target_break) {
                    Some(count) if *count > 1 => {
                        *count -= 1;
                        false
                    }
                    Some(_) => {
                        breaks.remove(&state.target_break);
                        true
                    }
                    None => false,
                };
                (removed_last, breaks.is_empty())
            }
            None => (false, false),
        };
        if remove_seq_map {
            shared_coalesce_breaks.remove(&state.leader_seq);
        }
        if !removed_last {
            return;
        }
        let Some(leader) = scheduler
            .turns_mut()
            .find(|turn| turn.seq_id == state.leader_seq)
        else {
            return;
        };
        let bs = leader.block_size.max(1);
        let is_static = leader
            .payload
            .prefix_breakpoints
            .iter()
            .any(|&raw| raw == state.target_break || (raw / bs) * bs == state.target_break);
        if !is_static {
            inner.unregister_shared_prefill_break(state.leader_seq, state.target_break);
            if !is_measured && matches!(leader.status, TurnStatus::Waiting | TurnStatus::Running) {
                let target = leader
                    .payload
                    .preemption_replay
                    .as_ref()
                    .map_or(leader.prompt_tokens, |replay| replay.tokens.len() as u32);
                if leader.num_computed_tokens < target {
                    let mut extra_breaks = inner.extra_prefill_breaks_for(
                        leader.seq_id,
                        target,
                        leader.num_computed_tokens,
                    );
                    if let Some(active) = shared_coalesce_breaks.get(&leader.seq_id) {
                        for &b in active.keys() {
                            if b > leader.num_computed_tokens && b < target {
                                extra_breaks.push(b);
                            }
                        }
                    }
                    extra_breaks.sort_unstable();
                    extra_breaks.dedup();
                    let plan = plan_prefill_breaks(
                        inner,
                        leader.seq_id,
                        leader.num_computed_tokens,
                        target,
                        extra_breaks,
                    );
                    leader.pinned_prefill_breaks = plan.breaks;
                    leader.whole_prompt_prefill = plan.whole;
                    leader.exact_prefill_breaks = plan.exact;
                }
            }
        }
    }

    /// Opt-in concurrent cold-prefix coalescing: holds a follower in
    /// `self.held` while an active leader prefills and publishes their
    /// shared prefix anchor.
    #[cfg(not(feature = "test-hooks"))]
    fn coalesce_waits(&mut self, prepared: &mut PreparedTurn) -> bool {
        self.coalesce_waits_impl(prepared)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn coalesce_waits(&mut self, prepared: &mut PreparedTurn) -> bool {
        self.coalesce_waits_impl(prepared)
    }

    fn coalesce_waits_impl(&mut self, prepared: &mut PreparedTurn) -> bool {
        let Some(min_tokens) = self.inner.prefix_coalesce_min_tokens() else {
            self.release_coalesce_pin(prepared);
            return false;
        };
        if min_tokens == 0
            || prepared.coalesce_exhausted
            || prepared.admitted.plan.is_delta
            || !prepared.admitted.params.reuse_cache
            || prepared.block_size == 0
            || prepared.fallback_cmd.is_some()
            || !prepared.admitted.plan.context_media.is_empty()
        {
            self.release_coalesce_pin(prepared);
            return false;
        }
        let now = self.memory_governor().now();
        let live = live_held_prefix(
            self.inner.paged_adapter(),
            prepared.seq_id,
            &prepared.admitted.tokens,
            true,
        )
        .map_or(0, |kept| u32::try_from(kept).unwrap_or(u32::MAX));
        let stored = self.stored_prefix(prepared);
        let cached = live.max(stored);

        if let Some(mut state) = prepared.coalesce {
            // (1) Check whether the target prefix is now cached FIRST so a
            // leader that published and already finished still wakes followers.
            if cached >= state.target_break {
                self.release_coalesce_pin(prepared);
                prepared.stored_prefix.set(None);
                return false;
            }
            // (2) Hard wait cap from original `started_at`.
            if now - state.started_at >= PREFIX_COALESCE_MAX_WAIT_SECONDS {
                self.release_coalesce_pin(prepared);
                prepared.coalesce_exhausted = true;
                prepared.stored_prefix.set(None);
                return false;
            }
            // (3) Check whether the pinned leader is still eligible; relink up
            // to `PREFIX_COALESCE_MAX_RELINKS` preserving original `started_at`
            // while resetting stall progress to the new leader. A prefill
            // preemption replay that still preserves `state.target_break` in
            // `shared_coalesce_breaks` or static `prefix_breakpoints` stays
            // valid so `try_resume_preempted` recovery completes for held
            // followers.
            let leader_info = self
                .scheduler
                .turns()
                .find(|turn| turn.seq_id == state.leader_seq)
                .and_then(|leader| {
                    let bs = leader.block_size.max(1);
                    let replay_invalid =
                        leader
                            .payload
                            .preemption_replay
                            .as_ref()
                            .is_some_and(|replay| {
                                replay.suppress_sample
                                    || (replay.tokens.len() as u32) <= state.target_break
                                    || !(self
                                        .shared_coalesce_breaks
                                        .get(&leader.seq_id)
                                        .is_some_and(|breaks| {
                                            breaks.contains_key(&state.target_break)
                                        })
                                        || leader.payload.prefix_breakpoints.iter().any(|&raw| {
                                            raw == state.target_break
                                                || (raw / bs) * bs == state.target_break
                                        }))
                            });
                    let valid = matches!(leader.status, TurnStatus::Waiting | TurnStatus::Running)
                        && !is_cancelled(leader)
                        && leader.payload.failure.is_none()
                        && !replay_invalid
                        && self.inner.can_lead_prefix_coalesce(leader.seq_id);
                    valid.then_some(leader.num_computed_tokens)
                });
            let Some(leader_computed) = leader_info else {
                self.release_coalesce_pin(prepared);
                if state.relinks < PREFIX_COALESCE_MAX_RELINKS
                    && self.try_pin_coalesce_leader(
                        prepared,
                        cached,
                        min_tokens,
                        state.started_at,
                        now,
                        state.relinks + 1,
                    )
                {
                    return true;
                }
                prepared.coalesce_exhausted = true;
                prepared.stored_prefix.set(None);
                return false;
            };
            // (4) Governor refusal guard: leader passed `target_break` without
            // publishing a restorable anchor.
            if leader_computed >= state.target_break {
                self.release_coalesce_pin(prepared);
                prepared.coalesce_exhausted = true;
                prepared.stored_prefix.set(None);
                return false;
            }
            // (5) Progress tracking & stall guard.
            let rows_done = self.inner.prefill_rows_done(state.leader_seq).unwrap_or(0);
            let progress = (leader_computed, rows_done);
            if progress > state.last_leader_progress {
                state.last_leader_progress = progress;
                state.last_progress_at = now;
                prepared.coalesce = Some(state);
                return true;
            }
            // A prefill-preemption rewind lowers `num_computed_tokens`; update
            // the baseline without refreshing `last_progress_at` so forward
            // replay progress resets the stall timer while a stuck rewind still
            // trips the 10s stall cap.
            if progress.0 < state.last_leader_progress.0 {
                state.last_leader_progress = progress;
                prepared.coalesce = Some(state);
            }
            if now - state.last_progress_at >= PREFIX_COALESCE_STALL_SECONDS {
                self.release_coalesce_pin(prepared);
                prepared.coalesce_exhausted = true;
                prepared.stored_prefix.set(None);
                return false;
            }
            return true;
        }

        self.try_pin_coalesce_leader(prepared, cached, min_tokens, now, now, 0)
    }

    #[cfg(all(test, not(feature = "test-hooks")))]
    #[allow(dead_code)]
    fn admit_prepared(
        &mut self,
        prepared: Box<PreparedTurn>,
    ) -> std::result::Result<Option<TurnState<ScheduledTurn<B::PrefixState>>>, Box<PreparedTurn>>
    {
        self.admit_prepared_impl(prepared)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn admit_prepared(
        &mut self,
        prepared: Box<PreparedTurn>,
    ) -> std::result::Result<Option<TurnState<ScheduledTurn<B::PrefixState>>>, Box<PreparedTurn>>
    {
        self.admit_prepared_impl(prepared)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn admit_prepared_impl(
        &mut self,
        prepared: Box<PreparedTurn>,
    ) -> std::result::Result<Option<TurnState<ScheduledTurn<B::PrefixState>>>, Box<PreparedTurn>>
    {
        match self.admit_prepared_inner(prepared) {
            AdmitPreparedOutcome::Admitted(turn) => Ok(Some(*turn)),
            AdmitPreparedOutcome::Finished => Ok(None),
            AdmitPreparedOutcome::Deferred(prepared, _) => Err(prepared),
            AdmitPreparedOutcome::FallbackExclusive(queued) => {
                self.pending.push_front(queued);
                Ok(None)
            }
        }
    }

    fn admit_prepared_inner(&mut self, mut prepared: Box<PreparedTurn>) -> AdmitPreparedOutcome<B> {
        if prepared.cancelled.load(Ordering::Relaxed) {
            self.cleanup_rejected_prepared(&mut prepared);
            let PreparedTurn {
                response,
                cancelled,
                ..
            } = *prepared;
            response.send_error(
                Error::from_reason(engine::session::CHAT_SESSION_CANCELLED),
                cancelled.as_ref(),
            );
            return AdmitPreparedOutcome::Finished;
        }
        // Opt-in concurrent cold-prefix coalescing: hold followers in
        // `self.held` (zero lanes/KV/governor claims, zero HoL blocking)
        // while a leader prefills and publishes their shared prefix.
        if self.coalesce_waits(&mut prepared) {
            prepared.held = true;
            self.defer_admission(&mut prepared);
            if prepared.order.is_none() {
                prepared.order = Some(self.scheduler.reserve_order());
            }
            return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotCoalesce);
        }
        // Splash `Scheduler::prefillAdmissionOrder`: it takes no memory
        // until the unit it would join serves it.
        prepared.held = self.admission_waits(&prepared);
        if prepared.held {
            self.defer_admission(&mut prepared);
            if prepared.order.is_none() {
                prepared.order = Some(self.scheduler.reserve_order());
            }
            return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotPrefillOrder);
        }
        // Pre-eviction cached-media readiness check: if the covering media
        // prefix vanished (or needs blocking SSD I/O under contention), fall
        // back to the exclusive lane BEFORE `admit_claimed`,
        // `ensure_recurrent_slot`, `try_reserve_reclaiming_idle_for_admission`,
        // or `release_own_stale` can evict any unrelated idle peer.
        if prepared.fallback_cmd.is_some() {
            let reuse = prepared.admitted.plan.is_delta || prepared.admitted.params.reuse_cache;
            if !self.inner.cached_media_prefix_ready(
                prepared.seq_id,
                &prepared.admitted.tokens,
                reuse,
                prepared.admitted.params.cache_salt,
                self.scheduler.has_live_turns(),
            ) {
                return self.fallback_prepared_exclusive(prepared);
            }
        }
        self.reconcile_ssd_kv_recovery();
        let text_only_for_ssd = prepared.fallback_cmd.is_none()
            && prepared.admitted.plan.context_media.is_empty()
            && prepared.admitted.images.is_empty()
            && prepared.admitted.audio.is_empty()
            && (!prepared.admitted.plan.is_delta || self.inner.seq_preemptible(prepared.seq_id));
        let explicit_max_new = prepared.admitted.config.explicit_max_new_tokens();
        if self.inner.supports_scheduled_ssd_kv()
            && !self.inner.has_active_ssd_kv()
            && text_only_for_ssd
        {
            let needs_ssd_now = self.inner.turn_requires_exclusive_ssd_kv(
                prepared.seq_id,
                prepared.admitted.tokens.len() as u32,
                explicit_max_new,
            );
            if self.scheduler.has_non_preemptible_live_turn() {
                if needs_ssd_now {
                    prepared.held = true;
                    self.defer_admission(&mut prepared);
                    return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
                }
            } else {
                if needs_ssd_now
                    && !prepared.admitted.plan.is_delta
                    && !self.scheduler.contains_seq(prepared.seq_id)
                    && !self.inner.seq_preemptible(prepared.seq_id)
                {
                    let _ = self.release_owner(prepared.seq_id);
                }
                let promo = self.inner.prepare_scheduled_ssd_kv_for_turn(
                    prepared.seq_id,
                    prepared.admitted.tokens.len(),
                    explicit_max_new,
                    false,
                );
                self.reconcile_ssd_kv_recovery();
                match promo {
                    Ok(ScheduledSsdKvPromotion::NotNeeded | ScheduledSsdKvPromotion::Active) => {}
                    Ok(ScheduledSsdKvPromotion::Defer) => {
                        return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
                    }
                    Err(error) => {
                        self.cleanup_rejected_prepared(&mut prepared);
                        prepared
                            .response
                            .send_error(error, prepared.cancelled.as_ref());
                        return AdmitPreparedOutcome::Finished;
                    }
                }
            }
        }
        if self.inner.has_active_ssd_kv()
            && self.scheduler.waiting_len() + self.scheduler.running_len()
                >= self.effective_max_num_seqs()
        {
            prepared.held = true;
            self.defer_admission(&mut prepared);
            return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotLane);
        }
        let mut cache_snapshot = match self.inner.scheduler_cache_snapshot() {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.cleanup_rejected_prepared(&mut prepared);
                prepared
                    .response
                    .send_error(error, prepared.cancelled.as_ref());
                return AdmitPreparedOutcome::Finished;
            }
        };
        let candidate_state_bytes = prepared.reservation_state_bytes.saturating_sub(
            if self.inner.has_scheduled_recurrent(prepared.seq_id) {
                self.inner.recurrent_state_bytes()
            } else {
                0
            },
        );
        let ledger = self.judge_policy() == JudgePolicy::Ledger;
        // On the ledger the state is claimed from the governor beside the
        // pool, so only the KV blocks must fit the max pool.
        let pool_state_bytes = if ledger { 0 } else { candidate_state_bytes };
        if cache_snapshot.as_ref().is_some_and(|snapshot| {
            exceeds_max_pool_ceiling(snapshot, prepared.reservation_blocks, pool_state_bytes)
        }) {
            if !self.inner.has_active_ssd_kv()
                && self.inner.supports_scheduled_ssd_kv()
                && text_only_for_ssd
                && !self.scheduler.has_non_preemptible_live_turn()
            {
                if !prepared.admitted.plan.is_delta
                    && !self.scheduler.contains_seq(prepared.seq_id)
                    && !self.inner.seq_preemptible(prepared.seq_id)
                {
                    let _ = self.release_owner(prepared.seq_id);
                }
                let promo = self.inner.prepare_scheduled_ssd_kv_for_turn(
                    prepared.seq_id,
                    prepared.admitted.tokens.len(),
                    explicit_max_new,
                    true,
                );
                self.reconcile_ssd_kv_recovery();
                match promo {
                    Ok(ScheduledSsdKvPromotion::Active) => {
                        if self.scheduler.waiting_len() + self.scheduler.running_len()
                            >= self.effective_max_num_seqs()
                        {
                            prepared.held = true;
                            self.defer_admission(&mut prepared);
                            return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotLane);
                        }
                        cache_snapshot = match self.inner.scheduler_cache_snapshot() {
                            Ok(snapshot) => snapshot,
                            Err(error) => {
                                self.cleanup_rejected_prepared(&mut prepared);
                                prepared
                                    .response
                                    .send_error(error, prepared.cancelled.as_ref());
                                return AdmitPreparedOutcome::Finished;
                            }
                        };
                    }
                    Ok(ScheduledSsdKvPromotion::Defer) => {
                        return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
                    }
                    Ok(ScheduledSsdKvPromotion::NotNeeded) => {}
                    Err(error) => {
                        self.cleanup_rejected_prepared(&mut prepared);
                        prepared
                            .response
                            .send_error(error, prepared.cancelled.as_ref());
                        return AdmitPreparedOutcome::Finished;
                    }
                }
            }
            if cache_snapshot.as_ref().is_some_and(|snapshot| {
                exceeds_max_pool_ceiling(snapshot, prepared.reservation_blocks, pool_state_bytes)
            }) {
                self.cleanup_rejected_prepared(&mut prepared);
                let max_total_blocks =
                    cache_snapshot.map_or(0, |snapshot| snapshot.max_total_blocks);
                prepared.response.send_error(
                    Self::context_length_exceeded_max(
                        prepared.reservation_blocks,
                        max_total_blocks,
                    ),
                    prepared.cancelled.as_ref(),
                );
                return AdmitPreparedOutcome::Finished;
            }
        }
        // At most one live non-preemptible lane at a time: a lone
        // non-preemptible lane (e.g. a cached-image turn) can always preempt
        // text peers under KV pressure, whereas 2+ non-preemptible lanes on an
        // on-demand pool could deadlock on decode growth if pool extents are
        // reclaimed or host headroom declines growth. Hold in `self.held`
        // without HoL-blocking unrelated text turns or triggering GPU syncs.
        // Classify preemptibility from the incoming turn's admitted plan so a
        // plain-text `SessionStart` replacing an idle image owner stays
        // preemptible and runs concurrently beside an active cached-image lane.
        let turn_preemptible = prepared.fallback_cmd.is_none()
            && prepared.admitted.plan.context_media.is_empty()
            && (!prepared.admitted.plan.is_delta || self.inner.seq_preemptible(prepared.seq_id));
        if !turn_preemptible && self.scheduler.has_non_preemptible_live_turn() {
            prepared.held = true;
            self.defer_admission(&mut prepared);
            return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotLane);
        }
        // Per-turn pool-grow attribution: snapshot the adapter's cumulative
        // counters once before this turn's first memory/prefix admission
        // attempt can grow the pool, and preserve that baseline on
        // `PreparedTurn` across deferred retries so growth triggered on an
        // earlier attempt is never lost. With performance reporting off this
        // reads nothing. Every lane that grows through this adapter advances
        // these counters, so a concurrent lane's grow through it while this
        // turn is admitted and running is included in the turn's delta; a grow
        // driven through a different adapter sharing the `LayerKVPool` is not.
        if (prepared.admitted.params.report_performance || prepared.admitted.params.perf_metrics)
            && prepared.pool_grow_baseline.is_none()
        {
            prepared.pool_grow_baseline = self.inner.pool_grow_totals();
        }
        let mut cell = None;
        if ledger {
            match self.admit_claimed(&mut prepared) {
                Admitted::Granted(reservation) => cell = reservation,
                Admitted::Wait => {
                    return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
                }
                Admitted::Fail(error) => {
                    self.cleanup_rejected_prepared(&mut prepared);
                    prepared
                        .response
                        .send_error(error, prepared.cancelled.as_ref());
                    return AdmitPreparedOutcome::Finished;
                }
            }
        } else {
            // A preempted row resumes before any later turn books memory: a
            // booking taken now can keep the victim from ever fitting again,
            // while the victim blocks the later turn from running.
            if self.inner.scheduler_books_on_demand() && self.scheduler.has_preempted() {
                return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
            }
            if !self.ensure_recurrent_slot(prepared.seq_id) {
                return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
            }
        }
        let progress = reply_progress(&prepared.response).cloned();
        let mut scheduled_state_bytes = 0u64;
        let mut release_own_stale = false;
        if !ledger && let Some(snapshot) = cache_snapshot {
            let reuse = prepared.admitted.plan.is_delta || prepared.admitted.params.reuse_cache;
            let stored_prefix_tokens = if reuse {
                self.stored_prefix(&prepared)
            } else {
                0
            };
            let keep_live = self.reusable_keep_live_blocks_for_prepared(&prepared, reuse);
            let charge = self.admission_charge_with_keep_live(
                prepared.reservation_blocks,
                keep_live,
                reuse,
                stored_prefix_tokens,
                snapshot.blocks.reclaimable_blocks,
            );
            let stored_credit = prepared
                .reservation_blocks
                .saturating_sub(charge)
                .saturating_sub(keep_live);
            let state_candidate_bytes = self.inner.scheduled_state_candidate_bytes_with_media(
                prepared.seq_id,
                prepared.requested_tokens,
                matches!(
                    prepared.admitted.plan.decoder,
                    engine::plan::DecoderPlan::Speculative(_)
                ),
                !turn_preemptible,
            );
            scheduled_state_bytes = state_candidate_bytes
                .saturating_add(self.inner.scheduled_state_held_bytes(prepared.seq_id));
            let prefix_probe = (reuse && stored_credit > 0).then_some(PrefixCreditProbe {
                seq_id: prepared.seq_id,
                tokens: &prepared.admitted.tokens,
                cache_salt: prepared.admitted.params.cache_salt,
                keep_live,
            });
            let cached_media_check =
                prepared
                    .fallback_cmd
                    .is_some()
                    .then_some(CachedMediaReadyCheck {
                        seq_id: prepared.seq_id,
                        tokens: &prepared.admitted.tokens,
                        reuse_cache: reuse,
                        cache_salt: prepared.admitted.params.cache_salt,
                        contended: self.scheduler.has_live_turns(),
                    });
            let mut reserved = self.try_reserve_reclaiming_idle_for_admission_impl(
                prepared.seq_id,
                charge,
                candidate_state_bytes,
                state_candidate_bytes,
                snapshot,
                keep_live == 0,
                stored_credit,
                prefix_probe,
                cached_media_check,
                progress.as_ref(),
            );
            let try_ssd_aggregate_promote = !self.inner.has_active_ssd_kv()
                && self.inner.supports_scheduled_ssd_kv()
                && text_only_for_ssd
                && !self.scheduler.has_non_preemptible_live_turn()
                && matches!(
                    &reserved,
                    Ok(plan)
                        if matches!(plan.outcome, MemoryReserveOutcome::Reject { .. })
                            || (matches!(plan.outcome, MemoryReserveOutcome::Defer)
                                && !plan.reclaimed_state
                                && self.scheduler.has_live_turns()
                                && snapshot
                                    .blocks
                                    .total_blocks
                                    .saturating_sub(snapshot.blocks.free_blocks)
                                    .saturating_sub(snapshot.blocks.reclaimable_blocks)
                                    .saturating_add(charge)
                                    > snapshot.max_total_blocks)
                );
            if try_ssd_aggregate_promote {
                if !prepared.admitted.plan.is_delta
                    && !self.scheduler.contains_seq(prepared.seq_id)
                    && !self.inner.seq_preemptible(prepared.seq_id)
                {
                    let _ = self.release_owner(prepared.seq_id);
                }
                let promo = self.inner.prepare_scheduled_ssd_kv_for_turn(
                    prepared.seq_id,
                    prepared.admitted.tokens.len(),
                    explicit_max_new,
                    true,
                );
                self.reconcile_ssd_kv_recovery();
                match promo {
                    Ok(ScheduledSsdKvPromotion::Active) => {
                        if self.scheduler.waiting_len() + self.scheduler.running_len()
                            >= self.effective_max_num_seqs()
                        {
                            prepared.held = true;
                            self.defer_admission(&mut prepared);
                            return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotLane);
                        }
                        if let Some(ssd_snapshot) = match self.inner.scheduler_cache_snapshot() {
                            Ok(s) => s,
                            Err(error) => {
                                self.cleanup_rejected_prepared(&mut prepared);
                                prepared
                                    .response
                                    .send_error(error, prepared.cancelled.as_ref());
                                return AdmitPreparedOutcome::Finished;
                            }
                        } {
                            reserved = self.try_reserve_reclaiming_idle_for_admission_impl(
                                prepared.seq_id,
                                prepared.reservation_blocks,
                                candidate_state_bytes,
                                state_candidate_bytes,
                                ssd_snapshot,
                                true,
                                0,
                                None,
                                None,
                                progress.as_ref(),
                            );
                        }
                    }
                    Ok(ScheduledSsdKvPromotion::Defer) => {
                        return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
                    }
                    Ok(ScheduledSsdKvPromotion::NotNeeded) => {}
                    Err(error) => {
                        self.cleanup_rejected_prepared(&mut prepared);
                        prepared
                            .response
                            .send_error(error, prepared.cancelled.as_ref());
                        return AdmitPreparedOutcome::Finished;
                    }
                }
            }
            match reserved {
                Ok(plan) => match plan.outcome {
                    MemoryReserveOutcome::Admitted => {
                        release_own_stale = plan.release_own_stale;
                    }
                    MemoryReserveOutcome::Defer => {
                        if plan.reclaimed_state {
                            prepared.stored_prefix.set(None);
                        }
                        return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
                    }
                    MemoryReserveOutcome::FallbackExclusive => {
                        return self.fallback_prepared_exclusive(prepared);
                    }
                    MemoryReserveOutcome::Reject { total_blocks } => {
                        self.cleanup_rejected_prepared(&mut prepared);
                        prepared.response.send_error(
                            Self::context_length_exceeded(
                                prepared.reservation_blocks,
                                total_blocks,
                            ),
                            prepared.cancelled.as_ref(),
                        );
                        return AdmitPreparedOutcome::Finished;
                    }
                },
                Err(error) => {
                    self.cleanup_rejected_prepared(&mut prepared);
                    prepared
                        .response
                        .send_error(error, prepared.cancelled.as_ref());
                    return AdmitPreparedOutcome::Finished;
                }
            }
        }

        if prepared.cancelled.load(Ordering::Relaxed) {
            self.cleanup_rejected_prepared(&mut prepared);
            prepared.response.send_error(
                Error::from_reason(engine::session::CHAT_SESSION_CANCELLED),
                prepared.cancelled.as_ref(),
            );
            return AdmitPreparedOutcome::Finished;
        }
        mark(progress.as_ref(), Waiting::Prepare);
        let seq_id = prepared.seq_id;
        if let Err(error) = self.inner.activate_scheduled_recurrent(seq_id) {
            self.cleanup_rejected_prepared(&mut prepared);
            prepared
                .response
                .send_error(error, prepared.cancelled.as_ref());
            return AdmitPreparedOutcome::Finished;
        }
        // Replacement commit point: admission, pool growth, final cancellation,
        // and recurrent-row activation have all succeeded, so release `seq_id`'s
        // stale non-continue KV table now if planning relied on its blocks.
        if release_own_stale && let Err(error) = self.inner.release_scheduled_cache(seq_id) {
            self.cleanup_rejected_prepared(&mut prepared);
            prepared
                .response
                .send_error(error, prepared.cancelled.as_ref());
            return AdmitPreparedOutcome::Finished;
        }
        let owner_state = self
            .owner_states
            .entry(prepared.owner_id.clone())
            .or_default();
        self.inner.install_owner_state(seq_id, owner_state);
        self.inner.set_cache_owner_id(
            &prepared.admitted.params.cache_owner_id,
            prepared.admitted.params.cache_root_owner_id.as_deref(),
        );
        self.inner.scheduled_turn_opened(seq_id);
        self.inner
            .set_turn_cancel_flag(Some(Arc::clone(&prepared.cancelled)));
        let owner_history = self
            .owner_states
            .get(&prepared.owner_id)
            .map(B::owner_tokens)
            .unwrap_or_default()
            .to_vec();
        let scope = prepared
            .claim
            .as_ref()
            .map(|claim| Scope::enter_lane(claim.claim()));
        self.inner.set_generation_suffix(
            prepared
                .admitted
                .tokenizer
                .generation_suffix(&prepared.admitted.config)
                .ok()
                .flatten(),
        );
        let installed = engine::progress::install_prepare_progress(progress);
        let reuse_cache = prepared.admitted.plan.is_delta || prepared.admitted.params.reuse_cache;
        let prompt_len = u32::try_from(prepared.admitted.tokens.len()).unwrap_or(u32::MAX);
        self.inner.set_seq_prefix_breakpoints(
            seq_id,
            prompt_len,
            &prepared.admitted.prefix_breakpoints,
        );
        self.sync_active_scheduled_seqs();
        let contended = self.scheduler.has_live_turns();
        if contended {
            #[cfg(any(test, feature = "test-hooks"))]
            {
                self.contended_prepares += 1;
            }
        }
        let prefix_outcome = if prepared.fallback_cmd.is_some() {
            self.inner.prepare_cached_media_prefix(
                seq_id,
                &prepared.admitted.tokens,
                &owner_history,
                reuse_cache,
                prepared.admitted.params.cache_salt,
                prepared.block_size,
                contended,
            )
        } else if contended {
            self.inner
                .prepare_contended_prefix(
                    seq_id,
                    &prepared.admitted.tokens,
                    &owner_history,
                    reuse_cache,
                    prepared.admitted.params.cache_salt,
                    prepared.block_size,
                )
                .map(CachedMediaPrefixOutcome::Admission)
        } else {
            self.inner
                .prepare_scheduled_prefix(
                    seq_id,
                    &prepared.admitted.tokens,
                    &owner_history,
                    reuse_cache,
                    prepared.admitted.params.cache_salt,
                    prepared.block_size,
                )
                .map(CachedMediaPrefixOutcome::Admission)
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(hook) = self.after_prefix_prepare.as_mut() {
            hook();
        }
        drop(installed);
        drop(scope);
        #[cfg(any(test, feature = "test-hooks"))]
        let prefix_outcome = match self.prefix_failure.take() {
            Some(reason) => Err(Error::from_reason(reason)),
            None => prefix_outcome,
        };
        let prefix_admission = match prefix_outcome {
            Ok(CachedMediaPrefixOutcome::Admission(prefix)) => prefix,
            Ok(CachedMediaPrefixOutcome::FallbackExclusive) => {
                self.inner.scheduled_turn_closed(seq_id);
                self.inner.set_turn_cancel_flag(None);
                let newly_assigned = prepared.newly_assigned;
                self.cleanup_rejected_prepared(&mut prepared);
                if newly_assigned {
                    let _ = self.inner.release_scheduled_cache(seq_id);
                }
                let PreparedTurn {
                    response,
                    cancelled,
                    fallback_cmd,
                    ..
                } = *prepared;
                if let Some(fallback) = fallback_cmd {
                    let arrival = fallback.arrival;
                    let orig_cmd = fallback.into_chat_cmd(response, cancelled);
                    return AdmitPreparedOutcome::FallbackExclusive(Queued::new(
                        ModelCommand::from_chat(orig_cmd),
                        arrival,
                        true,
                    ));
                }
                response.send_error(
                    Error::from_reason(format!(
                        "{} cached-media prefix vanished without fallback command",
                        B::SCHEDULER_NAME
                    )),
                    cancelled.as_ref(),
                );
                return AdmitPreparedOutcome::Finished;
            }
            Err(error) => {
                self.inner.abort_paged_turn();
                self.inner.release_scheduled_recurrent_for(seq_id);
                self.inner.release_scheduled_speculation(seq_id);
                self.inner.scheduled_turn_closed(seq_id);
                self.inner.set_turn_cancel_flag(None);
                self.reconcile_ssd_kv_recovery();
                let oom = self.prefix_gpu_oom(&error);
                let error = match oom.clone() {
                    Some(reason) => Error::from_reason(reason),
                    None => match self.prefix_refused(seq_id, &mut prepared.resource_wait, false) {
                        Some(Err(failed)) => failed,
                        Some(Ok(())) => {
                            return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
                        }
                        None if self.inner.is_kv_capacity_error(&error)
                            && self.scheduler.has_live_turns() =>
                        {
                            return AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory);
                        }
                        None => error,
                    },
                };
                self.inner.clear_scheduled_media_spec(seq_id);
                self.owner_states.remove(&prepared.owner_id);
                self.owner_sequences.remove(&prepared.owner_id);
                prepared
                    .response
                    .send_error(error, prepared.cancelled.as_ref());
                if oom.is_some() {
                    self.recover_if_gpu_oom();
                }
                return AdmitPreparedOutcome::Finished;
            }
        };
        let PreparedTurn {
            admitted,
            extra_breaks: pinned_breaks,
            response,
            cancelled,
            owner_id,
            seq_id,
            reservation_blocks,
            block_size,
            reservation_state_bytes,
            requested_tokens,
            claim,
            enqueued_at,
            ttft,
            order,
            overtaken,
            fallback_cmd,
            pool_grow_baseline,
            ..
        } = *prepared;
        // Committed into `self.scheduler`: drop any retained raw-image fallback
        // payload immediately so image bytes are never held across decode.
        drop(fallback_cmd);
        let (prefix, restore) = match prefix_admission {
            ScheduledPrefixAdmission::Ready(prefix) => (prefix, None),
            ScheduledPrefixAdmission::Waiting {
                provisional,
                restore,
            } => (provisional, Some(restore)),
        };
        if prefix.suffix_len() == 0 {
            self.inner.abort_paged_turn();
            self.inner.clear_scheduled_media_spec(seq_id);
            self.inner.release_scheduled_recurrent_for(seq_id);
            self.inner.release_scheduled_speculation(seq_id);
            self.inner.scheduled_turn_closed(seq_id);
            self.inner.set_turn_cancel_flag(None);
            self.owner_states.remove(&owner_id);
            self.owner_sequences.remove(&owner_id);
            response.send_error(
                Error::from_reason(format!(
                    "{} scheduler produced an empty prefill suffix",
                    B::SCHEDULER_NAME
                )),
                cancelled.as_ref(),
            );
            return AdmitPreparedOutcome::Finished;
        }
        let materialized_blocks = self
            .inner
            .scheduler_materialized_blocks(seq_id)
            .saturating_add(restore.as_ref().map_or(0, B::restore_reserved_blocks));
        let is_streaming = response.sink().is_some();
        let generation_stream = Stream::generation();
        let report_perf = admitted.params.report_performance || admitted.params.perf_metrics;
        let mut profiler = DecodeProfiler::new_for_turn(
            self.inner
                .profiler_label(admitted.plan.is_delta, is_streaming),
            self.inner.family_name(),
            admitted.params.perf_metrics,
            report_perf,
        );
        profiler.set_prompt_tokens(
            self.inner
                .profiler_prefill_tokens(&prefix, admitted.tokens.len() as u32),
        );
        profiler.snapshot_memory_before();
        // On the ledger a request's TTFT runs from its arrival (Splash counts
        // from submission).
        let is_ledger = self.judge_policy() == JudgePolicy::Ledger;
        let generation_start = report_perf.then(|| {
            if is_ledger {
                enqueued_at
            } else {
                Instant::now()
            }
        });
        let clock_perf_metrics = report_perf;
        let prefix_match_source = prefix.prefix_match_source();
        let reuse_cache = admitted.plan.is_delta || admitted.params.reuse_cache;
        let extra_eos_ids = admitted.params.extra_eos_ids.clone();
        #[cfg(any(test, feature = "test-hooks"))]
        let lane_seed = TEST_LANE_SEED.with(|seed| seed.get()).map(|seed| {
            owner_id.bytes().fold(seed, |state, byte| {
                state.wrapping_mul(0x100_0000_01B3) ^ u64::from(byte)
            })
        });
        let prompt_parts = admitted.prompt_parts;
        if let Some(progress) = response.sink().and_then(|sink| sink.progress()) {
            progress.set_prompt_parts(prompt_parts.clone());
        }
        if let ScheduledReply::Stream(stream_tx) = &response {
            stream_tx.mark_scheduled_lane();
        }
        let payload = ScheduledTurn {
            owner_id,
            scheduled_speculation: matches!(
                admitted.plan.decoder,
                engine::plan::DecoderPlan::Speculative(_)
            )
            .then(|| {
                use rand::SeedableRng;
                #[cfg(any(test, feature = "test-hooks"))]
                if let Some(seed) = lane_seed {
                    return rand::rngs::StdRng::seed_from_u64(seed);
                }
                rand::rngs::StdRng::from_rng(&mut rand::rng())
            }),
            pending_token_emitted: false,
            tokenizer: admitted.tokenizer,
            eos_id: admitted.eos_id,
            config: admitted.config,
            params: admitted.params,
            thinking: admitted.thinking,
            prompt_tokens: admitted.tokens.clone(),
            prefix_breakpoints: admitted.prefix_breakpoints,
            prefix,
            is_delta: admitted.plan.is_delta,
            reuse_cache,
            response,
            generated_tokens: Vec::new(),
            finish_reason: String::from("length"),
            reasoning_tracker: engine::penalties::ReasoningTracker::from_setup(
                &admitted.thinking,
                &admitted.close,
            ),
            extra_eos_ids,
            generation_start,
            first_token_instant: None,
            generation_stream,
            profiler,
            emitter: is_streaming.then(|| -> Box<dyn StreamEmitter> {
                Box::new(engine::backend::ProgressEmitter(
                    self.inner.stream_emitter(),
                ))
            }),
            turn_token_observer: if self.scratch {
                None
            } else {
                self.inner.turn_token_observer()
            },
            stream_skip_special: self.inner.stream_skip_special_tokens(),
            decode_ids: Vec::new(),
            decode_prefix: String::new(),
            decode_prefix_index: 0,
            streamed_text_len: 0,
            last_is_reasoning: admitted.thinking.enabled,
            failure: None,
            vacated_stop: false,
            allocation_failed: false,
            preemption_replay: None,
            requested_tokens,
            claim,
            cell,
            draft_lane: None,
            turn_history_pin: admitted.turn_history_pin,
            clock: TurnClock::with_ttft(ttft, clock_perf_metrics)
                .with_pool_grow_baseline(pool_grow_baseline),
            prefix_match_source,
            prompt_parts,
            stream_stalled_since: None,
        };
        let prompt_len = admitted.tokens.len() as u32;
        let cached_prefix = payload.prefix.effective_cached_prefix_len() as u32;
        let mut extra_breaks =
            self.inner
                .extra_prefill_breaks_for(seq_id, prompt_len, cached_prefix);
        extra_breaks.extend(pinned_breaks);
        let break_plan =
            plan_prefill_breaks(&self.inner, seq_id, cached_prefix, prompt_len, extra_breaks);
        let turn_cancelled = Arc::clone(&cancelled);
        let draft_allowance = if payload.scheduled_speculation.is_some() {
            self.inner.scheduled_draft_allowance(&payload.params)
        } else {
            0
        };
        let passes = self.inner.prefill_runs_in_passes(seq_id);
        let mut turn = match TurnState::try_new_recover_payload(
            seq_id,
            admitted.tokens,
            payload.prefix.effective_cached_prefix_len() as u32,
            break_plan.breaks,
            Some(cancelled),
            payload,
        ) {
            Ok(mut turn) => {
                turn.prefill_passes = passes;
                turn
            }
            Err((error, payload)) => {
                let failed_owner_id = payload.owner_id.clone();
                self.inner.abort_paged_turn();
                self.inner.clear_scheduled_media_spec(seq_id);
                self.inner.release_scheduled_recurrent_for(seq_id);
                self.inner.release_scheduled_speculation(seq_id);
                self.inner.scheduled_turn_closed(seq_id);
                self.inner.set_turn_cancel_flag(None);
                self.owner_states.remove(&failed_owner_id);
                self.owner_sequences.remove(&failed_owner_id);
                payload
                    .response
                    .send_error(Error::from_reason(error), turn_cancelled.as_ref());
                return AdmitPreparedOutcome::Finished;
            }
        }
        .with_block_reservation(reservation_blocks, materialized_blocks, block_size)
        .with_recurrent_state_reservation(reservation_state_bytes)
        .with_scheduled_state_reservation(scheduled_state_bytes);
        turn.decode_draft_allowance = draft_allowance;
        turn.whole_prompt_prefill = break_plan.whole;
        turn.exact_prefill_breaks = break_plan.exact;
        turn.preemptible = turn_preemptible;
        repin_whole_prefills(&self.inner, self.scheduler.turns_mut());
        turn.submitted_order = order;
        turn.overtaken = overtaken;
        if ledger {
            self.admissions = self.admissions.saturating_add(1);
            turn.admission = self.admissions;
        }
        if let Some(restore) = restore {
            self.pending_restores.insert(seq_id, restore);
            if let Err(error) = self.scheduler.try_enqueue_turn(turn) {
                let (_, mut turn) = *error;
                self.pending_restores.remove(&seq_id);
                turn.payload.failure = Some(Error::from_reason(
                    "duplicate sequence while parking SSD restore",
                ));
                self.finish_completed(turn);
                return AdmitPreparedOutcome::Finished;
            }
            if let Err(error) = self.scheduler.park_waiting_for_ssd(seq_id) {
                self.pending_restores.remove(&seq_id);
                if let Some(mut turn) = self.scheduler.take_waiting(seq_id) {
                    turn.payload.failure = Some(Error::from_reason(error));
                    self.finish_completed(turn);
                }
            }
            AdmitPreparedOutcome::Finished
        } else {
            mark(reply_progress(&turn.payload.response), Waiting::Queued);
            AdmitPreparedOutcome::Admitted(Box::new(turn))
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn fail_preempted(&mut self, turn: TurnState<ScheduledTurn<B::PrefixState>>, error: String) {
        self.fail_preempted_impl(turn, error);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fail_preempted(
        &mut self,
        turn: TurnState<ScheduledTurn<B::PrefixState>>,
        error: String,
    ) {
        self.fail_preempted_impl(turn, error);
    }

    fn fail_preempted_impl(
        &mut self,
        mut turn: TurnState<ScheduledTurn<B::PrefixState>>,
        error: String,
    ) {
        turn.payload.failure = Some(Error::from_reason(error));
        self.finish_completed(turn);
    }

    #[cfg(not(feature = "test-hooks"))]
    fn enqueue_turn_or_reject(&mut self, turn: TurnState<ScheduledTurn<B::PrefixState>>) {
        self.enqueue_turn_or_reject_impl(turn);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn enqueue_turn_or_reject(&mut self, turn: TurnState<ScheduledTurn<B::PrefixState>>) {
        self.enqueue_turn_or_reject_impl(turn);
    }

    fn enqueue_turn_or_reject_impl(&mut self, turn: TurnState<ScheduledTurn<B::PrefixState>>) {
        if let Err(error_and_turn) = self.scheduler.try_enqueue_turn(turn) {
            let (error, mut turn) = *error_and_turn;
            tracing::error!("{} scheduler admission failed: {error}", B::SCHEDULER_NAME);
            turn.payload.failure = Some(Error::from_reason(error));
            self.finish_completed(turn);
        }
    }

    /// Cancelled requests end between steps (Splash `Engine::cancel`): the
    /// waiting ones, and on the ledger the suspended ones (not in flight,
    /// Splash `Engine::settle` ends them at once) and the running ones too,
    /// whose refused rows would otherwise keep their memory and their
    /// claim's takes until they ran again.
    #[cfg(not(feature = "test-hooks"))]
    fn reap_cancelled_waiters(&mut self) {
        self.reap_cancelled_waiters_impl();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reap_cancelled_waiters(&mut self) {
        self.reap_cancelled_waiters_impl();
    }

    fn reap_cancelled_waiters_impl(&mut self) {
        let (cancelled, held): (Vec<_>, Vec<_>) = std::mem::take(&mut self.held)
            .into_iter()
            .partition(|prepared| prepared.cancelled.load(Ordering::Relaxed));
        self.held = held.into();
        for mut prepared in cancelled {
            self.cleanup_rejected_prepared(&mut prepared);
            prepared.response.send_error(
                Error::from_reason(engine::session::CHAT_SESSION_CANCELLED),
                prepared.cancelled.as_ref(),
            );
        }
        let mut reaped = self.scheduler.take_cancelled_waiters();
        if self.judge_policy() == JudgePolicy::Ledger {
            let suspended: Vec<SeqId> = self
                .scheduler
                .turns()
                .filter(|turn| turn.status == TurnStatus::Preempted && is_cancelled(turn))
                .map(|turn| turn.seq_id)
                .collect();
            reaped.extend(
                suspended
                    .into_iter()
                    .filter_map(|seq_id| self.scheduler.take_waiting(seq_id)),
            );
        }
        for mut turn in reaped {
            if self.pending_restores.remove(&turn.seq_id).is_some() {
                self.restore_landed();
            }
            if !stop_vacates(&mut turn) {
                turn.payload.failure =
                    Some(Error::from_reason(engine::session::CHAT_SESSION_CANCELLED));
            }
            self.finish_completed(turn);
        }
        if self.judge_policy() != JudgePolicy::Ledger {
            return;
        }
        // A stopped running turn ends in its step: its prefill row vacates,
        // its decode row commits what it generated.
        let cancelled: Vec<SeqId> = self
            .scheduler
            .running()
            .iter()
            .filter(|turn| is_cancelled(turn) && !stopped_after_sampling(turn))
            .map(|turn| turn.seq_id)
            .collect();
        for seq_id in cancelled {
            if let Some(turn) = self.scheduler.take_running(seq_id) {
                self.fail_preempted(turn, engine::session::CHAT_SESSION_CANCELLED.to_string());
            }
        }
    }

    /// A cold-tier restore landed or was cancelled (Splash
    /// `collectLandings` signals progress): what waited for its memory may
    /// fit now.
    fn restore_landed(&self) {
        if self.judge_policy() == JudgePolicy::Ledger {
            self.memory_governor()
                .signal_progress(self.inner.memory_model());
        }
    }

    /// The parked restores, oldest arrival first: the landings of those
    /// whose data came in an earlier pass, then every other ticket's
    /// uploads, sharing the pass's upload budget, then the landings of those
    /// whose data is now in place; each landing only while the pass's
    /// prefix budget lasts.
    fn poll_restores(&mut self) {
        if self.pending_restores.is_empty() {
            return;
        }
        let arrivals: HashMap<SeqId, u64> = self
            .scheduler
            .turns()
            .map(|turn| (turn.seq_id, turn.arrival_order()))
            .collect();
        let mut seq_ids = self.pending_restores.keys().copied().collect::<Vec<_>>();
        seq_ids.sort_by_key(|seq_id| (arrivals.get(seq_id).copied().unwrap_or(0), *seq_id));
        let ready: Vec<SeqId> = seq_ids
            .iter()
            .copied()
            .filter(|seq_id| {
                self.pending_restores
                    .get(seq_id)
                    .is_some_and(B::scheduled_restore_lands)
            })
            .collect();
        self.land_restores(ready);
        let mut landings = Vec::new();
        for seq_id in seq_ids {
            if self
                .pending_restores
                .get(&seq_id)
                .is_none_or(B::scheduled_restore_lands)
            {
                continue;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            let reading = self
                .pending_restores
                .get(&seq_id)
                .is_some_and(|restore| !B::scheduled_restore_lands(restore));
            let started = self.prefix_clock();
            let Some(turn) = self.scheduler.waiting_turn_mut(seq_id) else {
                self.pending_restores.remove(&seq_id);
                let _ = self.inner.release_scheduled_cache(seq_id);
                continue;
            };
            let outcome = {
                let Some(restore) = self.pending_restores.get_mut(&seq_id) else {
                    continue;
                };
                let effective_tokens = turn
                    .payload
                    .preemption_replay
                    .as_ref()
                    .map_or(turn.payload.prompt_tokens.as_slice(), |replay| {
                        replay.tokens.as_slice()
                    });
                self.inner.poll_scheduled_restore(
                    seq_id,
                    restore,
                    &mut self.restore_uploads,
                    effective_tokens,
                    self.owner_states
                        .get(&turn.payload.owner_id)
                        .map(B::owner_tokens)
                        .unwrap_or_default(),
                    turn.payload.preemption_replay.is_some(),
                )
            };
            #[cfg(any(test, feature = "test-hooks"))]
            if reading && let Some(hook) = self.after_restore_poll.as_mut() {
                hook();
            }
            self.charge_prefix(started);
            match outcome {
                Ok(None) => {
                    if self
                        .pending_restores
                        .get(&seq_id)
                        .is_some_and(B::scheduled_restore_lands)
                    {
                        landings.push(seq_id);
                    }
                }
                Ok(Some(restored)) => self.wake_restored(seq_id, restored),
                Err(error) => self.fail_parked(seq_id, error),
            }
        }
        self.land_restores(landings);
    }

    /// Lands `seq_ids` in order, each in its turn's context, while the
    /// pass's prefix budget lasts; a refused one waits for its retry.
    fn land_restores(&mut self, seq_ids: Vec<SeqId>) {
        for seq_id in seq_ids {
            if !self.prefix_unit_allowed() {
                break;
            }
            if !self.landing_retry_ready(seq_id) {
                continue;
            }
            let Some(mut restore) = self.pending_restores.remove(&seq_id) else {
                continue;
            };
            let started = self.prefix_clock();
            self.sync_active_scheduled_seqs();
            let landed = self.land_parked_restore(seq_id, |inner, prompt, history, replay| {
                inner.land_scheduled_restore(seq_id, &mut restore, prompt, history, replay)
            });
            #[cfg(any(test, feature = "test-hooks"))]
            if let Some(hook) = self.after_restore_landing.as_mut() {
                hook();
            }
            match landed {
                Ok(None) => {
                    self.pending_restores.insert(seq_id, restore);
                }
                Ok(Some(restored)) => {
                    drop(restore);
                    if let Some(turn) = self.scheduler.waiting_turn_mut(seq_id) {
                        turn.resource_wait = ResourceWait::default();
                    }
                    self.wake_restored(seq_id, restored);
                }
                Err(error) => match self.landing_failed(seq_id, error) {
                    None => {
                        self.pending_restores.insert(seq_id, restore);
                    }
                    Some((error, gpu_oom)) => {
                        drop(restore);
                        self.fail_parked(seq_id, error);
                        if gpu_oom {
                            self.recover_if_gpu_oom();
                        }
                    }
                },
            }
            self.charge_prefix(started);
        }
    }

    /// A parked turn whose restore landed joins the next plan.
    fn wake_restored(&mut self, seq_id: SeqId, restored: ScheduledRestoreResult<B::PrefixState>) {
        self.pending_restores.remove(&seq_id);
        self.restore_landed();
        let Some(turn) = self.scheduler.waiting_turn_mut(seq_id) else {
            let _ = self.inner.release_scheduled_cache(seq_id);
            return;
        };
        mark(reply_progress(&turn.payload.response), Waiting::Queued);
        turn.num_computed_tokens = restored.prefix.effective_cached_prefix_len() as u32;
        turn.block_materialized_blocks = restored.materialized_blocks;
        if let Some(replay) = turn.payload.preemption_replay.as_mut() {
            replay.cached_prefix = turn.num_computed_tokens;
        } else {
            turn.payload.prefix_match_source = restored.prefix.prefix_match_source();
        }
        turn.payload.prefix = restored.prefix;
        turn.payload
            .profiler
            .set_prompt_tokens(restored.profiler_prefill_tokens);
        let plan = plan_prefill_breaks(
            &self.inner,
            seq_id,
            turn.num_computed_tokens,
            turn.prompt_tokens,
            restored.extra_prefill_breaks,
        );
        turn.pinned_prefill_breaks = plan.breaks;
        turn.whole_prompt_prefill = plan.whole;
        turn.exact_prefill_breaks = plan.exact;
        if let Err(error) =
            self.scheduler
                .wake_from_ssd(seq_id, restored.bytes_restored, restored.wait)
        {
            tracing::error!(
                "{} failed to wake SSD restore {seq_id}: {error}",
                B::SCHEDULER_NAME
            );
        } else {
            repin_whole_prefills(&self.inner, self.scheduler.turns_mut());
        }
    }

    /// A parked turn whose restore failed ends with `error`.
    #[cfg(not(feature = "test-hooks"))]
    fn fail_parked(&mut self, seq_id: SeqId, error: Error) {
        self.fail_parked_impl(seq_id, error);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fail_parked(&mut self, seq_id: SeqId, error: Error) {
        self.fail_parked_impl(seq_id, error);
    }

    fn fail_parked_impl(&mut self, seq_id: SeqId, error: Error) {
        self.pending_restores.remove(&seq_id);
        if let Some(mut turn) = self.scheduler.take_waiting(seq_id) {
            turn.payload.failure = Some(error);
            self.finish_completed(turn);
        } else {
            let _ = self.inner.release_scheduled_cache(seq_id);
        }
    }

    /// A landing that failed: one refused memory stays parked (`None`),
    /// landed, and is tried again under its resource wait as a refused
    /// start; anything else ends the turn with the error returned, a GPU
    /// OOM (`true`) restarting the model after it.
    #[cfg(not(feature = "test-hooks"))]
    fn landing_failed(&mut self, seq_id: SeqId, error: Error) -> Option<(Error, bool)> {
        self.landing_failed_impl(seq_id, error)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn landing_failed(&mut self, seq_id: SeqId, error: Error) -> Option<(Error, bool)> {
        self.landing_failed_impl(seq_id, error)
    }

    fn landing_failed_impl(&mut self, seq_id: SeqId, error: Error) -> Option<(Error, bool)> {
        if let Some(oom) = self.prefix_gpu_oom(&error) {
            return Some((Error::from_reason(oom), true));
        }
        let mut wait = match self.scheduler.waiting_turn_mut(seq_id) {
            Some(turn) => std::mem::take(&mut turn.resource_wait),
            None => ResourceWait::default(),
        };
        let refused = self.prefix_refused(seq_id, &mut wait, true);
        if let Some(turn) = self.scheduler.waiting_turn_mut(seq_id) {
            turn.resource_wait = wait;
        }
        match refused {
            Some(Ok(())) => None,
            Some(Err(failed)) => Some((failed, false)),
            None => Some((error, false)),
        }
    }

    /// A refused landing is tried again once its wait reached its retry.
    #[cfg(not(feature = "test-hooks"))]
    fn landing_retry_ready(&self, seq_id: SeqId) -> bool {
        self.landing_retry_ready_impl(seq_id)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn landing_retry_ready(&self, seq_id: SeqId) -> bool {
        self.landing_retry_ready_impl(seq_id)
    }

    fn landing_retry_ready_impl(&self, seq_id: SeqId) -> bool {
        if self.judge_policy() != JudgePolicy::Ledger {
            return true;
        }
        let governor = self.memory_governor();
        let (now, epoch) = (governor.now(), governor.epoch(self.inner.memory_model()));
        self.scheduler
            .turns()
            .find(|turn| turn.seq_id == seq_id)
            .is_some_and(|turn| retry_ready(&turn.resource_wait, now, epoch))
    }

    /// Runs `land` for the parked turn `seq_id` in the turn's own context,
    /// as its admission set it before its prepare (other starts replaced
    /// it since): its sequence active first, since a prime writes the
    /// active sequence's GDN cells, then its owner state, cache owner,
    /// cancel flag, claim scope, generation suffix and prepare progress.
    #[cfg(not(feature = "test-hooks"))]
    fn land_parked_restore<R>(
        &mut self,
        seq_id: SeqId,
        land: impl FnOnce(&mut B, &[u32], &[u32], bool) -> Result<R>,
    ) -> Result<R> {
        self.land_parked_restore_impl(seq_id, land)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn land_parked_restore<R>(
        &mut self,
        seq_id: SeqId,
        land: impl FnOnce(&mut B, &[u32], &[u32], bool) -> Result<R>,
    ) -> Result<R> {
        self.land_parked_restore_impl(seq_id, land)
    }

    fn land_parked_restore_impl<R>(
        &mut self,
        seq_id: SeqId,
        land: impl FnOnce(&mut B, &[u32], &[u32], bool) -> Result<R>,
    ) -> Result<R> {
        self.inner.activate_paged_seq(seq_id)?;
        let Self {
            scheduler,
            inner,
            owner_states,
            ..
        } = self;
        let turn = scheduler.waiting_turn_mut(seq_id).ok_or_else(|| {
            Error::from_reason(format!(
                "{} cannot land the restore of unknown sequence {seq_id}",
                B::SCHEDULER_NAME
            ))
        })?;
        let owner_state = owner_states
            .entry(turn.payload.owner_id.clone())
            .or_default();
        inner.install_owner_state(seq_id, owner_state);
        inner.set_cache_owner_id(
            &turn.payload.params.cache_owner_id,
            turn.payload.params.cache_root_owner_id.as_deref(),
        );
        inner.set_turn_cancel_flag(turn.cancelled.clone());
        let scope = turn
            .payload
            .claim
            .as_ref()
            .map(|claim| Scope::enter_lane(claim.claim()));
        inner.set_generation_suffix(
            turn.payload
                .tokenizer
                .generation_suffix(&turn.payload.config)
                .ok()
                .flatten(),
        );
        let progress = reply_progress(&turn.payload.response).cloned();
        mark(progress.as_ref(), Waiting::Prepare);
        let installed = engine::progress::install_prepare_progress(progress);
        let history = owner_states
            .get(&turn.payload.owner_id)
            .map(B::owner_tokens)
            .unwrap_or_default();
        let effective_tokens = turn
            .payload
            .preemption_replay
            .as_ref()
            .map_or(turn.payload.prompt_tokens.as_slice(), |replay| {
                replay.tokens.as_slice()
            });
        let landed = land(
            inner,
            effective_tokens,
            history,
            turn.payload.preemption_replay.is_some(),
        );
        drop(installed);
        drop(scope);
        landed
    }

    /// The pass's clock for a prefix unit: read only while a turn runs,
    /// since no budget binds a pass with none.
    fn prefix_clock(&self) -> Option<f64> {
        (self.scheduler.running_len() > 0).then(|| self.memory_governor().now())
    }

    fn charge_prefix(&mut self, started: Option<f64>) {
        if let Some(started) = started {
            self.prefix_spent_ms += ((self.memory_governor().now() - started) * 1000.0).max(0.0);
        }
    }

    /// Beside a running turn a pass starts a prefix unit only
    /// while its prefix work is below [`PREFIX_PASS_MS`].
    fn prefix_unit_allowed(&self) -> bool {
        self.scheduler.running_len() == 0 || self.prefix_spent_ms < PREFIX_PASS_MS
    }

    /// Release both halves of a hybrid victim. Full-attention blocks remain
    /// reusable through their verified hashes; request-local GDN arrays are
    /// deliberately dropped because they cannot be rewound. Resume enters
    /// through `prime_prefix_state`, whose right-to-left checkpoint/sidecar
    /// lookup reconstructs the deepest GDN boundary that agrees with K/V.
    #[cfg(not(feature = "test-hooks"))]
    fn handle_preempted(&mut self, preempted: PreemptedTurn<ScheduledTurn<B::PrefixState>>) {
        self.handle_preempted_impl(preempted);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn handle_preempted(&mut self, preempted: PreemptedTurn<ScheduledTurn<B::PrefixState>>) {
        self.handle_preempted_impl(preempted);
    }

    fn handle_preempted_impl(&mut self, preempted: PreemptedTurn<ScheduledTurn<B::PrefixState>>) {
        let PreemptedTurn { mut turn, blocked } = preempted;
        let held_blocks = turn.block_materialized_blocks;
        let prefix_tokens = turn.num_computed_tokens;
        let prompt_tokens = turn.payload.prompt_tokens.clone();
        let replay = match install_preemption_replay(
            &mut turn,
            &prompt_tokens,
            self.inner.scheduler_prefill_slice_tokens(),
        ) {
            Ok(replay) => {
                let plan = plan_prefill_breaks(
                    &self.inner,
                    turn.seq_id,
                    0,
                    turn.prompt_tokens,
                    Vec::new(),
                );
                turn.pinned_prefill_breaks = plan.breaks;
                turn.whole_prompt_prefill = plan.whole;
                turn.exact_prefill_breaks = plan.exact;
                replay
            }
            Err(error) => {
                self.fail_preempted(turn, error);
                return;
            }
        };
        let bytes_per_block = match self.inner.scheduler_cache_snapshot() {
            Ok(Some(snapshot)) => snapshot.bytes_per_block,
            Ok(None) => 1,
            Err(error) => {
                self.fail_preempted(turn, error.reason.clone());
                return;
            }
        };
        let mut mode =
            self.scheduler
                .preemption_mode(prefix_tokens, turn.block_size, bytes_per_block);
        if mode == PreemptionMode::Ssd && !self.inner.scheduler_has_cold_tier() {
            mode = PreemptionMode::Recompute;
        }
        let original_prompt_tokens = u32::try_from(prompt_tokens.len()).unwrap_or(u32::MAX);
        let lifecycle = self.inner.preempt_scheduled_cache_with_prompt(
            turn.seq_id,
            original_prompt_tokens,
            turn.payload.params.cache_salt,
            mode,
        );
        self.inner.release_scheduled_recurrent_for(turn.seq_id);
        self.inner.release_scheduled_speculation(turn.seq_id);
        if let Err(error) = lifecycle {
            let _ = self.inner.release_scheduled_cache(turn.seq_id);
            self.fail_preempted(turn, error.reason.clone());
            return;
        }
        if self.inner.scheduler_books_on_demand() && !self.inner.reclaims_in_order() {
            self.book_resume(
                &mut turn,
                replay.tokens.len() as u32,
                blocked,
                held_blocks,
                !replay.suppress_sample,
            );
        }
        turn.payload.preemption_replay = Some(replay);
        self.scheduler.record_preemption_mode(mode);
        self.scheduler.prepend_preempted(turn);
    }

    /// A victim that blocked resumes only into room for its replayed history
    /// plus the step it was preempted at (the pending token and its draft
    /// rows); a victim preempted in prefill resumes into its prompt.
    /// Booking less re-admits it into the same shortage, so it replays
    /// and blocks again every step. A victim that did not block resumes to
    /// the blocks it held (`held_blocks`, read before replay zeroes them).
    /// A speculative victim's replay rebuilds draft state for its whole
    /// history, so it is charged what a running turn holds at its booked
    /// rows, never less than its admission charge. Pricing hidden rows for
    /// the whole history instead makes a lone victim reject a resume whose
    /// rows still fit the max pool.
    fn book_resume(
        &self,
        turn: &mut TurnState<ScheduledTurn<B::PrefixState>>,
        history_tokens: u32,
        blocked: bool,
        held_blocks: u32,
        prefill_replay: bool,
    ) {
        turn.block_reservation_total = if blocked {
            resume_booking_blocks(
                turn.block_reservation_total,
                history_tokens,
                turn.decode_draft_allowance,
                turn.payload.requested_tokens,
                turn.block_size.max(1),
                prefill_replay,
            )
        } else {
            turn.block_reservation_total.max(held_blocks)
        };
        if turn.payload.scheduled_speculation.is_some() {
            let tokens = turn.payload.requested_tokens.min(
                turn.block_reservation_total
                    .saturating_mul(turn.block_size.max(1)),
            );
            turn.recurrent_state_bytes = turn.recurrent_state_bytes.max(
                self.inner
                    .recurrent_state_bytes()
                    .saturating_add(self.inner.scheduled_draft_state_held_bytes(tokens)),
            );
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn try_resume_preempted(&mut self) {
        self.try_resume_preempted_impl();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn try_resume_preempted(&mut self) {
        self.try_resume_preempted_impl();
    }

    fn try_resume_preempted_impl(&mut self) {
        let ledger = self.judge_policy() == JudgePolicy::Ledger;
        let Some(mut turn) = self.scheduler.take_preempted() else {
            if ledger {
                self.memory_governor().end_drain(self.inner.memory_model());
            }
            return;
        };
        if turn
            .cancelled
            .as_ref()
            .is_some_and(|cancelled| cancelled.load(Ordering::Relaxed))
        {
            if stop_vacates(&mut turn) {
                self.finish_completed(turn);
            } else {
                self.fail_preempted(turn, engine::session::CHAT_SESSION_CANCELLED.to_string());
            }
            return;
        }
        let mut cache_snapshot = match self.inner.scheduler_cache_snapshot() {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.fail_preempted(turn, error.reason.clone());
                return;
            }
        };
        if self.inner.supports_scheduled_ssd_kv()
            && !self.inner.has_active_ssd_kv()
            && turn.preemptible
        {
            let replay_len = turn
                .payload
                .preemption_replay
                .as_ref()
                .map_or(turn.num_tokens as usize, |replay| replay.tokens.len());
            let explicit_max_new = turn.payload.config.explicit_max_new_tokens().map(|limit| {
                let emitted =
                    i32::try_from(turn.payload.generated_tokens.len()).unwrap_or(i32::MAX);
                limit.saturating_sub(emitted).max(0)
            });
            let replay_blocks = u32::try_from(replay_len.div_ceil(turn.block_size.max(1) as usize))
                .unwrap_or(u32::MAX);
            let pool_state_bytes = if ledger {
                0
            } else {
                turn.recurrent_state_bytes
            };
            let exceeds_ceiling = cache_snapshot.as_ref().is_some_and(|snapshot| {
                exceeds_max_pool_ceiling(
                    snapshot,
                    turn.block_reservation_total.max(replay_blocks),
                    pool_state_bytes,
                )
            });
            let needs_ssd_now = exceeds_ceiling
                || self.inner.turn_requires_exclusive_ssd_kv(
                    turn.seq_id,
                    u32::try_from(replay_len).unwrap_or(u32::MAX),
                    explicit_max_new,
                );
            if needs_ssd_now {
                if self.scheduler.has_non_preemptible_live_turn() {
                    self.scheduler.prepend_preempted(turn);
                    return;
                }
                let promo = self.inner.prepare_scheduled_ssd_kv_for_turn(
                    turn.seq_id,
                    replay_len,
                    explicit_max_new,
                    exceeds_ceiling,
                );
                self.reconcile_ssd_kv_recovery();
                match promo {
                    Ok(ScheduledSsdKvPromotion::Active) => {
                        if self.scheduler.waiting_len() + self.scheduler.running_len()
                            >= self.effective_max_num_seqs()
                        {
                            self.scheduler.prepend_preempted(turn);
                            return;
                        }
                        cache_snapshot = match self.inner.scheduler_cache_snapshot() {
                            Ok(snapshot) => snapshot,
                            Err(error) => {
                                self.fail_preempted(turn, error.reason.clone());
                                return;
                            }
                        };
                    }
                    Ok(ScheduledSsdKvPromotion::Defer) => {
                        self.scheduler.prepend_preempted(turn);
                        return;
                    }
                    Ok(ScheduledSsdKvPromotion::NotNeeded) => {}
                    Err(error) => {
                        self.fail_preempted(turn, error.reason.clone());
                        return;
                    }
                }
            }
        }
        let mut cell = None;
        if ledger {
            match self.resume_cell(&mut turn) {
                Admitted::Granted(reservation) => cell = reservation,
                Admitted::Wait => {
                    self.scheduler.prepend_preempted(turn);
                    return;
                }
                Admitted::Fail(error) => {
                    self.fail_preempted(turn, error.reason.clone());
                    return;
                }
            }
        } else if !self.ensure_recurrent_slot(turn.seq_id) {
            self.scheduler.prepend_preempted(turn);
            return;
        }
        if !ledger && let Some(snapshot) = cache_snapshot {
            let materialized = self.inner.scheduler_materialized_blocks(turn.seq_id);
            let charge = if materialized > 0 {
                turn.block_reservation_total.saturating_sub(materialized)
            } else {
                turn.block_reservation_total
            };
            let state_candidate_bytes = self.inner.scheduled_state_candidate_bytes(
                turn.seq_id,
                turn.payload.requested_tokens,
                turn.payload.scheduled_speculation.is_some(),
            );
            let may_wait = if self.inner.scheduler_books_on_demand() {
                self.scheduler.resume_may_wait(&turn)
            } else {
                self.scheduler.has_live_turns()
            };
            let reserved = self.try_reserve_with_policy(
                turn.seq_id,
                charge,
                turn.recurrent_state_bytes,
                state_candidate_bytes,
                snapshot,
                may_wait,
                B::release_scheduled_cache,
            );
            match reserved {
                Ok(MemoryReserveOutcome::Admitted) => {
                    turn.scheduled_state_bytes = state_candidate_bytes
                        .saturating_add(self.inner.scheduled_state_held_bytes(turn.seq_id));
                }
                Ok(MemoryReserveOutcome::Defer | MemoryReserveOutcome::FallbackExclusive) => {
                    self.scheduler.prepend_preempted(turn);
                    return;
                }
                Ok(MemoryReserveOutcome::Reject { total_blocks }) => {
                    let reservation_blocks = turn.block_reservation_total;
                    self.fail_preempted(
                        turn,
                        Self::context_length_exceeded(reservation_blocks, total_blocks)
                            .reason
                            .clone(),
                    );
                    return;
                }
                Err(error) => {
                    self.fail_preempted(turn, error.reason.clone());
                    return;
                }
            }
        }
        let Some(replay) = turn.payload.preemption_replay.as_ref() else {
            self.fail_preempted(
                turn,
                format!(
                    "{} preempted turn is missing replay state",
                    B::SCHEDULER_NAME
                ),
            );
            return;
        };
        let replay_tokens = replay.tokens.clone();
        let target = replay_tokens.len() as u32;
        let owner_state = self
            .owner_states
            .entry(turn.payload.owner_id.clone())
            .or_default();
        self.inner.install_owner_state(turn.seq_id, owner_state);
        self.inner.set_cache_owner_id(
            &turn.payload.params.cache_owner_id,
            turn.payload.params.cache_root_owner_id.as_deref(),
        );
        if let Err(error) = self.inner.activate_scheduled_recurrent(turn.seq_id) {
            self.fail_preempted(turn, error.reason.clone());
            return;
        }
        let scope = turn
            .payload
            .claim
            .as_ref()
            .map(|claim| Scope::enter_lane(claim.claim()));
        self.inner.set_generation_suffix(
            turn.payload
                .tokenizer
                .generation_suffix(&turn.payload.config)
                .ok()
                .flatten(),
        );
        let progress = reply_progress(&turn.payload.response).cloned();
        mark(progress.as_ref(), Waiting::Prepare);
        let installed = engine::progress::install_prepare_progress(progress.clone());
        self.inner.set_seq_prefix_breakpoints(
            turn.seq_id,
            target,
            &turn.payload.prefix_breakpoints,
        );
        if turn.payload.reuse_cache
            && !self.scratch
            && let Some(breaks) = self.shared_coalesce_breaks.get(&turn.seq_id)
        {
            let active: Vec<u32> = breaks
                .keys()
                .copied()
                .filter(|&boundary| boundary < target)
                .collect();
            for boundary in active {
                let _ = self
                    .inner
                    .register_shared_prefill_break(turn.seq_id, boundary);
            }
        }
        self.sync_active_scheduled_seqs();
        let prefix_admission = self.inner.prepare_preemption_prefix(
            turn.seq_id,
            &replay_tokens,
            self.owner_states
                .get(&turn.payload.owner_id)
                .map(B::owner_tokens)
                .unwrap_or_default(),
            turn.payload.reuse_cache && !self.scratch,
            turn.payload.params.cache_salt,
            turn.block_size,
        );
        drop(installed);
        mark(progress.as_ref(), Waiting::Queued);
        #[cfg(any(test, feature = "test-hooks"))]
        let prefix_admission = match self.prefix_failure.take() {
            Some(reason) => Err(Error::from_reason(reason)),
            None => prefix_admission,
        };
        let prefix_admission = match prefix_admission {
            Ok(prefix) => prefix,
            Err(error) => {
                drop(scope);
                let _ = self.inner.release_scheduled_cache(turn.seq_id);
                self.inner.release_scheduled_recurrent_for(turn.seq_id);
                self.inner.release_scheduled_speculation(turn.seq_id);
                self.reconcile_ssd_kv_recovery();
                if let Some(oom) = self.prefix_gpu_oom(&error) {
                    self.fail_preempted(turn, oom);
                    self.recover_if_gpu_oom();
                    return;
                }
                let seq_id = turn.seq_id;
                match self.prefix_refused(seq_id, &mut turn.resource_wait, true) {
                    Some(Err(failed)) => self.fail_preempted(turn, failed.reason.clone()),
                    Some(Ok(())) => self.scheduler.prepend_preempted(turn),
                    None if self.inner.is_kv_capacity_error(&error) => {
                        self.scheduler.prepend_preempted(turn);
                    }
                    None => self.fail_preempted(turn, error.reason.clone()),
                }
                return;
            }
        };
        drop(scope);
        let (prefix, restore) = match prefix_admission {
            ScheduledPrefixAdmission::Ready(prefix) => (prefix, None),
            ScheduledPrefixAdmission::Waiting {
                provisional,
                restore,
            } => (provisional, Some(restore)),
        };
        if ledger {
            let refused = match self.claim_resume_target(&mut turn, &replay_tokens) {
                Admitted::Granted(_) => None,
                Admitted::Wait => Some(None),
                Admitted::Fail(error) => Some(Some(error)),
            };
            if let Some(failure) = refused {
                let _ = self.inner.release_scheduled_cache(turn.seq_id);
                self.inner.release_scheduled_recurrent_for(turn.seq_id);
                self.inner.release_scheduled_speculation(turn.seq_id);
                match failure {
                    Some(error) => self.fail_preempted(turn, error.reason.clone()),
                    None => self.scheduler.prepend_preempted(turn),
                }
                return;
            }
            let governor = self.memory_governor();
            governor.lane_resumed(self.inner.memory_model());
            turn.resume_target = 0;
            turn.payload.cell = cell;
            turn.payload.draft_lane = None;
            self.admissions = self.admissions.saturating_add(1);
            turn.admission = self.admissions;
        }
        let materialized_blocks = self
            .inner
            .scheduler_materialized_blocks(turn.seq_id)
            .saturating_add(restore.as_ref().map_or(0, B::restore_reserved_blocks));
        turn.num_computed_tokens = prefix.effective_cached_prefix_len() as u32;
        turn.block_materialized_blocks = materialized_blocks;
        let extra_breaks =
            self.inner
                .extra_prefill_breaks_for(turn.seq_id, target, turn.num_computed_tokens);
        let plan = plan_prefill_breaks(
            &self.inner,
            turn.seq_id,
            turn.num_computed_tokens,
            target,
            extra_breaks,
        );
        turn.pinned_prefill_breaks = plan.breaks;
        turn.whole_prompt_prefill = plan.whole;
        turn.exact_prefill_breaks = plan.exact;
        let Some(replay) = turn.payload.preemption_replay.as_mut() else {
            self.fail_preempted(
                turn,
                format!(
                    "{} preempted turn lost replay state after prefix restore",
                    B::SCHEDULER_NAME
                ),
            );
            return;
        };
        replay.cached_prefix = turn.num_computed_tokens;
        turn.payload.prefix = prefix;
        if let Some(restore) = restore {
            let seq_id = turn.seq_id;
            self.pending_restores.insert(seq_id, restore);
            self.scheduler.ready_preempted(turn, true);
        } else {
            self.scheduler.ready_preempted(turn, false);
        }
        repin_whole_prefills(&self.inner, self.scheduler.turns_mut());
    }

    /// A step's refusals are its own: one left by a reservation outside the
    /// step (admission, a prefix prepare) must not reach its reclaim.
    fn begin_scheduled_step(&mut self) {
        if let Some(adapter) = self.inner.paged_adapter() {
            adapter.clear_refusals();
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn finish_completed(&mut self, turn: TurnState<ScheduledTurn<B::PrefixState>>) {
        let _ = self.finish_completed_impl(turn);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn finish_completed(&mut self, turn: TurnState<ScheduledTurn<B::PrefixState>>) {
        let _ = self.finish_completed_impl(turn);
    }

    fn finish_completed_impl(
        &mut self,
        turn: TurnState<ScheduledTurn<B::PrefixState>>,
    ) -> Vec<SeqId> {
        self.finish_completed_body(turn);
        self.take_and_reconcile_ssd_kv_recovery()
    }

    fn finish_completed_body(&mut self, mut turn: TurnState<ScheduledTurn<B::PrefixState>>) {
        // What the turn's end publishes is its request's.
        let claim = turn.payload.claim.take();
        let _request = claim.as_ref().map(|claim| Scope::enter(claim.claim()));
        // Every arm below ends the turn, the error returns included.
        self.shared_coalesce_breaks.remove(&turn.seq_id);
        self.inner.clear_scheduled_media_spec(turn.seq_id);
        self.inner.scheduled_turn_closed(turn.seq_id);
        promote_lone_whole_prefill(
            &self.inner,
            &self.shared_coalesce_breaks,
            self.scheduler.turns_mut(),
        );
        // Splash `Engine::release`: a lane, or a suspended request, gives its
        // memory back and the waits retry; only a lane ends the failure.
        if self.inner.reclaims_in_order() {
            let model = self.inner.memory_model();
            if turn.status == TurnStatus::Preempted {
                self.memory_governor().signal_progress(model);
            } else {
                self.memory_governor().lane_released(model);
            }
        }
        let Some(cancelled) = turn.cancelled.take() else {
            let owner_id = turn.payload.owner_id.clone();
            self.inner.abort_paged_turn();
            self.inner.release_scheduled_recurrent_for(turn.seq_id);
            self.inner.release_scheduled_speculation(turn.seq_id);
            self.inner.set_turn_cancel_flag(None);
            self.owner_states.remove(&owner_id);
            self.owner_sequences.remove(&owner_id);
            turn.payload.response.send_error(
                Error::from_reason(format!(
                    "{} scheduled turn lost its cancellation state",
                    B::SCHEDULER_NAME
                )),
                &AtomicBool::new(false),
            );
            return;
        };
        let vacated = turn.payload.vacated_stop;
        if vacated {
            // Splash `vacateLane` → `finish(Stop)`: the stop completes on what
            // the turn generated and takes no lane back. Activating here
            // would claim a recurrent unit that peers may hold and fail the
            // turn; `abort_paged_turn` would tear down the active peer.
            let _ = self.inner.release_scheduled_cache(turn.seq_id);
            if let Some(error) = turn.payload.failure.take() {
                self.inner.set_turn_cancel_flag(None);
                turn.payload.response.send_error(error, cancelled.as_ref());
                return;
            }
        } else {
            if let Some(owner_state) = self.owner_states.get(&turn.payload.owner_id) {
                self.inner.install_owner_state(turn.seq_id, owner_state);
            }
            if let Err(error) = self.inner.activate_paged_seq(turn.seq_id) {
                let _ = self.inner.release_scheduled_cache(turn.seq_id);
                self.inner.release_scheduled_recurrent_for(turn.seq_id);
                self.inner.release_scheduled_speculation(turn.seq_id);
                self.inner.set_turn_cancel_flag(None);
                self.owner_states.remove(&turn.payload.owner_id);
                self.owner_sequences.remove(&turn.payload.owner_id);
                let error = turn.payload.failure.take().unwrap_or(error);
                turn.payload.response.send_error(error, cancelled.as_ref());
                return;
            }
            if let Some(error) = turn.payload.failure.take() {
                self.inner.abort_paged_turn();
                self.inner.release_scheduled_recurrent_for(turn.seq_id);
                self.inner.release_scheduled_speculation(turn.seq_id);
                self.inner.set_turn_cancel_flag(None);
                self.owner_states.remove(&turn.payload.owner_id);
                self.owner_sequences.remove(&turn.payload.owner_id);
                turn.payload.response.send_error(error, cancelled.as_ref());
                return;
            }
        }
        let report_perf =
            turn.payload.params.report_performance || turn.payload.params.perf_metrics;
        let (ttft_parts_ms, decode_gap_causes) = turn.payload.clock.perf_snapshot();
        let pool_grow = if report_perf {
            self.inner
                .pool_grow_totals()
                .and_then(|totals| turn.payload.clock.pool_grow_delta(totals))
        } else {
            None
        };
        let sink = turn.payload.response.sink();
        let finish = if vacated {
            engine::paged_turn::emit_paged_turn_result::<B>
        } else {
            engine::paged_turn::finish_paged_turn::<B>
        };
        let outcome = finish(
            &mut self.inner,
            engine::paged_turn::FinishPagedTurnArgs {
                tokenizer: &turn.payload.tokenizer,
                params: &turn.payload.params,
                config: &turn.payload.config,
                thinking: turn.payload.thinking,
                is_delta: turn.payload.is_delta,
                reuse_cache: turn.payload.reuse_cache,
                prompt_tokens: &turn.payload.prompt_tokens,
                effective_cached_prefix_len: turn.payload.prefix.effective_cached_prefix_len(),
                suffix_len: turn.payload.prefix.suffix_len(),
                generated_tokens: &turn.payload.generated_tokens,
                finish_reason: std::mem::take(&mut turn.payload.finish_reason),
                retain_final_length_token: false,
                generation_start: turn.payload.generation_start,
                first_token_instant: turn.payload.first_token_instant,
                reasoning: turn.payload.reasoning_tracker.outcome(),
                profiler: &turn.payload.profiler,
                stream_skip_special: turn.payload.stream_skip_special,
                streamed_text_len: turn.payload.streamed_text_len,
                last_is_reasoning: turn.payload.last_is_reasoning,
                sink,
                emitter: turn.payload.emitter.take(),
                turn_history_pin: crate::tokenizer::turn_history::TurnHistoryPin::from_option(
                    turn.payload.turn_history_pin.as_ref(),
                ),
                ttft_parts_ms,
                decode_gap_causes,
                pool_grow,
                prefix_match_source: turn.payload.prefix_match_source,
            },
        );
        self.inner.release_scheduled_speculation(turn.seq_id);
        let parked = if outcome.is_ok() && turn.payload.reuse_cache && !vacated {
            self.owner_states.insert(
                turn.payload.owner_id.clone(),
                self.inner.capture_owner_state(turn.seq_id),
            );
            self.inner.park_active_scheduled_recurrent()
        } else {
            self.inner.release_scheduled_recurrent_for(turn.seq_id);
            self.inner.release_scheduled_speculation(turn.seq_id);
            Ok(())
        };
        self.inner.set_turn_cancel_flag(None);
        if outcome.is_err() || parked.is_err() || vacated {
            self.owner_states.remove(&turn.payload.owner_id);
            self.owner_sequences.remove(&turn.payload.owner_id);
        }
        if self.owner_sequences.get(&turn.payload.owner_id) == Some(&turn.seq_id)
            && let Some(adapter) = self.inner.paged_adapter()
        {
            let stamp = adapter
                .turn_end_stamp(turn.seq_id)
                .unwrap_or_else(|| adapter.recency().next());
            self.owner_last_used.insert(turn.seq_id, stamp);
        }
        let live: HashSet<SeqId> = self.owner_sequences.values().copied().collect();
        self.owner_last_used
            .retain(|seq_id, _| live.contains(seq_id));
        let outcome = match (outcome, parked) {
            (Ok(output), Ok(())) => Ok(output),
            (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        };
        match turn.payload.response {
            ScheduledReply::Sync(reply) => {
                let result = if cancelled.load(Ordering::Relaxed) {
                    Err(Error::from_reason(engine::session::CHAT_SESSION_CANCELLED))
                } else {
                    match outcome {
                        Ok(TurnOutput::Complete(mut result)) => {
                            result.prompt_parts = turn
                                .payload
                                .prompt_parts
                                .as_ref()
                                .and_then(|parts| parts.settle(result.prompt_tokens));
                            Ok(*result)
                        }
                        Ok(TurnOutput::Streamed) => Err(Error::from_reason(format!(
                            "{} scheduler returned streamed output for a sync turn",
                            B::SCHEDULER_NAME
                        ))),
                        Err(error) => Err(error),
                    }
                };
                let _ = reply.send(result);
            }
            ScheduledReply::Stream(stream) => {
                if let Err(error) = outcome {
                    ChunkSink::send(&stream, Err(error));
                }
            }
        }
    }

    /// Splash `Engine::admitQueued` for one start: admitted, held for
    /// scheduling (`queue`), which holds back nothing, refused, which holds
    /// back every start after it, or fallen back to exclusive.
    fn start_prepared_outcome(
        &mut self,
        prepared: Box<PreparedTurn>,
    ) -> StartPreparedOutcome<B::FamilyCommand> {
        match self.admit_prepared_inner(prepared) {
            AdmitPreparedOutcome::Admitted(turn) => {
                self.enqueue_turn_or_reject(*turn);
                StartPreparedOutcome::Started
            }
            AdmitPreparedOutcome::Finished => StartPreparedOutcome::Started,
            AdmitPreparedOutcome::Deferred(prepared, wait) if prepared.held => {
                mark(reply_progress(&prepared.response), wait);
                self.held.push_back(prepared);
                StartPreparedOutcome::Started
            }
            AdmitPreparedOutcome::Deferred(prepared, wait) => {
                mark(reply_progress(&prepared.response), wait);
                self.prepared_waiting = Some(prepared);
                StartPreparedOutcome::Deferred
            }
            AdmitPreparedOutcome::FallbackExclusive(queued) => {
                StartPreparedOutcome::FallbackExclusive(queued)
            }
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    fn start_prepared(&mut self, prepared: Box<PreparedTurn>) -> bool {
        self.start_prepared_impl(prepared)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn start_prepared(&mut self, prepared: Box<PreparedTurn>) -> bool {
        self.start_prepared_impl(prepared)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn start_prepared_started_for_test(&mut self, prepared: Box<PreparedTurn>) -> bool {
        matches!(
            self.start_prepared_outcome(prepared),
            StartPreparedOutcome::Started
        )
    }

    fn start_prepared_impl(&mut self, prepared: Box<PreparedTurn>) -> bool {
        match self.start_prepared_outcome(prepared) {
            StartPreparedOutcome::Started => false,
            StartPreparedOutcome::Deferred => true,
            StartPreparedOutcome::FallbackExclusive(queued) => {
                self.pending.push_front(queued);
                false
            }
        }
    }

    /// A command that must not pass the held starts: a later turn of a held
    /// owner, and anything that orders the turns after it (a reset, a
    /// barrier, the exclusive lane), which would otherwise run before them.
    #[cfg(not(feature = "test-hooks"))]
    fn waits_behind_held(&self, command: &Queued<B::FamilyCommand>) -> bool {
        self.waits_behind_held_impl(command)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn waits_behind_held(&self, command: &Queued<B::FamilyCommand>) -> bool {
        self.waits_behind_held_impl(command)
    }

    fn waits_behind_held_impl(&self, command: &Queued<B::FamilyCommand>) -> bool {
        if self.held.is_empty() {
            return false;
        }
        if command.forced_exclusive {
            return true;
        }
        let Some(chat) = command.as_chat() else {
            return true;
        };
        match chat {
            ChatCmd::ReleaseCacheOwner { .. } => false,
            ChatCmd::ResetCaches { .. } => true,
            _ => {
                let owner = Self::chat_config(chat)
                    .and_then(|config| config.cache_owner_id.as_deref())
                    .unwrap_or_default();
                Self::force_serial()
                    || !self.enabled
                    || !self.inner.scheduler_cache_available()
                    || !(Self::chat_has_explicit_owner(chat)
                        || self.ownerless_speculation_is_scheduled(chat))
                    || self.queued_requires_barrier_with_concurrency(command, true)
                    || self.held.iter().any(|prepared| prepared.owner_id == owner)
            }
        }
    }

    /// Splash `Scheduler::complete`: a prefill unit that served a later
    /// submission overtakes each held start, up to overdue.
    #[cfg(not(feature = "test-hooks"))]
    fn count_held_overtakes(&mut self) {
        self.count_held_overtakes_impl();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn count_held_overtakes(&mut self) {
        self.count_held_overtakes_impl();
    }

    fn count_held_overtakes_impl(&mut self) {
        let Some(youngest) = self.scheduler.take_youngest_served() else {
            return;
        };
        for prepared in &mut self.held {
            if prepared.coalesce.is_some() {
                continue;
            }
            if prepared.order.is_some_and(|order| order < youngest)
                && prepared.overtaken < engine::scheduler::MAX_OVERTAKES
            {
                prepared.overtaken += 1;
            }
        }
    }

    /// Splash `Engine::admitQueued` over the held starts, in order. Each
    /// start stays in `self.held` until it is tried: a start's GPU OOM
    /// restarts the model, which must fail the starts not yet tried.
    /// Whether one was refused.
    #[cfg(not(feature = "test-hooks"))]
    fn retry_held(&mut self, wired: Option<&mut crate::stream::WiredUse>) -> bool {
        self.retry_held_impl(wired)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn retry_held(&mut self, wired: Option<&mut crate::stream::WiredUse>) -> bool {
        self.retry_held_impl(wired)
    }

    fn effective_max_num_seqs(&self) -> usize {
        let cap = self.scheduler.max_num_seqs();
        if self.inner.has_active_ssd_kv()
            && let Some(ssd_cap) = self.inner.ssd_kv_max_active_lanes()
        {
            cap.min(ssd_cap.max(1))
        } else {
            cap
        }
    }

    fn retry_held_impl(&mut self, mut wired: Option<&mut crate::stream::WiredUse>) -> bool {
        let mut deferred = false;
        for _ in 0..self.held.len() {
            let Some(prepared) = self.held.pop_front() else {
                break;
            };
            if deferred
                || self.scheduler.waiting_len() + self.scheduler.running_len()
                    >= self.effective_max_num_seqs()
                || !self.prefix_unit_allowed()
            {
                self.held.push_back(prepared);
                continue;
            }
            if let Some(wired) = wired.as_mut() {
                wired.mark();
            }
            let started = self.prefix_clock();
            match self.start_prepared_outcome(prepared) {
                StartPreparedOutcome::Started => {}
                StartPreparedOutcome::Deferred => deferred = true,
                StartPreparedOutcome::FallbackExclusive(queued) => {
                    self.pending.push_front(queued);
                }
            }
            self.charge_prefix(started);
        }
        deferred
    }

    /// Whether `owner_id` already has a turn in flight (active/waiting in
    /// `self.scheduler`, waiting for memory in `self.prepared_waiting`, or
    /// coalescing in `self.held`).
    fn owner_has_in_flight_turn(&self, owner_id: &str) -> bool {
        self.owner_sequences
            .get(owner_id)
            .copied()
            .is_some_and(|seq_id| self.scheduler.contains_seq(seq_id))
            || self
                .scheduler
                .turns()
                .any(|turn| turn.payload.owner_id == owner_id)
            || self
                .prepared_waiting
                .iter()
                .chain(&self.held)
                .any(|prepared| prepared.owner_id == owner_id)
    }

    /// Whether admitting `chat` at `self.pending[pending_idx]` faces concurrent
    /// chat demand from a distinct peer (active/waiting/prepared/held turn of a
    /// different owner, or another distinct-owner chat queued in `self.pending`).
    /// Non-chat commands (e.g. `ReleaseCacheOwner`, `ResetCaches`) and active or
    /// queued turns belonging to the same owner do not trigger fallback.
    #[cfg(not(feature = "test-hooks"))]
    fn has_concurrent_chat_demand(&self, pending_idx: usize, chat: &ChatCmd) -> bool {
        self.has_concurrent_chat_demand_impl(pending_idx, chat)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_concurrent_chat_demand(&self, pending_idx: usize, chat: &ChatCmd) -> bool {
        self.has_concurrent_chat_demand_impl(pending_idx, chat)
    }

    fn has_concurrent_chat_demand_impl(&self, pending_idx: usize, chat: &ChatCmd) -> bool {
        let my_owner = Self::chat_config(chat)
            .and_then(|config| config.cache_owner_id.as_deref())
            .unwrap_or_default();
        let is_distinct_active = |other_owner: &str| my_owner.is_empty() || other_owner != my_owner;
        if self
            .scheduler
            .turns()
            .any(|turn| is_distinct_active(&turn.payload.owner_id))
            || self
                .prepared_waiting
                .iter()
                .chain(&self.held)
                .any(|prepared| is_distinct_active(&prepared.owner_id))
        {
            return true;
        }
        self.pending.iter().enumerate().any(|(j, queued)| {
            j != pending_idx
                && queued.as_chat().is_some_and(|other| {
                    Self::chat_config(other).is_some_and(|cfg| {
                        let other_owner = cfg.cache_owner_id.as_deref().unwrap_or_default();
                        !other_owner.is_empty() && other_owner != my_owner
                    })
                })
        })
    }

    /// Drain any unblocked `ChatCmd::ReleaseCacheOwner` commands from
    /// `self.pending`, even while ordinary admission is paused behind a pending
    /// owner-scoped exclusive chat command, deferred memory admission, lane
    /// capacity, or prefix budget. Preserves per-owner FIFO order (never
    /// overtaking an earlier queued command for the same owner) and stops at a
    /// global reset or non-chat barrier — whether already promoted into
    /// `self.scheduler`'s control queues or still queued in `self.pending`.
    fn drain_ready_cache_owner_releases(&mut self) {
        if self.has_global_control_fence() {
            return;
        }
        let mut blocked_owners: HashSet<String> = HashSet::new();
        let mut idx = 0usize;
        while idx < self.pending.len() {
            let Some(command) = self.pending.get(idx) else {
                break;
            };
            match command.as_chat() {
                Some(ChatCmd::ReleaseCacheOwner { owner_id, .. }) => {
                    if blocked_owners.contains(owner_id)
                        || self.cache_owner_release_blocked(owner_id)
                    {
                        blocked_owners.insert(owner_id.clone());
                        idx += 1;
                        continue;
                    }
                    let Some(Queued { command, .. }) = self.pending.remove(idx) else {
                        break;
                    };
                    if let Ok(ChatCmd::ReleaseCacheOwner { owner_id, reply }) = command.into_chat()
                    {
                        let _ = reply.send(self.release_cache_owner_now(&owner_id));
                    }
                }
                Some(ChatCmd::ResetCaches { .. }) | None => break,
                Some(chat) => {
                    if let Some(owner_id) = Self::chat_owner_id(chat) {
                        blocked_owners.insert(owner_id.to_owned());
                    }
                    idx += 1;
                }
            }
        }
    }

    /// Admit ready commands from `self.pending` into scheduled lanes or
    /// exclusive/barrier control slots. Returns why any remaining pending
    /// command waited: capacity/held/same-owner, exclusive drain, or none.
    #[cfg(not(feature = "test-hooks"))]
    fn admit_pending(
        &mut self,
        deferred: &mut bool,
        wired: Option<&mut crate::stream::WiredUse>,
    ) -> PendingWait {
        self.admit_pending_impl(deferred, wired)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn admit_pending(
        &mut self,
        deferred: &mut bool,
        wired: Option<&mut crate::stream::WiredUse>,
    ) -> PendingWait {
        self.admit_pending_impl(deferred, wired)
    }

    fn admit_pending_impl(
        &mut self,
        deferred: &mut bool,
        mut wired: Option<&mut crate::stream::WiredUse>,
    ) -> PendingWait {
        let mut wait = PendingWait::None;
        let mut blocked_owners: HashSet<String> = HashSet::new();
        let mut idx = 0usize;
        while !*deferred && !self.scheduler.has_pending_control() && idx < self.pending.len() {
            let Some(command) = self.pending.get(idx) else {
                break;
            };
            let forced_exclusive = command.forced_exclusive;
            match command.as_chat() {
                Some(ChatCmd::ReleaseCacheOwner { owner_id, .. }) => {
                    if blocked_owners.contains(owner_id)
                        || self.cache_owner_release_blocked(owner_id)
                    {
                        blocked_owners.insert(owner_id.clone());
                        idx += 1;
                        continue;
                    }
                    let Some(Queued { command, .. }) = self.pending.remove(idx) else {
                        break;
                    };
                    if let Ok(ChatCmd::ReleaseCacheOwner { owner_id, reply }) = command.into_chat()
                    {
                        let _ = reply.send(self.release_cache_owner_now(&owner_id));
                    }
                }
                Some(ChatCmd::ResetCaches { .. }) => {
                    if idx > 0 {
                        break;
                    }
                    if self.waits_behind_held(command) {
                        wait = PendingWait::LanesOrHeld;
                        break;
                    }
                    let must_wait_for_legacy_owner = self.scheduler.has_work();
                    if must_wait_for_legacy_owner {
                        wait = PendingWait::Drain;
                        break;
                    }
                    if self.scheduler.waiting_len() + self.scheduler.running_len()
                        >= self.scheduler.max_num_seqs()
                    {
                        wait = PendingWait::LanesOrHeld;
                        break;
                    }
                    if !self.prefix_unit_allowed() {
                        break;
                    }
                    let Some(queued) = self.pending.pop_front() else {
                        break;
                    };
                    if self.scheduler.has_work() {
                        mark(command_progress(&queued.command), Waiting::Drain);
                    }
                    self.scheduler.enqueue_exclusive(queued);
                    break;
                }
                Some(chat) => {
                    let skip_barrier_probe = forced_exclusive
                        || Self::force_serial()
                        || !self.enabled
                        || !self.inner.scheduler_cache_available()
                        || !(Self::chat_has_explicit_owner(chat)
                            || self.ownerless_speculation_is_scheduled(chat));
                    let may_hash_images = !skip_barrier_probe
                        && self.inner.supports_scheduled_cached_media()
                        && Self::chat_has_images(chat)
                        && !command.has_cached_image_digests();
                    if may_hash_images && !self.prefix_unit_allowed() {
                        break;
                    }
                    let hash_started = may_hash_images.then(|| self.prefix_clock()).flatten();
                    let concurrent_demand =
                        !skip_barrier_probe && self.has_concurrent_chat_demand(idx, chat);
                    let requires_barrier = skip_barrier_probe
                        || self
                            .queued_requires_barrier_with_concurrency(command, concurrent_demand);
                    let computed_image_digests =
                        may_hash_images && command.has_computed_image_digests();
                    if computed_image_digests {
                        self.charge_prefix(hash_started);
                        #[cfg(any(test, feature = "test-hooks"))]
                        if hash_started.is_some()
                            && let Some(ms) = self.prefix_digest_charge_override_ms
                        {
                            self.prefix_spent_ms += ms;
                        }
                    }
                    let Some(command) = self.pending.get(idx) else {
                        break;
                    };
                    let Some(chat) = command.as_chat() else {
                        break;
                    };
                    let is_explicit_scheduled = !skip_barrier_probe
                        && Self::chat_has_explicit_owner(chat)
                        && !requires_barrier;
                    if is_explicit_scheduled {
                        let owner = Self::chat_config(chat)
                            .and_then(|config| config.cache_owner_id.as_deref())
                            .unwrap_or_default();
                        let owner_active_fallback = self.owner_has_in_flight_turn(owner)
                            && (Self::chat_has_images(chat)
                                || (concurrent_demand
                                    && self
                                        .queued_requires_barrier_with_concurrency(command, false)));
                        let non_preemptible_busy = Self::chat_has_images(chat)
                            && self.scheduler.has_non_preemptible_live_turn();
                        if blocked_owners.contains(owner)
                            || self.held.iter().any(|prepared| prepared.owner_id == owner)
                            || owner_active_fallback
                            || non_preemptible_busy
                        {
                            blocked_owners.insert(owner.to_owned());
                            wait = PendingWait::LanesOrHeld;
                            idx += 1;
                            continue;
                        }
                        if self.scheduler.waiting_len() + self.scheduler.running_len()
                            >= self.effective_max_num_seqs()
                        {
                            wait = PendingWait::LanesOrHeld;
                            break;
                        }
                        // Before its render: a start the pass's prefix budget defers
                        // stays queued, never tokenized and never refused.
                        if !self.prefix_unit_allowed() {
                            break;
                        }
                        let Some(Queued {
                            command, arrival, ..
                        }) = self.pending.remove(idx)
                        else {
                            break;
                        };
                        if let Ok((chat, prerendered)) = command.into_chat_with_prerendered() {
                            if let Some(wired) = wired.as_mut() {
                                wired.mark();
                            }
                            let started = self.prefix_clock();
                            let fallback = match self.prepare_chat_with_prerendered(
                                chat,
                                prerendered,
                                arrival,
                                concurrent_demand,
                            ) {
                                PrepareOutcome::Prepared(prepared) => {
                                    match self.start_prepared_outcome(prepared) {
                                        StartPreparedOutcome::Started => None,
                                        StartPreparedOutcome::Deferred => {
                                            *deferred = true;
                                            None
                                        }
                                        StartPreparedOutcome::FallbackExclusive(queued) => {
                                            Some(queued)
                                        }
                                    }
                                }
                                PrepareOutcome::FallbackExclusive(orig_cmd) => Some(Queued::new(
                                    ModelCommand::from_chat(*orig_cmd),
                                    arrival,
                                    true,
                                )),
                                PrepareOutcome::Consumed => None,
                            };
                            self.charge_prefix(started);
                            if let Some(queued) = fallback {
                                self.pending.insert(idx, queued);
                                if idx == 0 {
                                    continue;
                                }
                                break;
                            }
                        }
                    } else {
                        // Serial, ownerless/legacy-drain, or exclusive-lane barrier chat:
                        // must not overtake any earlier skipped per-owner command.
                        if idx > 0 {
                            break;
                        }
                        if self.waits_behind_held(command) {
                            wait = PendingWait::LanesOrHeld;
                            break;
                        }
                        let must_wait_for_legacy_owner =
                            Self::chat_requires_legacy_owner_drain(chat)
                                && self.scheduler.has_work();
                        if must_wait_for_legacy_owner {
                            wait = PendingWait::Drain;
                            break;
                        }
                        let will_enqueue_exclusive = forced_exclusive
                            || Self::force_serial()
                            || !self.enabled
                            || !self.inner.scheduler_cache_available()
                            || !(Self::chat_has_explicit_owner(chat)
                                || self.ownerless_speculation_is_scheduled(chat))
                            || requires_barrier;
                        if !will_enqueue_exclusive {
                            if self.scheduler.waiting_len() + self.scheduler.running_len()
                                >= self.effective_max_num_seqs()
                            {
                                wait = PendingWait::LanesOrHeld;
                                break;
                            }
                            // Before its render: a start the pass's prefix budget defers
                            // stays queued, never tokenized and never refused.
                            if !self.prefix_unit_allowed() {
                                break;
                            }
                        }
                        let Some(queued) = self.pending.pop_front() else {
                            break;
                        };
                        if Self::force_serial() || !self.enabled {
                            if self.scheduler.has_work() {
                                mark(command_progress(&queued.command), Waiting::Drain);
                            }
                            self.scheduler.enqueue_exclusive(queued);
                            break;
                        }
                        let Queued {
                            command,
                            arrival,
                            forced_exclusive,
                            ..
                        } = queued;
                        if let Ok((chat, prerendered)) = command.into_chat_with_prerendered() {
                            if forced_exclusive
                                || !self.inner.scheduler_cache_available()
                                || !(Self::chat_has_explicit_owner(&chat)
                                    || self.ownerless_speculation_is_scheduled(&chat))
                                || requires_barrier
                            {
                                if self.scheduler.has_work() {
                                    mark(chat.progress(), Waiting::Drain);
                                }
                                self.scheduler.enqueue_exclusive(Queued::new(
                                    ModelCommand::from_chat_with_prerendered(chat, prerendered),
                                    arrival,
                                    forced_exclusive,
                                ));
                                break;
                            }
                            if let Some(wired) = wired.as_mut() {
                                wired.mark();
                            }
                            let started = self.prefix_clock();
                            let fallback = match self.prepare_chat_with_prerendered(
                                chat,
                                prerendered,
                                arrival,
                                concurrent_demand,
                            ) {
                                PrepareOutcome::Prepared(prepared) => {
                                    match self.start_prepared_outcome(prepared) {
                                        StartPreparedOutcome::Started => None,
                                        StartPreparedOutcome::Deferred => {
                                            *deferred = true;
                                            None
                                        }
                                        StartPreparedOutcome::FallbackExclusive(queued) => {
                                            Some(queued)
                                        }
                                    }
                                }
                                PrepareOutcome::FallbackExclusive(orig_cmd) => Some(Queued::new(
                                    ModelCommand::from_chat(*orig_cmd),
                                    arrival,
                                    true,
                                )),
                                PrepareOutcome::Consumed => None,
                            };
                            self.charge_prefix(started);
                            if let Some(queued) = fallback {
                                if self.scheduler.has_work() {
                                    mark(command_progress(&queued.command), Waiting::Drain);
                                }
                                self.scheduler.enqueue_exclusive(queued);
                                break;
                            }
                        }
                    }
                }
                None => {
                    if idx > 0 {
                        break;
                    }
                    if self.waits_behind_held(command) {
                        wait = PendingWait::LanesOrHeld;
                        break;
                    }
                    let Some(queued) = self.pending.pop_front() else {
                        break;
                    };
                    if Self::force_serial() || !self.enabled {
                        if self.scheduler.has_work() {
                            mark(command_progress(&queued.command), Waiting::Drain);
                        }
                        self.scheduler.enqueue_exclusive(queued);
                        break;
                    }
                    self.scheduler.enqueue_barrier(queued.command);
                    break;
                }
            }
        }
        self.drain_ready_cache_owner_releases();
        wait
    }

    pub fn drive(
        &mut self,
        receiver: &mut tokio::sync::mpsc::UnboundedReceiver<ModelCommand<B::FamilyCommand>>,
    ) -> LoopControl {
        let control = self.drive_pass(receiver);
        if matches!(control, LoopControl::Break) {
            crate::utils::host::set_thread_inference_activity(false);
        }
        engine::pipeline_counter::warn_serving();
        control
    }

    fn drive_pass(
        &mut self,
        receiver: &mut tokio::sync::mpsc::UnboundedReceiver<ModelCommand<B::FamilyCommand>>,
    ) -> LoopControl {
        let mut woke = false;
        if !self.scheduler.has_work()
            && self.pending.is_empty()
            && self.prepared_waiting.is_none()
            && self.held.is_empty()
        {
            crate::utils::host::set_thread_inference_activity(false);
            match receiver.blocking_recv() {
                Some(command) => woke |= self.receive(command),
                None => return LoopControl::Break,
            }
        }
        crate::utils::host::set_thread_inference_activity(true);
        while let Ok(command) = receiver.try_recv() {
            woke |= self.receive(command);
        }
        self.pass_work = PassWork::default();
        self.pass_start = self.memory_governor().now();
        self.prefix_spent_ms = 0.0;
        self.restore_uploads = RestoreUploadBudget::per_pass();
        let mut wired = self.inner.wired_residency().map(|r| r.begin());
        self.reap_cancelled_waiters();
        self.sync_stream_backpressure();
        self.poll_restores();
        self.tick_waits();
        let command_pages = next_command_pages(
            self.scheduler.running(),
            self.inner.scheduler_prefill_slice_tokens(),
            self.inner.scheduler_block_size().unwrap_or(0),
            |seq_id| self.inner.scheduler_materialized_blocks(seq_id),
        );
        let started = self.prefix_clock();
        self.inner
            .tick_state_disk(crate::disk_tier::state_disk::Tick::Full { command_pages });
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(hook) = self.after_state_tick.as_mut() {
            hook();
        }
        self.charge_prefix(started);
        self.refresh_wanted_chains();
        self.run_control_pass(woke);

        match self.inner.scheduler_cache_snapshot() {
            Ok(Some(snapshot)) => {
                self.live_pool.update(snapshot.blocks);
                self.scheduler.observe_hybrid_memory(
                    snapshot.blocks,
                    snapshot.bytes_per_block,
                    self.inner.scheduled_recurrent_bytes(),
                    scheduler_watermark_fraction(),
                );
            }
            Ok(None) => {}
            Err(error) => tracing::warn!(
                "{} scheduler telemetry unavailable: {error:?}",
                B::SCHEDULER_NAME
            ),
        }

        let mut deferred = false;
        if !self.scheduler.has_pending_control()
            && self.prefix_unit_allowed()
            && let Some(prepared) = self.prepared_waiting.take()
        {
            if let Some(wired) = wired.as_mut() {
                wired.mark();
            }
            let started = self.prefix_clock();
            match self.start_prepared_outcome(prepared) {
                StartPreparedOutcome::Started => {}
                StartPreparedOutcome::Deferred => deferred = true,
                StartPreparedOutcome::FallbackExclusive(queued) => {
                    self.pending.push_front(queued);
                }
            }
            self.charge_prefix(started);
        }
        // Splash `Engine::admitQueued`'s recovery tries no start of a
        // suspended lane's priority: a held start's earlier order would
        // otherwise pass the suspended lane in `admit_waiting`.
        if !deferred && !self.scheduler.has_pending_control() && !self.scheduler.has_preempted() {
            deferred = self.retry_held(wired.as_mut());
        }
        if deferred
            && let Some(blocked_owner_id) = self
                .prepared_waiting
                .as_ref()
                .map(|prepared| prepared.owner_id.clone())
        {
            self.process_deferred_cleanup(&blocked_owner_id);
        }
        let pending_wait = self.admit_pending(&mut deferred, wired.as_mut());

        let waiting = if deferred {
            Waiting::SlotMemory
        } else {
            match pending_wait {
                PendingWait::LanesOrHeld => Waiting::SlotLane,
                PendingWait::Drain => Waiting::Drain,
                PendingWait::None => Waiting::Queued,
            }
        };
        for queued in &self.pending {
            mark(command_progress(queued), waiting);
        }

        self.scheduler.set_prefix_work_owed(
            self.scheduler.running_len() > 0 && self.prefix_spent_ms >= PREFIX_PASS_MS,
        );
        let had_work_before_step = self.scheduler.has_work();
        self.begin_scheduled_step();
        let action = self.step();
        self.count_held_overtakes();
        let scheduler_idle = matches!(&action, Ok(SchedulerAction::Idle));
        let mut may_resume_preempted = true;
        match action {
            Ok(SchedulerAction::Idle) => self.close_pass(&mut [], None),
            Ok(SchedulerAction::Exclusive(Queued {
                command, arrival, ..
            })) => {
                if let Some(control) = self.run_command(command, Some(arrival), wired.as_mut()) {
                    return control;
                }
            }
            Ok(SchedulerAction::Barrier(command)) => {
                if let Some(control) = self.run_command(command, None, wired.as_mut()) {
                    return control;
                }
            }
            Ok(mut step @ SchedulerAction::Stepped { .. }) => {
                if let Some(wired) = wired.as_mut() {
                    wired.used();
                }
                self.close_step_pass(&mut step);
                may_resume_preempted = self.settle_step(step);
            }
            Err(SchedulerError::Executor(error)) => return self.executor_failed(error),
            Err(SchedulerError::InvalidResult(message)) => {
                let reason = format!(
                    "{} scheduler returned an invalid result: {message}",
                    B::SCHEDULER_NAME
                );
                tracing::error!("{reason}");
                self.fail_all_turns(&reason);
                self.stopped = Some(Error::from_reason(reason));
                return LoopControl::Break;
            }
        }
        self.recover_if_gpu_oom();
        self.reconcile_ssd_kv_recovery();
        if may_resume_preempted {
            self.refresh_wanted_chains();
            self.try_resume_preempted();
        }
        self.publish_gauges();
        if !self.scheduler.has_work()
            && self.pending.is_empty()
            && self.prepared_waiting.is_none()
            && self.held.is_empty()
        {
            if let Ok(Some(snapshot)) = self.inner.scheduler_cache_snapshot() {
                self.live_pool.update(snapshot.blocks);
            }
            if had_work_before_step && self.pending_restores.is_empty() {
                crate::array::trim_metal_cache_on_idle();
                crate::array::trim_cuda_cache_on_idle();
            }
        }
        if scheduler_idle
            && (self.scheduler.has_work()
                || self.prepared_waiting.is_some()
                || !self.held.is_empty())
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        LoopControl::Continue
    }

    /// The pass of a step that ran: its prefill phase is time the lanes
    /// outside it waited (Splash's batch completion).
    #[cfg(not(feature = "test-hooks"))]
    fn close_step_pass(&mut self, step: &mut Action<B>) {
        self.close_step_pass_impl(step);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn close_step_pass(&mut self, step: &mut Action<B>) {
        self.close_step_pass_impl(step);
    }

    fn close_step_pass_impl(&mut self, step: &mut Action<B>) {
        if let SchedulerAction::Stepped {
            completed,
            preempted,
            prefill_wall_micros,
            prefill_lane_micros,
            decode_wall_micros,
            ..
        } = step
        {
            self.pass_work.prefill_seconds = *prefill_wall_micros as f64 / 1e6;
            self.pass_work.prefill_lane_seconds = prefill_lane_micros
                .iter()
                .map(|&(seq_id, micros)| (seq_id, micros as f64 / 1e6))
                .collect();
            self.pass_work.decode_seconds = *decode_wall_micros as f64 / 1e6;
            self.close_pass(completed, preempted.as_deref_mut().map(|p| &mut p.turn));
        }
    }

    /// The status gauges after a pass (Splash `Scheduler::snapshot`): the
    /// scheduler's turns by phase, the chats not yet prepared as queued,
    /// and the prepared start as waiting for resources once refused a lane
    /// or memory (`waitForResources`), else queued (`deferAdmission`).
    #[cfg(not(feature = "test-hooks"))]
    fn publish_gauges(&self) {
        self.publish_gauges_impl();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn publish_gauges(&self) {
        self.publish_gauges_impl();
    }

    fn publish_gauges_impl(&self) {
        let mut queued = self
            .pending
            .iter()
            .filter(|queued| {
                queued
                    .as_chat()
                    .is_some_and(|chat| !matches!(chat, ChatCmd::ReleaseCacheOwner { .. }))
            })
            .count() as u64;
        queued += self.held.len() as u64;
        let mut waiting_resources = 0;
        if let Some(prepared) = self.prepared_waiting.as_ref() {
            if prepared.resource_wait.reason == WaitReason::None {
                queued += 1;
            } else {
                waiting_resources += 1;
            }
        }
        self.scheduler.publish_gauges(queued, waiting_resources);
    }
}

impl<B: HybridSchedulerBackend> HybridSchedulerState<B> {
    /// Whether a turn is queued, held, waiting for memory or running.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_turns(&self) -> bool {
        self.has_turns_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_turns(&self) -> bool {
        self.has_turns_impl()
    }

    fn has_turns_impl(&self) -> bool {
        self.scheduler.has_work()
            || !self.pending.is_empty()
            || self.prepared_waiting.is_some()
            || !self.held.is_empty()
            || !self.pending_restores.is_empty()
    }

    /// Whether `seq_id` was held back or refused memory at its admission.
    pub(crate) fn admission_waits_for(&self, seq_id: SeqId) -> bool {
        self.prepared_waiting
            .iter()
            .chain(&self.held)
            .any(|prepared| prepared.seq_id == seq_id)
    }

    /// The rows each step of a scratch scheduler granted since the last
    /// call.
    /// Why the last pass stopped the scheduler: a failed execution or an
    /// invalid result. `None` when it stopped for want of work.
    pub(crate) fn take_stop(&mut self) -> Option<Error> {
        self.stopped.take()
    }

    pub(crate) fn take_scratch_steps(&mut self) -> Vec<ScratchStep> {
        std::mem::take(&mut self.scratch_steps)
    }

    /// Turns this scheduler preempted.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn preemptions(&self) -> u64 {
        let stats = self.scheduler.stats();
        stats.preemptions_recompute + stats.preemptions_ssd
    }

    /// Turns this scheduler preempted.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn preemptions(&self) -> u64 {
        let stats = self.scheduler.stats();
        stats.preemptions_recompute + stats.preemptions_ssd
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn chat_requires_barrier_for_test(&self, command: &ChatCmd) -> bool {
        self.chat_requires_barrier_inner(command, false, None)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn park_prepared_in_held_for_test(&mut self, command: ChatCmd) -> bool {
        let arrival = Arrival {
            at: Instant::now(),
            mark: self.timeline,
        };
        match self.prepare_chat_with_prerendered(command, None, arrival, false) {
            PrepareOutcome::Prepared(mut prepared) => {
                prepared.held = true;
                self.held.push_back(prepared);
                true
            }
            PrepareOutcome::FallbackExclusive(_) | PrepareOutcome::Consumed => false,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_enabled_for_test(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn running_len_for_test(&self) -> usize {
        self.scheduler.running_len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn pending_image_digest_computes_for_test(&self) -> Vec<usize> {
        self.pending
            .iter()
            .map(|queued| queued.image_digest_computes.get())
            .collect()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn image_digest_computes_for_test(&self) -> usize {
        self.image_digest_computes.get()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_prefix_digest_charge_override_ms_for_test(&mut self, ms: Option<f64>) {
        self.prefix_digest_charge_override_ms = ms;
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prefix_spent_ms_for_test(&self) -> f64 {
        self.prefix_spent_ms
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn enqueue_forced_exclusive_for_test(&mut self, command: ChatCmd) {
        self.pending.push_back(Queued::new(
            ModelCommand::from_chat(command),
            Arrival {
                at: Instant::now(),
                mark: self.timeline,
            },
            true,
        ));
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn media_keep_live_blocks_for_test(
        &self,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
        reuse: bool,
    ) -> u32 {
        if !self
            .inner
            .live_media_prefix_compatible(seq_id, tokens, cache_salt)
        {
            return 0;
        }
        reusable_keep_live_blocks(self.inner.paged_adapter(), seq_id, tokens, reuse)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn raw_keep_live_blocks_for_test(&self, seq_id: SeqId, tokens: &[u32], reuse: bool) -> u32 {
        reusable_keep_live_blocks(self.inner.paged_adapter(), seq_id, tokens, reuse)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn project_own_stale_for_test(
        &self,
        seq_id: SeqId,
        snapshot: SchedulerCacheSnapshot,
        reservation_blocks: u32,
        stored_credit: u32,
        candidate_state_bytes: u64,
        can_release_own_stale: bool,
    ) -> (SchedulerCacheSnapshot, u32, bool, u32) {
        self.project_own_stale_release(
            seq_id,
            snapshot,
            reservation_blocks,
            stored_credit,
            candidate_state_bytes,
            can_release_own_stale,
        )
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn max_batch_occupancy_for_test(&self) -> usize {
        self.scheduler.stats().max_batch_occupancy
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_decode_share_for_test(&mut self, decode_share: f64) {
        self.scheduler.set_decode_share_for_test(decode_share);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn held_len(&self) -> usize {
        self.held.len()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn held_coalesce_states(&self) -> Vec<(SeqId, Option<(SeqId, u32)>, u32)> {
        self.held
            .iter()
            .map(|p| {
                (
                    p.seq_id,
                    p.coalesce.map(|c| (c.leader_seq, c.target_break)),
                    p.overtaken,
                )
            })
            .collect()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn arrival_now(&self) -> Arrival {
        Arrival {
            at: Instant::now(),
            mark: self.timeline,
        }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_max_num_seqs_for_test(&mut self, max_num_seqs: usize) {
        self.scheduler.set_max_num_seqs(max_num_seqs);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_fixed_prefill_budget_for_test(&mut self, budget: u32) {
        self.scheduler.set_fixed_prefill_budget(budget);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn measures_prefill_cut_for_test(&self) -> bool {
        self.scheduler.measures_prefill_cut()
    }

    /// Admits a turn of `request.tokens` on a scratch scheduler: the
    /// scheduled turn a chat start is, past its render, with no end but its
    /// cancel (no EOS, no stop, no repetition cut, the window for budget).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn admit_scratch(&mut self, request: ScratchRequest) -> Result<ScratchTurn> {
        self.admit_scratch_inner(request)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn admit_scratch(&mut self, request: ScratchRequest) -> Result<ScratchTurn> {
        self.admit_scratch_inner(request)
    }

    fn admit_scratch_inner(&mut self, request: ScratchRequest) -> Result<ScratchTurn> {
        let ScratchRequest {
            tokens,
            breaks,
            mtp_depth,
            owner_id,
            cache_salt,
        } = request;
        let config = ChatConfig {
            cache_owner_id: Some(owner_id.clone()),
            cache_salt: Some(cache_salt),
            reuse_cache: Some(false),
            reasoning_effort: Some("none".to_string()),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            enable_mtp: Some(mtp_depth.is_some()),
            mtp_depth: mtp_depth.map(|depth| depth as i32),
            mtp_adaptive_depth: Some(false),
            #[cfg(any(test, feature = "test-hooks"))]
            max_new_tokens: crate::engine::warmup::FINISH_NEXT_TURN.take().then_some(1),
            ..ChatConfig::default()
        };
        let seq_id = self.next_seq_id;
        self.next_seq_id = self.next_seq_id.saturating_add(1);
        self.owner_sequences.insert(owner_id.clone(), seq_id);
        let owner_state = self.owner_states.entry(owner_id.clone()).or_default();
        self.inner.install_owner_state(seq_id, owner_state);
        let mut admitted = match engine::session::admit_tokens(&mut self.inner, tokens, config) {
            Ok(admitted) => admitted,
            Err(error) => {
                self.owner_sequences.remove(&owner_id);
                self.owner_states.remove(&owner_id);
                return Err(error);
            }
        };
        admitted.eos_id = u32::MAX;
        admitted.params.extra_eos_ids.clear();
        let (reply, result) = tokio::sync::oneshot::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let arrival = Arrival {
            at: Instant::now(),
            mark: self.timeline,
        };
        if let Some(prepared) = self.prepare_admitted(
            admitted,
            TurnRoute {
                response: ScheduledReply::Sync(reply),
                cancelled: Arc::clone(&cancel),
                owner_id,
                seq_id,
                newly_assigned: true,
                arrival,
                extra_breaks: breaks,
                allow_concurrent_speculative: false,
            },
        ) {
            self.start_prepared(prepared);
        }
        Ok(ScratchTurn {
            seq_id,
            reply: result,
            cancel,
        })
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const MAX_OVERTAKES_FOR_TEST: u32 = engine::scheduler::MAX_OVERTAKES;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn metal_cache_clear_threshold_bytes_for_test() -> f64 {
    crate::accelerator::metal_cache_clear_threshold_bytes()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn default_filter_order_for_test() -> bool {
    crate::sampling::default_filter_order()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn decode_share_option_for_test(label: &str, value: Option<f64>) -> Result<f64> {
    crate::engine::memory_plan::decode_share_option(label, value)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn metal_out_of_memory_for_test(detail: &str) -> String {
    crate::engine::governor::metal_out_of_memory(detail)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn memory_admission_decision_for_test(
    telemetry: engine::scheduler::MemoryTelemetry,
    existing_unallocated_blocks: u32,
    candidate_blocks: u32,
    bytes_per_block: u64,
    existing_state_bytes: u64,
    candidate_state_bytes: u64,
    has_live_rows: bool,
    watermark_fraction: f64,
) -> engine::scheduler::MemoryAdmission {
    engine::scheduler::memory_admission_decision(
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

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn save_flat_token_history_for_test(
    save_tokens: &[u32],
    generated_tokens: &[u32],
    keep_all: bool,
    reuse_cache: bool,
    policy: engine::paged_epilogue::FinalTokenPolicy,
    cached_token_history: &mut Vec<u32>,
) -> bool {
    crate::models::forward::save_flat_token_history(
        save_tokens,
        generated_tokens,
        keep_all,
        reuse_cache,
        policy,
        cached_token_history,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn admitted_paged_turn_for_test(
    tokenizer: Arc<Qwen3Tokenizer>,
    eos_id: u32,
    close: engine::backend::ThinkEndResolution,
    config: ChatConfig,
    params: engine::params::ChatParams,
    thinking: engine::backend::ThinkingSetup,
    template_thinking_enabled: bool,
    tokens: Vec<u32>,
    prefix_breakpoints: Vec<u32>,
    images: Vec<Vec<u8>>,
    audio: Vec<Vec<u8>>,
    plan: engine::plan::TurnPlan,
    prompt_parts: Option<engine::prompt_parts::PendingPromptParts>,
    turn_history_pin: Option<crate::tokenizer::turn_history::PendingPromptPin>,
) -> engine::session::AdmittedPagedTurn {
    engine::session::AdmittedPagedTurn {
        tokenizer,
        eos_id,
        close,
        config,
        params,
        thinking,
        template_thinking_enabled,
        tokens,
        tokens_identity: Some(Arc::new(())),
        prefix_breakpoints,
        images,
        audio,
        plan,
        prompt_parts,
        turn_history_pin,
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn stream_channel_with_limits_for_test(
    soft_capacity: usize,
    low_water: usize,
    soft_byte_capacity: usize,
    low_byte_water: usize,
    progress: Arc<engine::progress::TurnProgress>,
) -> (
    StreamTx<ChatStreamChunk>,
    crate::model_thread::StreamRx<ChatStreamChunk>,
) {
    crate::model_thread::stream_channel_with_limits(
        soft_capacity,
        low_water,
        soft_byte_capacity,
        low_byte_water,
        progress,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn stream_tx_is_backpressured_for_test(tx: &StreamTx<ChatStreamChunk>) -> bool {
    tx.is_backpressured()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn stream_rx_is_stalled_aborted_for_test(
    rx: &crate::model_thread::StreamRx<ChatStreamChunk>,
) -> bool {
    rx.is_stalled_aborted()
}

#[cfg(test)]
mod turn_clock_perf_tests {
    use super::*;

    #[test]
    fn turn_clock_perf_disabled_returns_none_and_ignores_gaps() {
        let mut ttft = TtftClock::default();
        ttft.hold(0.25, Some(TtftPart::OwnPrefill));
        let mut clock = TurnClock::with_ttft(ttft, false);
        clock.token_event();
        let (_parts, _gap) =
            clock.account_pass(1.0, 0.25, Some(TtftPart::OwnPrefill), 0.8, false, 0, 0);
        clock.record_gap(&Gap {
            seconds: 0.8,
            cause: Some(GapCause::PrefillUnit),
            prefill_seconds: 0.75,
        });
        assert_eq!(clock.perf_snapshot(), (None, None));
    }

    /// A legacy (non-ledger) turn has no claim and receives no ledger
    /// release/replan counts, but its perf-enabled clock still accounts TTFT
    /// parts and attributes a gap to a sibling prefill beside its decode.
    #[test]
    fn turn_clock_perf_enabled_legacy_accounts_ttft_parts_and_peer_prefill_gap() {
        let mut clock = TurnClock::with_ttft(TtftClock::default(), true);
        clock.token_event();
        let (parts, gap) =
            clock.account_pass(1.0, 0.125, Some(TtftPart::OwnPrefill), 0.0, false, 0, 0);
        let parts = parts.expect("first token TTFT parts");
        assert!((parts[TtftPart::OwnPrefill as usize] - 0.125).abs() < 1e-9);
        assert_eq!(gap.and_then(|gap| gap.cause), None);

        // A sibling prefill runs beside this lane; the next token event closes
        // a gap attributed to it even though this turn has no ledger claim.
        let (parts, gap) = clock.account_pass(1.5, 0.4, Some(TtftPart::Decode), 0.75, false, 0, 0);
        assert!(parts.is_none());
        assert!(gap.is_none());
        clock.token_event();
        let (parts, gap) = clock.account_pass(2.0, 0.1, Some(TtftPart::Decode), 0.0, false, 0, 0);
        assert!(parts.is_none());
        let gap = gap.expect("completed gap");
        assert_eq!(gap.cause, Some(GapCause::PrefillUnit));
        assert!((gap.prefill_seconds - 0.75).abs() < 1e-9);

        let (ttft_parts, gap_causes) = clock.perf_snapshot();
        let parts = ttft_parts.expect("ttft_parts_ms");
        assert!((parts.own_prefill - 125.0).abs() < 1e-6);
        assert!((parts.decode - 0.0).abs() < 1e-6);
        let causes = gap_causes.expect("decode_gap_causes");
        assert_eq!(causes.prefill_unit, 1);
        assert_eq!(causes.claim_wait, 0);
        assert!((causes.prefill_ms - 750.0).abs() < 1e-6);
    }

    /// A legacy turn whose gap has no sibling prefill and no ledger claim wait
    /// is `other`, not a guessed claim wait.
    #[test]
    fn turn_clock_perf_legacy_unattributed_gap_is_other() {
        let mut clock = TurnClock::with_ttft(TtftClock::default(), true);
        clock.token_event();
        let _ = clock.account_pass(1.0, 0.0, None, 0.0, false, 0, 0);
        clock.token_event();
        let (_, gap) = clock.account_pass(2.0, 0.0, None, 0.0, false, 0, 0);
        assert_eq!(gap.expect("completed gap").cause, Some(GapCause::Other));
        let (_, gap_causes) = clock.perf_snapshot();
        let causes = gap_causes.expect("decode_gap_causes");
        assert_eq!(causes.other, 1);
        assert_eq!(causes.claim_wait, 0);
    }

    #[test]
    fn turn_clock_perf_enabled_captures_ttft_parts_and_all_gap_causes() {
        let mut ttft = TtftClock::default();
        ttft.hold(0.125, Some(TtftPart::OwnPrefill));
        ttft.hold(0.050, Some(TtftPart::ClaimWait));
        ttft.hold(0.030, Some(TtftPart::Decode));
        ttft.hold(0.200, Some(TtftPart::OtherPrefill));

        let mut clock = TurnClock::with_ttft(ttft, true);
        // Sub-threshold gap (cause: None) must not increment any counter.
        clock.record_gap(&Gap {
            seconds: 0.1,
            cause: None,
            prefill_seconds: 0.0,
        });
        // Every attributed GapCause increments its matching counter.
        clock.record_gap(&Gap {
            seconds: 0.7,
            cause: Some(GapCause::PrefillUnit),
            prefill_seconds: 0.65,
        });
        clock.record_gap(&Gap {
            seconds: 0.9,
            cause: Some(GapCause::PrefillUnit),
            prefill_seconds: 0.85,
        });
        clock.record_gap(&Gap {
            seconds: 0.6,
            cause: Some(GapCause::ClaimWait),
            prefill_seconds: 0.0,
        });
        clock.record_gap(&Gap {
            seconds: 0.6,
            cause: Some(GapCause::SsdRead),
            prefill_seconds: 0.0,
        });
        clock.record_gap(&Gap {
            seconds: 0.6,
            cause: Some(GapCause::PoolRelease),
            prefill_seconds: 0.0,
        });
        clock.record_gap(&Gap {
            seconds: 0.6,
            cause: Some(GapCause::Replan),
            prefill_seconds: 0.0,
        });
        clock.record_gap(&Gap {
            seconds: 0.6,
            cause: Some(GapCause::Other),
            prefill_seconds: 0.0,
        });

        let (ttft_parts, gap_causes) = clock.perf_snapshot();
        let parts = ttft_parts.expect("ttft_parts_ms");
        assert!((parts.own_prefill - 125.0).abs() < 1e-6);
        assert!((parts.claim_wait - 50.0).abs() < 1e-6);
        assert!((parts.decode - 30.0).abs() < 1e-6);
        assert!((parts.other_prefill - 200.0).abs() < 1e-6);

        let causes = gap_causes.expect("decode_gap_causes");
        assert_eq!(causes.prefill_unit, 2);
        assert_eq!(causes.claim_wait, 1);
        assert_eq!(causes.ssd_read, 1);
        assert_eq!(causes.pool_release, 1);
        assert_eq!(causes.replan, 1);
        assert_eq!(causes.other, 1);
        assert!((causes.prefill_ms - 1500.0).abs() < 1e-6);
    }

    /// A perf-enabled turn captures the adapter's pool-grow totals at its
    /// admission baseline and reports the delta at finish; off, nothing is
    /// read or reported.
    #[test]
    fn turn_clock_pool_grow_delta_is_the_admission_baseline_difference() {
        let baseline = crate::profiling::PoolGrowStats {
            count: 1,
            total_ms: 2.0,
            drain_ms: 0.5,
            grow_ms: 1.0,
            alloc_ms: 0.5,
            copy_ms: 0.25,
            sync_ms: 0.25,
            oom_retries: 1,
        };
        let current = crate::profiling::PoolGrowStats {
            count: 3,
            total_ms: 7.5,
            drain_ms: 1.5,
            grow_ms: 4.0,
            alloc_ms: 1.5,
            copy_ms: 0.75,
            sync_ms: 0.25,
            oom_retries: 2,
        };
        let clock = TurnClock::with_ttft(TtftClock::default(), true)
            .with_pool_grow_baseline(Some(baseline));
        let delta = clock
            .pool_grow_delta(current)
            .expect("pool grow delta with perf metrics on");
        assert_eq!(delta.count, 2);
        for (got, want) in [
            (delta.total_ms, 5.5),
            (delta.drain_ms, 1.0),
            (delta.grow_ms, 3.0),
            (delta.alloc_ms, 1.0),
            (delta.copy_ms, 0.5),
            (delta.sync_ms, 0.0),
        ] {
            assert!((got - want).abs() < 1e-9, "{got} != {want}: {delta:?}");
        }
        assert_eq!(delta.oom_retries, 1);
        assert_eq!(
            clock.pool_grow_delta(baseline).expect("empty delta"),
            crate::profiling::PoolGrowStats::default()
        );

        let off = TurnClock::with_ttft(TtftClock::default(), false);
        assert!(off.pool_grow_delta(current).is_none());
    }

    struct DummyDecode;
    impl crate::engine::backend::DecodeStep for DummyDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            unreachable!("DummyDecode is unused in perf unit tests")
        }
    }

    #[derive(Clone, Debug)]
    struct MockPrefix {
        cached: usize,
        suffix: usize,
    }

    impl PagedPrefix for MockPrefix {
        fn effective_cached_prefix_len(&self) -> usize {
            self.cached
        }
        fn suffix_len(&self) -> usize {
            self.suffix
        }
    }

    struct PerfMockBackend {
        tokenizer: Arc<crate::tokenizer::Qwen3Tokenizer>,
        io: Arc<crate::engine::governor::governor::harness::FakeIo>,
        governor: &'static Governor,
        can_activate_recurrent: bool,
        fail_activate_paged_seq: bool,
        return_invalid_step_result: bool,
        cancel_cleared_count: usize,
        barrier_advance_secs: f64,
        measured_cut: Option<MeasuredConfig>,
        prefill_pass_ms: u32,
        max_prefill_lanes: usize,
    }

    enum MockStepExecutor<'a> {
        Hybrid(HybridStepExecutor<'a, PerfMockBackend>),
        InvalidResult,
    }

    impl StepExecutor<ScheduledTurn<MockPrefix>> for MockStepExecutor<'_> {
        type Error = Error;

        fn execute(
            &mut self,
            plan: &StepPlan,
            running: &mut [TurnState<ScheduledTurn<MockPrefix>>],
        ) -> Result<StepResult> {
            match self {
                Self::Hybrid(inner) => inner.execute(plan, running),
                Self::InvalidResult => Ok(StepResult {
                    rows: Vec::new(),
                    executed_decode_batch: 0,
                    executed_greedy_epilogue_batch: 0,
                    rows_alloc_evicted: 0,
                    prefill_wall_micros: 0,
                    prefill_io_wait_micros: 0,
                    decode_wall_micros: 0,
                }),
            }
        }
    }

    impl PerfMockBackend {
        fn new() -> (
            Self,
            Arc<crate::engine::governor::governor::harness::FakeIo>,
        ) {
            use crate::engine::governor::governor::harness::{FakeIo, G, host, stats};
            use crate::engine::governor::host::Pressure;
            let io = FakeIo::new(stats(0), host(32 * G, Pressure::Normal));
            let governor: &'static Governor = Box::leak(Box::new(Governor::new(
                Arc::clone(&io) as Arc<dyn crate::engine::governor::governor::GovernorIo>
            )));
            let backend = Self {
                tokenizer: crate::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer(),
                io: Arc::clone(&io),
                governor,
                can_activate_recurrent: true,
                fail_activate_paged_seq: false,
                return_invalid_step_result: false,
                cancel_cleared_count: 0,
                barrier_advance_secs: 0.0,
                measured_cut: None,
                prefill_pass_ms: PREFILL_PASS_MS,
                max_prefill_lanes: crate::engine::scheduler::PREFILL_MAX_LANES,
            };
            (backend, io)
        }
    }

    impl crate::engine::backend::ChatBackend for PerfMockBackend {
        type Decode<'a> = DummyDecode;

        fn tokenizer(&self) -> Result<Arc<crate::tokenizer::Qwen3Tokenizer>> {
            Ok(Arc::clone(&self.tokenizer))
        }
        fn family_name(&self) -> &'static str {
            "perf_mock"
        }
        fn session_eos_id(&self, _tok: &crate::tokenizer::Qwen3Tokenizer) -> Result<u32> {
            Ok(1)
        }
        fn cached_token_history(&self) -> &[u32] {
            &[]
        }
        fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: crate::engine::backend::SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
            if flag.is_none() {
                self.cancel_cleared_count += 1;
            }
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            unreachable!("prefill is unused in perf unit tests")
        }
        fn begin_decode(
            &mut self,
            _turn: &crate::engine::backend::TurnSetup<'_>,
        ) -> Result<Self::Decode<'_>> {
            Ok(DummyDecode)
        }
    }

    impl PagedBackend for PerfMockBackend {
        type PagedDecode<'a> = DummyDecode;
        type PrefixState = MockPrefix;

        fn prime_prefix_state(
            &mut self,
            plan: &[u32],
            _reuse_cache: bool,
            _block_size: usize,
            _extra_keys: &[u64],
            _cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            Ok(MockPrefix {
                cached: 0,
                suffix: plan.len(),
            })
        }
        fn paged_prefill(
            &mut self,
            _suffix_tokens: &[u32],
            _prefix: &Self::PrefixState,
            _stream: Stream,
        ) -> Result<MxArray> {
            unreachable!("paged_prefill is unused in perf unit tests")
        }
        fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
            Ok(DummyDecode)
        }
        fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
        fn save_paged_history(
            &mut self,
            _save_tokens: &[u32],
            _generated: &[u32],
            _keep_all: bool,
            _reuse_cache: bool,
        ) -> Result<()> {
            Ok(())
        }
        fn abort_paged_turn(&mut self) {}
    }

    impl HybridSchedulerBackend for PerfMockBackend {
        type FamilyCommand = std::convert::Infallible;
        type RestoreTicket = ();
        type OwnerState = Vec<u32>;
        type StepExecutor<'a> = MockStepExecutor<'a>;

        const SCHEDULER_NAME: &'static str = "PerfMock";

        fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
            None
        }
        fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
            None
        }
        fn memory_governor(&self) -> Option<&'static Governor> {
            Some(self.governor)
        }
        fn measured_prefill_cut(&self) -> Option<MeasuredConfig> {
            self.measured_cut
        }
        fn measured_prefill_pass_ms(&self) -> u32 {
            self.prefill_pass_ms
        }
        fn measured_max_prefill_lanes(&self) -> usize {
            self.max_prefill_lanes
        }
        fn scheduler_cache_available(&self) -> bool {
            true
        }
        fn scheduler_block_size(&self) -> Result<u32> {
            Ok(16)
        }
        fn max_position_embeddings(&self) -> i32 {
            2048
        }
        fn can_activate_scheduled_recurrent(&self, _seq_id: SeqId) -> bool {
            self.can_activate_recurrent
        }
        fn activate_paged_seq(&mut self, _seq_id: SeqId) -> Result<()> {
            if self.fail_activate_paged_seq {
                Err(Error::from_reason("activate failed"))
            } else {
                Ok(())
            }
        }
        fn run_paged_decode_step_batched(&mut self, _rows: &[(SeqId, u32)]) -> Result<MxArray> {
            unreachable!("run_paged_decode_step_batched is unused in perf unit tests")
        }
        fn replace_cached_token_history(&mut self, _history: Vec<u32>) {}
        fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
            state
        }
        fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
            Vec::new()
        }
        fn build_scheduled_prefix(
            &self,
            _base: &Self::PrefixState,
            effective_cached_prefix_len: usize,
            suffix_len: usize,
            _full_tokens: Vec<u32>,
            _first_chunk: bool,
        ) -> Self::PrefixState {
            MockPrefix {
                cached: effective_cached_prefix_len,
                suffix: suffix_len,
            }
        }
        fn step_executor(&mut self) -> Self::StepExecutor<'_> {
            if self.return_invalid_step_result {
                MockStepExecutor::InvalidResult
            } else {
                MockStepExecutor::Hybrid(HybridStepExecutor::new(self))
            }
        }
        fn execute_chat_barrier(
            &mut self,
            _command: ChatCmd,
            _owners: SchedulerOwnerContext<'_, Self::OwnerState>,
        ) {
            if self.barrier_advance_secs > 0.0 {
                self.io.with(|state| state.now += self.barrier_advance_secs);
            }
        }
    }

    fn make_prepared_turn(
        state: &HybridSchedulerState<PerfMockBackend>,
        seq_id: SeqId,
        perf_metrics: bool,
    ) -> (
        Box<PreparedTurn>,
        tokio::sync::oneshot::Receiver<Result<ChatResult>>,
    ) {
        use crate::engine::backend::{ChatBackend, ThinkEndResolution};
        use crate::engine::plan::{DecoderPlan, MediaCapabilities, TurnPlan};

        let config = ChatConfig {
            max_new_tokens: Some(8),
            perf_metrics: Some(perf_metrics),
            ..ChatConfig::default()
        };
        let params = state.inner.resolve_params(&config);
        let thinking = state.inner.thinking_setup(&config);
        let (reply, rx) = tokio::sync::oneshot::channel();
        let admitted = engine::session::AdmittedPagedTurn {
            tokenizer: Arc::clone(&state.inner.tokenizer),
            eos_id: 1,
            close: ThinkEndResolution {
                think_end_id: None,
                think_end_str: None,
                thinking_end: Arc::from(Vec::new()),
                think_end_extra_ids: Vec::new(),
                think_open_id: None,
            },
            config,
            params,
            thinking,
            template_thinking_enabled: false,
            tokens: vec![2, 3, 4, 5],
            tokens_identity: None,
            prefix_breakpoints: Vec::new(),
            images: Vec::new(),
            audio: Vec::new(),
            plan: TurnPlan {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                use_paged_attention: true,
                decoder: DecoderPlan::Autoregressive,
            },
            prompt_parts: None,
            turn_history_pin: None,
        };
        let prepared = Box::new(PreparedTurn {
            admitted,
            extra_breaks: Vec::new(),
            response: ScheduledReply::Sync(reply),
            cancelled: Arc::new(AtomicBool::new(false)),
            owner_id: format!("owner-{seq_id}"),
            seq_id,
            newly_assigned: true,
            reservation_blocks: 1,
            block_size: 16,
            reservation_state_bytes: 0,
            requested_tokens: 12,
            claim: None,
            resource_wait: ResourceWait::default(),
            enqueued_at: Instant::now(),
            ttft: TtftClock::default(),
            held: false,
            order: None,
            overtaken: 0,
            stored_prefix: std::cell::Cell::new(None),
            coalesce: None,
            coalesce_exhausted: false,
            fallback_cmd: None,
            pool_grow_baseline: None,
        });
        (prepared, rx)
    }

    fn admit_turn(
        state: &mut HybridSchedulerState<PerfMockBackend>,
        seq_id: SeqId,
        perf_metrics: bool,
    ) -> (
        Turn<PerfMockBackend>,
        tokio::sync::oneshot::Receiver<Result<ChatResult>>,
    ) {
        let (prepared, rx) = make_prepared_turn(state, seq_id, perf_metrics);
        match state.admit_prepared_inner(prepared) {
            AdmitPreparedOutcome::Admitted(turn) => (*turn, rx),
            _ => panic!("expected turn to admit"),
        }
    }

    #[test]
    fn close_step_pass_accounts_legacy_preempted_turn_perf_metrics() {
        let (backend, io) = PerfMockBackend::new();
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");
        assert_eq!(state.judge_policy(), JudgePolicy::Legacy);

        let (mut turn, _rx) = admit_turn(&mut state, 1, true);
        let (turn_off, _rx_off) = admit_turn(&mut state, 2, false);

        assert!(!state.has_perf_capture(&[], None));
        assert!(!state.has_perf_capture(&[], Some(&turn_off)));
        assert!(state.has_perf_capture(&[], Some(&turn)));

        // Step 1: preempted victim emitted its first token while a sibling
        // prefilled beside it. `close_step_pass_impl` must account TTFT parts
        // and close the token event even though the turn left `scheduler`.
        state.pass_start = 0.0;
        io.with(|s| s.now = 0.2);
        state.pass_work.prefill.push(99);
        turn.payload.clock.token_event();
        let mut step = SchedulerAction::Stepped {
            plan: StepPlan {
                global_step: 1,
                rows: Vec::new(),
                contended: false,
                leader_cut: None,
                prefill_pass_ms: None,
            },
            completed: Vec::new(),
            preempted: Some(Box::new(PreemptedTurn {
                turn,
                blocked: true,
            })),
            blocked_alone: None,
            blocked: Vec::new(),
            progressed: true,
            planned: vec![1, 99],
            prefill_wall_micros: 200_000,
            prefill_lane_micros: Vec::new(),
            decode_wall_micros: 0,
        };
        state.close_step_pass_impl(&mut step);
        let mut turn = match step {
            SchedulerAction::Stepped {
                preempted: Some(p), ..
            } => p.turn,
            _ => unreachable!(),
        };

        let (ttft_parts, _) = turn.payload.clock.perf_snapshot();
        let parts = ttft_parts.expect("ttft_parts_ms");
        assert!((parts.other_prefill - 200.0).abs() < 1e-6);

        // Step 2: a subsequent pass with a sibling prefill closes a decode gap
        // starting from step 1's closed token event.
        state.pass_start = 0.2;
        io.with(|s| s.now = 1.0);
        state.pass_work.prefill.push(99);
        turn.payload.clock.token_event();
        let mut step2 = SchedulerAction::Stepped {
            plan: StepPlan {
                global_step: 2,
                rows: Vec::new(),
                contended: false,
                leader_cut: None,
                prefill_pass_ms: None,
            },
            completed: Vec::new(),
            preempted: Some(Box::new(PreemptedTurn {
                turn,
                blocked: true,
            })),
            blocked_alone: None,
            blocked: Vec::new(),
            progressed: true,
            planned: vec![1, 99],
            prefill_wall_micros: 750_000,
            prefill_lane_micros: Vec::new(),
            decode_wall_micros: 0,
        };
        state.close_step_pass_impl(&mut step2);
        let turn = match step2 {
            SchedulerAction::Stepped {
                preempted: Some(p), ..
            } => p.turn,
            _ => unreachable!(),
        };

        let (_, gap_causes) = turn.payload.clock.perf_snapshot();
        let causes = gap_causes.expect("decode_gap_causes");
        assert_eq!(causes.prefill_unit, 1);
        assert!((causes.prefill_ms - 750.0).abs() < 1e-6);
    }

    #[test]
    fn prepared_turn_preserves_pool_grow_baseline_across_deferred_admission() {
        let (backend, _io) = PerfMockBackend::new();
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");

        let baseline = crate::profiling::PoolGrowStats {
            count: 2,
            total_ms: 4.0,
            drain_ms: 1.0,
            grow_ms: 2.0,
            alloc_ms: 1.0,
            copy_ms: 0.5,
            sync_ms: 0.5,
            oom_retries: 1,
        };
        let current = crate::profiling::PoolGrowStats {
            count: 5,
            total_ms: 11.5,
            drain_ms: 2.5,
            grow_ms: 6.0,
            alloc_ms: 3.0,
            copy_ms: 1.5,
            sync_ms: 1.0,
            oom_retries: 2,
        };

        let (mut prepared, _rx) = make_prepared_turn(&state, 1, true);
        prepared.pool_grow_baseline = Some(baseline);

        // Attempt 1 defers on recurrent-slot pressure: the baseline must stay
        // attached to `PreparedTurn` instead of being dropped or overwritten.
        state.inner.can_activate_recurrent = false;
        let deferred = match state.admit_prepared_inner(prepared) {
            AdmitPreparedOutcome::Deferred(prepared, Waiting::SlotMemory) => prepared,
            _ => panic!("expected deferred admission on recurrent-slot wait"),
        };
        assert_eq!(deferred.pool_grow_baseline, Some(baseline));

        // Attempt 2 admits the turn and moves the preserved baseline into its
        // `TurnClock`.
        state.inner.can_activate_recurrent = true;
        let turn = match state.admit_prepared_inner(deferred) {
            AdmitPreparedOutcome::Admitted(turn) => turn,
            _ => panic!("expected retry admission to succeed"),
        };
        let delta = turn
            .payload
            .clock
            .pool_grow_delta(current)
            .expect("preserved pool grow baseline");
        assert_eq!(delta.count, 3);
        assert!((delta.total_ms - 7.5).abs() < 1e-9);
        assert_eq!(delta.oom_retries, 1);
    }

    #[test]
    fn legacy_exclusive_chat_marks_pass_work_decode_for_waiting_perf_turn() {
        let (mut backend, _io) = PerfMockBackend::new();
        backend.barrier_advance_secs = 0.25;
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");
        assert_eq!(state.inner.memory_model(), 0);

        let (waiting, _waiting_rx) = make_prepared_turn(&state, 1, true);
        state.prepared_waiting = Some(waiting);
        state.pass_start = 0.0;

        let (reply, _reply_rx) = tokio::sync::oneshot::channel();
        let cmd = ModelCommand::from_chat(ChatCmd::SessionStart {
            messages: Vec::new(),
            config: ChatConfig::default(),
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        assert!(state.run_command(cmd, None, None).is_none());

        let held = state
            .prepared_waiting
            .as_ref()
            .expect("waiting prepared turn")
            .ttft
            .held;
        assert!(
            (held[TtftPart::Decode as usize] - 0.25).abs() < 1e-9,
            "legacy exclusive chat must attribute waiting time to Decode: {held:?}"
        );
    }

    #[test]
    fn finish_completed_clears_turn_cancel_flag_on_early_error_returns() {
        let (backend, _io) = PerfMockBackend::new();
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");

        // Early return 1: vacated turn with recorded failure.
        let (mut vacated_turn, mut vacated_rx) = admit_turn(&mut state, 1, false);
        vacated_turn.payload.vacated_stop = true;
        vacated_turn.payload.failure = Some(Error::from_reason("vacated failure"));
        state.inner.cancel_cleared_count = 0;
        state.finish_completed_impl(vacated_turn);
        assert_eq!(
            state.inner.cancel_cleared_count, 1,
            "vacated failure early return must clear turn cancel flag"
        );
        assert!(vacated_rx.try_recv().expect("vacated error reply").is_err());

        // Early return 2: `activate_paged_seq` returns `Err`.
        let (activate_turn, mut activate_rx) = admit_turn(&mut state, 2, false);
        state.inner.fail_activate_paged_seq = true;
        state.inner.cancel_cleared_count = 0;
        state.finish_completed_impl(activate_turn);
        assert_eq!(
            state.inner.cancel_cleared_count, 1,
            "activate_paged_seq error early return must clear turn cancel flag"
        );
        assert!(
            activate_rx
                .try_recv()
                .expect("activate error reply")
                .is_err()
        );
    }

    #[test]
    fn report_performance_without_perf_metrics_enables_turn_clock_and_has_perf_capture() {
        let (backend, _io) = PerfMockBackend::new();
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");
        let (mut prepared, _rx) = make_prepared_turn(&state, 1, false);
        prepared.admitted.params.report_performance = true;
        prepared.admitted.params.perf_metrics = false;
        let turn = match state.admit_prepared_inner(prepared) {
            AdmitPreparedOutcome::Admitted(turn) => *turn,
            _ => panic!("expected turn to admit"),
        };
        assert!(turn.payload.clock.is_perf_enabled());
        if std::env::var("MLX_PROFILE_DECODE").is_err()
            && !crate::profiling::is_active()
            && !tracing::enabled!(target: "mlx_core::inference", tracing::Level::INFO)
        {
            assert!(!turn.payload.profiler.is_enabled());
        }
        assert!(state.has_perf_capture(&[], Some(&turn)));
    }

    #[test]
    fn close_step_pass_splits_mixed_decode_and_prefill_ttft_attribution() {
        let (backend, io) = PerfMockBackend::new();
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");

        let (mut leader, _rx_leader) = admit_turn(&mut state, 10, true);
        let (other, _rx_other) = admit_turn(&mut state, 11, true);
        let (mut decoder, _rx_decoder) = admit_turn(&mut state, 12, true);
        let (waiting, _rx_waiting) = make_prepared_turn(&state, 13, true);
        state.prepared_waiting = Some(waiting);
        // Decoder already emitted an earlier token so we can verify its gap clock.
        decoder.payload.clock.token_event();
        let _ = decoder
            .payload
            .clock
            .account_pass(0.0, 0.0, None, 0.0, false, 0, 0);
        state.scheduler.reinstate_running(other);
        state.scheduler.reinstate_running(decoder);

        let mark = state.timeline;
        state.pass_start = 0.0;
        io.with(|s| s.now = 0.155); // 40 ms decode + 110 ms prefill + 5 ms overhead
        state.pass_work.decode = true;
        state.pass_work.prefill.push(10);
        // Leader emits its first token at the end of this mixed pass.
        leader.payload.clock.token_event();
        let mut step = SchedulerAction::Stepped {
            plan: StepPlan {
                global_step: 1,
                rows: Vec::new(),
                contended: true,
                leader_cut: None,
                prefill_pass_ms: Some(PREFILL_PASS_MS),
            },
            completed: vec![leader],
            preempted: None,
            blocked_alone: None,
            blocked: Vec::new(),
            progressed: true,
            planned: vec![12, 10],
            prefill_wall_micros: 110_000,
            prefill_lane_micros: vec![(10, 110_000)],
            decode_wall_micros: 40_000,
        };
        state.close_step_pass_impl(&mut step);
        let leader = match step {
            SchedulerAction::Stepped { mut completed, .. } => completed.pop().expect("leader"),
            _ => unreachable!(),
        };

        // Leader waited 40 ms through the decode phase and spent 115 ms (110 ms + 5 ms
        // primary-phase remainder) in its own prefill.
        let (leader_parts, _) = leader.payload.clock.perf_snapshot();
        let leader_parts = leader_parts.expect("leader ttft parts");
        assert!(
            (leader_parts.decode - 40.0).abs() < 1e-6,
            "{leader_parts:?}"
        );
        assert!(
            (leader_parts.own_prefill - 115.0).abs() < 1e-6,
            "{leader_parts:?}"
        );
        assert!(
            (leader_parts.other_prefill - 0.0).abs() < 1e-6,
            "{leader_parts:?}"
        );

        // Held/overtaken peer prefiller sees 40 ms Decode + 115 ms OtherPrefill (peer prefill
        // is no longer hidden inside Decode).
        let other = state
            .scheduler
            .running()
            .iter()
            .find(|t| t.seq_id == 11)
            .expect("other turn");
        let (other_parts, _) = other.payload.clock.perf_snapshot();
        let other_parts = other_parts.expect("other ttft parts");
        assert!((other_parts.decode - 40.0).abs() < 1e-6, "{other_parts:?}");
        assert!(
            (other_parts.other_prefill - 115.0).abs() < 1e-6,
            "{other_parts:?}"
        );
        assert!(
            (other_parts.own_prefill - 0.0).abs() < 1e-6,
            "{other_parts:?}"
        );

        // Prepared waiting turn and queued timeline both split Decode vs OtherPrefill.
        let waiting_held = state
            .prepared_waiting
            .as_ref()
            .expect("prepared_waiting")
            .ttft
            .held;
        assert!(
            (waiting_held[TtftPart::Decode as usize] - 0.040).abs() < 1e-9,
            "{waiting_held:?}"
        );
        assert!(
            (waiting_held[TtftPart::OtherPrefill as usize] - 0.115).abs() < 1e-9,
            "{waiting_held:?}"
        );
        let timeline_delta = state.timeline.since(&mark);
        assert!(
            (timeline_delta[TtftPart::Decode as usize] - 0.040).abs() < 1e-9,
            "{timeline_delta:?}"
        );
        assert!(
            (timeline_delta[TtftPart::OtherPrefill as usize] - 0.115).abs() < 1e-9,
            "{timeline_delta:?}"
        );

        // Decoding lane's gap clock still receives the full 110 ms prefill wall beside it.
        let decoder = state
            .scheduler
            .running()
            .iter()
            .find(|t| t.seq_id == 12)
            .expect("decoder turn");
        assert!(
            (decoder.payload.clock.gap.prefill_seconds() - 0.110).abs() < 1e-9,
            "decoder prefill_beside: {}",
            decoder.payload.clock.gap.prefill_seconds()
        );
    }

    #[test]
    fn hybrid_scheduler_state_wires_backend_measured_prefill_pass_ms() {
        let (mut backend, _io) = PerfMockBackend::new();
        backend.measured_cut = Some(MeasuredConfig {
            native_window: 32_768,
            decode_share: crate::engine::scheduler::DEFAULT_DECODE_SHARE,
        });
        backend.prefill_pass_ms = 150;
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");

        let (mut decoder, _rx_dec) = admit_turn(&mut state, 1, false);
        decoder.num_computed_tokens = decoder.prompt_tokens;
        decoder.token_history.push(9);
        decoder.num_tokens += 1;
        state.scheduler.reinstate_running(decoder);

        let (mut prefiller, _rx_pre) = admit_turn(&mut state, 2, false);
        prefiller.prefill_passes = true;
        state.scheduler.reinstate_running(prefiller);

        let Prepared::Plan(plan) = state.scheduler.prepare_step(None).expect("prepare") else {
            panic!("expected a step plan");
        };
        assert!(plan.contended);
        assert_eq!(plan.prefill_pass_ms, Some(150));
    }

    #[test]
    fn hybrid_scheduler_state_plans_at_most_one_uncontended_serial_prefill_lane() {
        let (mut backend, _io) = PerfMockBackend::new();
        backend.measured_cut = Some(MeasuredConfig {
            native_window: 32_768,
            decode_share: crate::engine::scheduler::DEFAULT_DECODE_SHARE,
        });
        backend.max_prefill_lanes = 1;
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");

        let (leader, _rx_a) = admit_turn(&mut state, 1, true);
        let (joiner, _rx_b) = admit_turn(&mut state, 2, true);
        state.scheduler.reinstate_running(leader);
        state.scheduler.reinstate_running(joiner);

        let Prepared::Plan(plan) = state.scheduler.prepare_step(None).expect("prepare") else {
            panic!("expected a step plan");
        };
        assert!(!plan.contended);
        let prefill_seqs: Vec<SeqId> = plan
            .rows
            .iter()
            .filter(|row| row.kind == StepKind::Prefill)
            .map(|row| row.seq_id)
            .collect();
        assert_eq!(
            prefill_seqs,
            vec![1],
            "serial HybridStepExecutor must not pack joiner B into leader A's uncontended step"
        );
    }

    #[test]
    fn close_step_pass_splits_multi_lane_serial_prefill_own_vs_other() {
        let (backend, io) = PerfMockBackend::new();
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");

        let (lane_a, _rx_a) = admit_turn(&mut state, 10, true);
        let (lane_b, _rx_b) = admit_turn(&mut state, 11, true);
        state.scheduler.reinstate_running(lane_a);
        state.scheduler.reinstate_running(lane_b);

        state.pass_start = 0.0;
        io.with(|s| s.now = 3.0);
        state.pass_work.prefill.push(10);
        state.pass_work.prefill.push(11);
        let mut step = SchedulerAction::Stepped {
            plan: StepPlan {
                global_step: 1,
                rows: Vec::new(),
                contended: false,
                leader_cut: None,
                prefill_pass_ms: None,
            },
            completed: Vec::new(),
            preempted: None,
            blocked_alone: None,
            blocked: Vec::new(),
            progressed: true,
            planned: vec![10, 11],
            prefill_wall_micros: 3_000_000,
            prefill_lane_micros: vec![(10, 1_000_000), (11, 2_000_000)],
            decode_wall_micros: 0,
        };
        state.close_step_pass_impl(&mut step);

        let parts_of = |seq_id: SeqId| {
            state
                .scheduler
                .running()
                .iter()
                .find(|t| t.seq_id == seq_id)
                .expect("running turn")
                .payload
                .clock
                .perf_snapshot()
                .0
                .expect("ttft parts")
        };
        let parts_a = parts_of(10);
        let parts_b = parts_of(11);
        assert!(
            (parts_a.own_prefill - 1000.0).abs() < 1e-6,
            "lane A own_prefill: {parts_a:?}"
        );
        assert!(
            (parts_a.other_prefill - 2000.0).abs() < 1e-6,
            "lane A other_prefill: {parts_a:?}"
        );
        assert!(
            (parts_b.own_prefill - 2000.0).abs() < 1e-6,
            "lane B own_prefill: {parts_b:?}"
        );
        assert!(
            (parts_b.other_prefill - 1000.0).abs() < 1e-6,
            "lane B other_prefill: {parts_b:?}"
        );
    }

    fn make_streaming_prepared_turn(
        state: &HybridSchedulerState<PerfMockBackend>,
        seq_id: SeqId,
    ) -> (
        Box<PreparedTurn>,
        crate::model_thread::StreamRx<ChatStreamChunk>,
    ) {
        let (mut prepared, _sync_rx) = make_prepared_turn(state, seq_id, false);
        let (plumbing, stream_rx) = crate::engine::napi_glue::chat_stream_plumbing();
        plumbing.stream_tx.mark_scheduled_lane();
        prepared.response = ScheduledReply::Stream(plumbing.stream_tx);
        prepared.cancelled = plumbing.cancelled;
        (prepared, stream_rx)
    }

    fn admit_streaming_turn(
        state: &mut HybridSchedulerState<PerfMockBackend>,
        seq_id: SeqId,
    ) -> (
        Turn<PerfMockBackend>,
        crate::model_thread::StreamRx<ChatStreamChunk>,
    ) {
        let (prepared, stream_rx) = make_streaming_prepared_turn(state, seq_id);
        match state.admit_prepared_inner(prepared) {
            AdmitPreparedOutcome::Admitted(turn) => (*turn, stream_rx),
            _ => panic!("expected streaming turn to admit"),
        }
    }

    struct PopulatedContainers {
        running_rx: crate::model_thread::StreamRx<ChatStreamChunk>,
        waiting_rx: crate::model_thread::StreamRx<ChatStreamChunk>,
        preempted_rx: crate::model_thread::StreamRx<ChatStreamChunk>,
        ssd_rx: crate::model_thread::StreamRx<ChatStreamChunk>,
        prepared_waiting_rx: crate::model_thread::StreamRx<ChatStreamChunk>,
        held_rx: crate::model_thread::StreamRx<ChatStreamChunk>,
        pending_stream_rx: crate::model_thread::StreamRx<ChatStreamChunk>,
        pending_sync_rx: tokio::sync::oneshot::Receiver<Result<ChatResult>>,
        exclusive_stream_rx: crate::model_thread::StreamRx<ChatStreamChunk>,
        barrier_reset_rx: tokio::sync::oneshot::Receiver<Result<()>>,
    }

    fn populate_all_scheduler_containers(
        state: &mut HybridSchedulerState<PerfMockBackend>,
    ) -> PopulatedContainers {
        state.scheduler.set_max_num_seqs(1);

        let (running, running_rx) = admit_streaming_turn(state, 1);
        state.scheduler.reinstate_running(running);

        let (waiting, waiting_rx) = admit_streaming_turn(state, 2);
        state
            .scheduler
            .enqueue_turn(waiting)
            .expect("enqueue waiting");

        let (preempted, preempted_rx) = admit_streaming_turn(state, 3);
        state.scheduler.prepend_preempted(preempted);

        let (ssd, ssd_rx) = admit_streaming_turn(state, 4);
        state.scheduler.ready_preempted(ssd, true);
        state.pending_restores.insert(4, ());

        let (prepared_waiting, prepared_waiting_rx) = make_streaming_prepared_turn(state, 5);
        state.prepared_waiting = Some(prepared_waiting);

        let (mut held, held_rx) = make_streaming_prepared_turn(state, 6);
        held.held = true;
        state.held.push_back(held);

        let arrival = Arrival {
            at: Instant::now(),
            mark: state.timeline,
        };
        let (pending_plumbing, pending_stream_rx) =
            crate::engine::napi_glue::chat_stream_plumbing();
        state.pending.push_back(Queued::new(
            ModelCommand::from_chat(ChatCmd::StreamSessionStart {
                messages: Vec::new(),
                config: ChatConfig::default(),
                stream_tx: pending_plumbing.stream_tx,
                cancelled: pending_plumbing.cancelled,
            }),
            arrival,
            false,
        ));
        let (pending_sync_tx, pending_sync_rx) = tokio::sync::oneshot::channel();
        state.pending.push_back(Queued::new(
            ModelCommand::from_chat(ChatCmd::SessionStart {
                messages: Vec::new(),
                config: ChatConfig::default(),
                reply: pending_sync_tx,
                cancelled: Arc::new(AtomicBool::new(false)),
            }),
            arrival,
            false,
        ));

        let (exclusive_plumbing, exclusive_stream_rx) =
            crate::engine::napi_glue::chat_stream_plumbing();
        state.scheduler.enqueue_exclusive(Queued::new(
            ModelCommand::from_chat(ChatCmd::StreamSessionStart {
                messages: Vec::new(),
                config: ChatConfig::default(),
                stream_tx: exclusive_plumbing.stream_tx,
                cancelled: exclusive_plumbing.cancelled,
            }),
            arrival,
            true,
        ));

        let (barrier_reset_tx, barrier_reset_rx) = tokio::sync::oneshot::channel();
        state
            .scheduler
            .enqueue_barrier(ModelCommand::from_chat(ChatCmd::ResetCaches {
                reply: barrier_reset_tx,
            }));

        PopulatedContainers {
            running_rx,
            waiting_rx,
            preempted_rx,
            ssd_rx,
            prepared_waiting_rx,
            held_rx,
            pending_stream_rx,
            pending_sync_rx,
            exclusive_stream_rx,
            barrier_reset_rx,
        }
    }

    fn assert_all_containers_failed(mut rxs: PopulatedContainers, expected: &str) {
        for (label, rx) in [
            ("running", &mut rxs.running_rx),
            ("waiting", &mut rxs.waiting_rx),
            ("preempted", &mut rxs.preempted_rx),
            ("waiting_for_ssd", &mut rxs.ssd_rx),
            ("prepared_waiting", &mut rxs.prepared_waiting_rx),
            ("held", &mut rxs.held_rx),
            ("pending_stream", &mut rxs.pending_stream_rx),
            ("exclusive_stream", &mut rxs.exclusive_stream_rx),
        ] {
            let item = rx
                .try_recv()
                .unwrap_or_else(|e| panic!("{label} stream hung with no error: {e:?}"));
            let Err(err) = item else {
                panic!("{label} stream must receive Err");
            };
            assert!(
                err.reason.contains(expected),
                "{label} error {:?} did not contain {:?}",
                err.reason,
                expected
            );
        }
        let sync_err = rxs
            .pending_sync_rx
            .try_recv()
            .expect("pending sync reply")
            .expect_err("pending sync must fail");
        assert!(sync_err.reason.contains(expected), "{}", sync_err.reason);
        let reset_err = rxs
            .barrier_reset_rx
            .try_recv()
            .expect("barrier reset reply")
            .expect_err("barrier reset must fail");
        assert!(reset_err.reason.contains(expected), "{}", reset_err.reason);
    }

    #[test]
    fn fatal_executor_failure_fails_all_in_flight_and_queued_turns() {
        let (backend, _io) = PerfMockBackend::new();
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");
        let rxs = populate_all_scheduler_containers(&mut state);
        state.step_failure = Some("fatal backend step failure");

        let (_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let control = state.drive_pass(&mut cmd_rx);
        assert!(matches!(control, LoopControl::Break));
        let stop_err = state.take_stop().expect("stop error recorded");
        assert!(stop_err.reason.contains("fatal backend step failure"));
        assert!(
            !state.has_turns(),
            "all scheduler containers must be drained"
        );
        assert_all_containers_failed(rxs, "fatal backend step failure");
    }

    #[test]
    fn fatal_invalid_result_fails_all_in_flight_and_queued_turns() {
        let (mut backend, _io) = PerfMockBackend::new();
        backend.return_invalid_step_result = true;
        let mut state = HybridSchedulerState::scratch(backend).expect("scheduler");
        let rxs = populate_all_scheduler_containers(&mut state);

        let (_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let control = state.drive_pass(&mut cmd_rx);
        assert!(matches!(control, LoopControl::Break));
        let stop_err = state.take_stop().expect("stop error recorded");
        assert!(
            stop_err.reason.contains("returned an invalid result"),
            "{}",
            stop_err.reason
        );
        assert!(
            !state.has_turns(),
            "all scheduler containers must be drained"
        );
        assert_all_containers_failed(rxs, "returned an invalid result");
    }
}
